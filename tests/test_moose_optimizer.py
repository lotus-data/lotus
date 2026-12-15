"""Tests for cascades with batch-independent scores and for MooseOptimizer.

Model calls are mocked through ``lotus.models.lm.batch_completion``: the oracle answers from a
truth function of the prompt and the helper returns a chosen positive probability.
"""

import math
import re
from typing import Any, Callable
from unittest.mock import patch

import faiss
import numpy as np
import pandas as pd
import pytest
from litellm import ModelResponse

import lotus
from lotus.ast import LazyFrame
from lotus.ast.nodes import SemFilterNode, SemJoinNode
from lotus.ast.optimizer import MooseOptimizer
from lotus.ast.optimizer.moose import accuracy
from lotus.models import LM, RM
from lotus.types import CascadeArgs, ProxyModel
from lotus.vector_store import FaissVS

ORACLE, HELPER = "gpt-4o", "gpt-4o-mini"


def _prompt_text(messages: list[dict[str, Any]]) -> str:
    content = messages[-1]["content"]
    return content if isinstance(content, str) else " ".join(str(part.get("text", "")) for part in content)


def fake_completion(truth: Callable[[str], bool], helper_prob: Callable[[str], float]):
    """A ``batch_completion`` stand-in. The helper says True when its probability is above 0.5."""

    def run(model: str, batch: list[list[dict[str, Any]]], **kwargs: Any) -> list[ModelResponse]:
        responses = []
        for messages in batch:
            text = _prompt_text(messages)
            prob = min(max(helper_prob(text), 1e-6), 1 - 1e-6) if model == HELPER else float(truth(text))
            answer = "True" if prob > 0.5 else "False"
            top = [
                {"token": "True", "logprob": math.log(max(prob, 1e-9)), "bytes": None},
                {"token": "False", "logprob": math.log(max(1 - prob, 1e-9)), "bytes": None},
            ]
            token = {"token": answer, "logprob": max(t["logprob"] for t in top), "bytes": None, "top_logprobs": top}
            responses.append(
                ModelResponse(
                    model=model,
                    choices=[
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": answer},
                            "logprobs": {"content": [token]},
                        }
                    ],
                    usage={"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
                )
            )
        return responses

    return run


@pytest.fixture
def models():
    lotus.settings.configure(lm=LM(model=ORACLE), helper_lm=LM(model=HELPER), enable_cache=False)
    yield
    lotus.settings.configure(helper_lm=None)


def test_filter_cascade_compares_raw_scores_when_calibration_is_off(models):
    probs = {"a": 0.75, "b": 0.8, "c": 0.85, "d": 0.9, "e": 0.95, "f": 0.99}
    df = pd.DataFrame({"text": [f"item-{k}" for k in probs]})

    def helper_prob(prompt: str) -> float:
        return next(p for k, p in probs.items() if f"item-{k}" in prompt)

    args = CascadeArgs(
        proxy_model=ProxyModel.HELPER_LM,
        filter_pos_cascade_threshold=0.7,
        filter_neg_cascade_threshold=0.3,
        calibrate_proxy_scores=False,
    )
    with patch("lotus.models.lm.batch_completion", side_effect=fake_completion(lambda _: False, helper_prob)):
        out, stats = df.sem_filter("{text} is good", cascade_args=args, return_stats=True)

    # Every raw probability is above 0.7, so the helper accepts all rows. Quantile calibration
    # would spread the same scores over [0, 1] and send the middle ones to the oracle.
    assert stats["filters_resolved_by_helper_model"] == len(df)
    assert stats["filters_resolved_by_large_model"] == 0
    assert len(out) == len(df)


################################################################################
# MooseOptimizer
################################################################################

COSTS = {"lm": 1.0, "helper_lm": 0.1}
ABOUT_A, ABOUT_B = "{text} is about A", "{text} is about B"


def _truth(prompt: str) -> bool:
    return ("a=1" if "about A" in prompt else "b=1") in prompt


def _helper_prob(prompt: str) -> float:
    """Right and confident on most rows, undecided on every seventh."""
    row = int(re.search(r"doc-(\d+)", prompt).group(1))  # type: ignore[union-attr]
    if row % 7 == 0:
        return 0.55 if _truth(prompt) else 0.45
    return 0.97 if _truth(prompt) else 0.03


@pytest.fixture
def table(models):
    """Half of the rows are about A and a third are about B."""
    df = pd.DataFrame({"text": [f"doc-{i:03d} a={int(i % 2 == 0)} b={int(i % 3 == 0)}" for i in range(600)]})
    with patch("lotus.models.lm.batch_completion", side_effect=fake_completion(_truth, _helper_prob)) as completion:
        yield df, completion


def _order(lf: LazyFrame) -> list[str]:
    return [node.signature() for node in lf._nodes[1:]]


def _cascades(lf: LazyFrame) -> list[CascadeArgs | None]:
    return [node.cascade_args for node in lf._nodes if isinstance(node, SemFilterNode)]


def test_moose_cascades_every_filter_and_the_plan_executes(table):
    df, _ = table
    lf = LazyFrame().sem_filter(ABOUT_A).sem_filter(ABOUT_B)
    optimizer = MooseOptimizer(precision_target=0.9, recall_target=0.9, cost_metric=COSTS)
    optimized = lf.optimize([optimizer], train_data=df)

    for args in _cascades(optimized):
        assert args is not None and not args.calibrate_proxy_scores
        assert args.filter_neg_cascade_threshold < args.filter_pos_cascade_threshold
    assert optimizer.report.precision >= 0.9 and optimizer.report.recall >= 0.9
    assert optimizer.report.execution_cost < optimizer.report.oracle_plan_cost
    # The helper is right wherever it is confident, so the optimized plan returns the oracle's rows.
    assert sorted(optimized.execute(df).index) == sorted(lf.execute(df).index)


def test_moose_reorders_within_column_dependencies(table):
    df, _ = table
    needs_map = "{text} with {_map} is about B"
    lf = LazyFrame().sem_map("Summarize {text}").sem_filter(needs_map).sem_filter(ABOUT_A)
    optimized = lf.optimize([MooseOptimizer(0.9, 0.9, cost_metric=COSTS)], train_data=df)

    # The independent filter runs first, so the map is paid on half of the rows; the filter that
    # reads the map's column stays after it.
    assert _order(optimized) == [
        f"sem_filter({ABOUT_A!r})",
        "sem_map('Summarize {text}')",
        f"sem_filter({needs_map!r})",
    ]


def test_moose_whole_table_operator(table):
    df, _ = table
    lf = LazyFrame().sem_filter(ABOUT_A).sem_map("Summarize {text}").sem_search("text", "cats", K=5)
    optimized = lf.optimize([MooseOptimizer(0.9, 0.9, cost_metric=COSTS)], train_data=df)

    # The map moves after the search and runs on 5 rows. The filter cannot cross the search, and
    # stays on the oracle because a top-K can amplify the errors of its input.
    assert [s.split("(")[0] for s in _order(optimized)] == ["sem_filter", "sem_search", "sem_map"]
    assert _cascades(optimized) == [None]

    trusting = MooseOptimizer(0.9, 0.9, cost_metric=COSTS, assume_whole_table_preserves_accuracy=True)
    assert _cascades(lf.optimize([trusting], train_data=df))[0] is not None


def test_moose_declared_cost_changes_the_plan(table):
    df, _ = table
    lf = LazyFrame().sem_filter(ABOUT_A).sem_filter(ABOUT_B)
    dear_helper = MooseOptimizer(0.9, 0.9, cost_metric={"lm": 1.0, "helper_lm": 2.0})
    optimized = lf.optimize([dear_helper], train_data=df)

    # A helper dearer than the oracle is never used; the more selective filter then goes first.
    assert _cascades(optimized) == [None, None]
    assert _order(optimized) == [f"sem_filter({ABOUT_B!r})", f"sem_filter({ABOUT_A!r})"]


def test_moose_requires_train_data(models):
    with pytest.raises(ValueError, match="train_data"):
        LazyFrame().sem_filter(ABOUT_A).optimize([MooseOptimizer(0.9, 0.9)])


def test_moose_reuses_a_saved_calibration(table, tmp_path):
    df, completion = table
    lf = LazyFrame().sem_filter(ABOUT_A).sem_filter(ABOUT_B)
    path = tmp_path / "calibration.json"
    lf.optimize([MooseOptimizer(0.9, 0.9, cost_metric=COSTS, calibration_path=path)], train_data=df)
    assert completion.call_count > 0

    completion.reset_mock()
    looser = MooseOptimizer(0.7, 0.7, cost_metric=COSTS, calibration_path=path)
    optimized = lf.optimize([looser])
    assert completion.call_count == 0
    assert all(args is not None for args in _cascades(optimized))


def test_moose_union_bounds(table):
    df, _ = table
    base = LazyFrame()
    for drop_duplicates in (False, True):
        lf = LazyFrame.concat([base.sem_filter(ABOUT_A), base.sem_filter(ABOUT_B)], drop_duplicates=drop_duplicates)
        optimizer = MooseOptimizer(precision_target=0.9, recall_target=0.9, cost_metric=COSTS)
        optimized = lf.optimize([optimizer], train_data=df)

        # Each branch gets its cascades on its own. A union that keeps duplicates is as accurate as its
        # weakest branch; one that removes them is bounded by the branches' error odds added up.
        branches = [(op.precision, op.recall) for op in optimizer.report.operators]
        assert all(op.proxy == "helper_lm" for op in optimizer.report.operators)
        expected = accuracy.union(branches, drop_duplicates)
        assert (optimizer.report.precision, optimizer.report.recall) == pytest.approx(expected)
        assert expected[0] >= 0.9 and (expected[0] < min(p for p, _ in branches)) == drop_duplicates
        assert sorted(optimized.execute(df)["text"]) == sorted(lf.execute(df)["text"])


################################################################################
# Joins
################################################################################

MATCHES, SENIOR, PAPER_ABOUT_A = (
    "{paper} matches the expertise of {reviewer}",
    "{reviewer} is senior",
    "{paper} is about A",
)


class TopicRM(RM):
    """Embeds a text as the unit vector of its topic: similarity 1 within a topic, 0 across."""

    def _embed(self, docs):
        vectors = np.zeros((len(docs), 8), dtype=np.float32)
        for row, doc in enumerate(docs):
            vectors[row, int(re.search(r"topic=(\d)", str(doc)).group(1))] = 1.0  # type: ignore[union-attr]
        return vectors


def _pair_truth(prompt: str) -> bool:
    if "matches the expertise" in prompt:
        left, right = re.findall(r"topic=(\d)", prompt)
        return left == right
    return ("senior=1" if "is senior" in prompt else "a=1") in prompt


@pytest.fixture
def tables(models, tmp_path, monkeypatch):
    """Papers and reviewers that match when they share one of five topics."""
    monkeypatch.chdir(tmp_path)  # a join cascade writes its index to the working directory
    faiss.omp_set_num_threads(1)
    lotus.settings.configure(rm=TopicRM(), vs=FaissVS())
    papers = pd.DataFrame({"paper": [f"paper-{i:03d} topic={i % 5} a={int(i % 2 == 0)}" for i in range(200)]})
    reviewers = pd.DataFrame(
        {"reviewer": [f"reviewer-{i:02d} topic={i % 5} senior={int(i % 3 == 0)}" for i in range(30)]}
    )
    helper = lambda prompt: 0.97 if _pair_truth(prompt) else 0.03  # noqa: E731
    with patch("lotus.models.lm.batch_completion", side_effect=fake_completion(_pair_truth, helper)):
        yield papers, reviewers
    lotus.settings.configure(rm=None, vs=None)


def _rows(df: pd.DataFrame) -> list[tuple]:
    return sorted(map(tuple, df[sorted(df.columns)].values.tolist()))


def test_join_cascade_on_filtered_and_repeated_rows(tables):
    papers, reviewers = tables
    # The left rows come out of a filter and repeat their text; the right rows keep the labels
    # of the table they were filtered from.
    left = pd.concat([papers.head(6)] * 2, ignore_index=True).sem_filter(PAPER_ABOUT_A)
    right = reviewers[reviewers.index % 2 == 1]
    args = CascadeArgs(
        join_cascade_strategy="search_filter",
        join_cascade_pos_threshold=math.inf,
        join_cascade_neg_threshold=0.5,
        min_join_cascade_size=0,
    )
    assert _rows(left.sem_join(right, MATCHES, cascade_args=args)) == _rows(left.sem_join(right, MATCHES))


def test_moose_moves_filters_across_a_join_and_cascades_it(tables):
    papers, reviewers = tables
    lf = LazyFrame().sem_join(reviewers, MATCHES).sem_filter(SENIOR).sem_filter(PAPER_ABOUT_A)
    optimizer = MooseOptimizer(0.9, 0.9, cost_metric={**COSTS, "rm": 0.001}, join_sample_ratio=0.5)
    optimized = lf.optimize([optimizer], train_data=papers)

    # Each filter runs on its own table before the join: one in the pipeline, the other in the
    # join's right input. The join compares embeddings and asks the oracle about the rest.
    assert _order(optimized) == [f"sem_filter({PAPER_ABOUT_A!r})", lf._nodes[1].signature()]
    join = optimized._nodes[-1]
    assert isinstance(join, SemJoinNode) and _order(join.right_lf) == [f"sem_filter({SENIOR!r})"]
    assert join.cascade_args.join_cascade_strategy == "search_filter"
    assert optimizer.report.precision >= 0.9 and optimizer.report.recall >= 0.9
    assert optimizer.report.execution_cost < optimizer.report.oracle_plan_cost / 10
    assert _rows(optimized.execute(papers)) == _rows(lf.execute(papers))


def test_moose_keeps_the_written_column_order(tables):
    papers, reviewers = tables
    lf = LazyFrame().sem_join(reviewers, MATCHES).sem_map("Summarize {paper}")
    optimized = lf.optimize([MooseOptimizer(0.9, 0.9, cost_metric=COSTS)], train_data=papers)

    # The map runs once per paper, before the join, and its column still comes last.
    assert [s.split("(")[0] for s in _order(optimized)] == ["sem_map", "sem_join", "column_order"]
    assert list(optimized.execute(papers).columns) == list(lf.execute(papers).columns) == ["paper", "reviewer", "_map"]


def test_moose_moves_a_filter_before_a_similarity_join(tables):
    papers, reviewers = tables
    indexed = reviewers.sem_index("reviewer", "reviewer_index")
    lf = LazyFrame().sem_sim_join(indexed, left_on="paper", right_on="reviewer", K=2).sem_filter(PAPER_ABOUT_A)
    optimized = lf.optimize([MooseOptimizer(0.9, 0.9, cost_metric=COSTS)], train_data=papers)

    # Each paper gets its two nearest reviewers whichever papers are left, so the filter runs
    # first, on a paper once instead of once per reviewer.
    assert [s.split("(")[0] for s in _order(optimized)] == ["sem_filter", "sem_sim_join"]
    assert _cascades(optimized)[0] is not None
    assert _rows(optimized.execute(papers)) == _rows(lf.execute(papers))
