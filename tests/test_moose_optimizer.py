"""Tests for cascades with batch-independent scores and for MooseOptimizer.

Model calls are mocked through ``lotus.models.lm.batch_completion``: the oracle answers from a
truth function of the prompt and the helper returns a chosen positive probability.
"""

import math
import re
from typing import Any, Callable
from unittest.mock import patch

import pandas as pd
import pytest
from litellm import ModelResponse

import lotus
from lotus.ast import LazyFrame
from lotus.ast.nodes import SemFilterNode
from lotus.ast.optimizer import MooseOptimizer
from lotus.models import LM
from lotus.types import CascadeArgs, ProxyModel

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


def test_moose_tunes_every_filter_and_the_plan_executes(table):
    df, _ = table
    lf = LazyFrame().sem_filter(ABOUT_A).sem_filter(ABOUT_B)
    optimizer = MooseOptimizer(precision_target=0.9, recall_target=0.9, cost_metric=COSTS)
    tuned = lf.optimize([optimizer], train_data=df)

    for args in _cascades(tuned):
        assert args is not None and not args.calibrate_proxy_scores
        assert args.filter_neg_cascade_threshold < args.filter_pos_cascade_threshold
    assert optimizer.report.precision >= 0.9 and optimizer.report.recall >= 0.9
    assert optimizer.report.expected_cost < optimizer.report.oracle_cost
    # The helper is right wherever it is confident, so the tuned plan returns the oracle's rows.
    assert sorted(tuned.execute(df).index) == sorted(lf.execute(df).index)


def test_moose_reorders_within_column_dependencies(table):
    df, _ = table
    needs_map = "{text} with {_map} is about B"
    lf = LazyFrame().sem_map("Summarize {text}").sem_filter(needs_map).sem_filter(ABOUT_A)
    tuned = lf.optimize([MooseOptimizer(0.9, 0.9, cost_metric=COSTS)], train_data=df)

    # The independent filter runs first, so the map is paid on half of the rows; the filter that
    # reads the map's column stays after it.
    assert _order(tuned) == [f"sem_filter({ABOUT_A!r})", "sem_map('Summarize {text}')", f"sem_filter({needs_map!r})"]


def test_moose_whole_table_operator(table):
    df, _ = table
    lf = LazyFrame().sem_filter(ABOUT_A).sem_map("Summarize {text}").sem_search("text", "cats", K=5)
    tuned = lf.optimize([MooseOptimizer(0.9, 0.9, cost_metric=COSTS)], train_data=df)

    # The map moves after the search and runs on 5 rows. The filter cannot cross the search, and
    # stays on the oracle because a top-K can amplify the errors of its input.
    assert [s.split("(")[0] for s in _order(tuned)] == ["sem_filter", "sem_search", "sem_map"]
    assert _cascades(tuned) == [None]

    trusting = MooseOptimizer(0.9, 0.9, cost_metric=COSTS, assume_whole_table_preserves_accuracy=True)
    assert _cascades(lf.optimize([trusting], train_data=df))[0] is not None


def test_moose_declared_cost_changes_the_plan(table):
    df, _ = table
    lf = LazyFrame().sem_filter(ABOUT_A).sem_filter(ABOUT_B)
    dear_helper = MooseOptimizer(0.9, 0.9, cost_metric={"lm": 1.0, "helper_lm": 2.0})
    tuned = lf.optimize([dear_helper], train_data=df)

    # A helper dearer than the oracle is never used; the more selective filter then goes first.
    assert _cascades(tuned) == [None, None]
    assert _order(tuned) == [f"sem_filter({ABOUT_B!r})", f"sem_filter({ABOUT_A!r})"]


def test_moose_requires_train_data(models):
    with pytest.raises(ValueError, match="train_data"):
        LazyFrame().sem_filter(ABOUT_A).optimize([MooseOptimizer(0.9, 0.9)])


def test_moose_reuses_a_saved_profile(table, tmp_path):
    df, completion = table
    lf = LazyFrame().sem_filter(ABOUT_A).sem_filter(ABOUT_B)
    path = tmp_path / "profile.json"
    lf.optimize([MooseOptimizer(0.9, 0.9, cost_metric=COSTS, profile_path=path)], train_data=df)
    assert completion.call_count > 0

    completion.reset_mock()
    looser = MooseOptimizer(0.7, 0.7, cost_metric=COSTS, profile_path=path)
    tuned = lf.optimize([looser])
    assert completion.call_count == 0
    assert all(args is not None for args in _cascades(tuned))
