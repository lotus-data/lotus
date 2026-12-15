"""Runs each operator of a pipeline on the calibration sample.

Every operator is calibrated on the whole sample, not on the rows the operators before it keep, so
the measurements do not depend on the order the solver later picks. A filter is evaluated but not
applied; an operator that adds columns is applied, so later operators find their inputs. A join is
calibrated on a uniform sample of the pairs of its two inputs' samples, and the operators after it
on the pairs of that sample that match.
"""

from __future__ import annotations

import json
import math
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

import lotus
import lotus.nl_expression
import lotus.sem_ops.sem_join
from lotus.ast.nodes import (
    BaseNode,
    LoadSemIndexNode,
    PandasFilterNode,
    PandasOpNode,
    SemFilterNode,
    SemIndexNode,
    SemJoinNode,
)
from lotus.early_exit.calibrate import calibrate_early_exit, with_answer_prefix
from lotus.early_exit.filter import check_early_exit_settings
from lotus.models.early_exit_lm import EarlyExitProxy
from lotus.sem_ops.sem_filter import sem_filter
from lotus.templates import task_instructions
from lotus.types import ReasoningStrategy

from . import cost as costs
from .plan import Kind, LogicalPlan, Operator, join_columns, real_column

HELPER_LM = "helper_lm"
EARLY_EXIT = "early_exit"
#: A join's proxy: the similarity of the two columns' embeddings.
EMBEDDING = "embedding"

#: A join is calibrated on at least this many pairs, when its samples have them.
MIN_JOIN_PAIRS = 200


@dataclass
class ProxyCalibration:
    """One candidate proxy of a filter or join: its score for each sample row (or pair) and what a
    call costs. A join's proxy costs ``cost`` per row of either input."""

    name: str
    scores: list[float]
    cost: float
    #: Cost of the oracle on a row the proxy passed on. ``None``: the oracle's usual cost.
    escalation_cost: float | None = None
    #: An early exit: the exit layer and the file of its trained head.
    exit_layer: int | None = None
    head_path: str | None = None
    #: The sample rows the proxy may be certified on. ``None``: all of them.
    rows: list[int] | None = None


@dataclass
class OperatorCalibration:
    #: Cost of the operator per input row. For a filter, the cost of the oracle; for a join, the
    #: cost of the oracle per pair.
    cost: float = 0.0
    #: Rows out per row in. For a join, per pair of input rows.
    selectivity: float = 1.0
    #: A filter's oracle answer for each sample row, or a join's for each sampled pair.
    labels: list[bool] | None = None
    proxies: list[ProxyCalibration] = field(default_factory=list)
    writes: list[str] = field(default_factory=list)
    removes: list[str] = field(default_factory=list)
    note: str = ""
    #: A join: the calibration of its right input.
    right: "Calibration | None" = None


@dataclass
class Calibration:
    """What calibration learned about one LazyFrame. ``operators`` is aligned with its operators."""

    signatures: list[str]
    sample_size: int
    #: Rows of the table the LazyFrame starts from, at execution.
    table_cardinality: float
    operators: list[OperatorCalibration]
    #: Operators from this position on could not be calibrated and stay as written.
    tail_start: int
    #: Columns of the table the LazyFrame starts from.
    columns: list[str] = field(default_factory=list)
    #: Columns after the last calibrated operator, in the order the written plan returns them.
    output_columns: list[str] = field(default_factory=list)
    #: The calibrations of the LazyFrames it concatenates, if it starts from a union.
    branches: list["Calibration"] = field(default_factory=list)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self)))

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        return cls._from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def _from_dict(cls, data: dict[str, Any]) -> "Calibration":
        operators = [
            OperatorCalibration(
                **{
                    **op,
                    "proxies": [ProxyCalibration(**proxy) for proxy in op["proxies"]],
                    "right": cls._from_dict(op["right"]) if op.get("right") else None,
                }
            )
            for op in data["operators"]
        ]
        branches = [cls._from_dict(branch) for branch in data.get("branches", [])]
        return cls(**{**data, "operators": operators, "branches": branches})

    def matches(self, plan: LogicalPlan) -> bool:
        """Whether this is the calibration of ``plan``."""
        if self.signatures != [signature(op.node) for op in plan.ops]:
            return False
        if len(self.branches) != len(plan.branches):
            return False
        nested = list(zip(self.branches, plan.branches))
        for result, op in zip(self.operators, plan.ops):
            if result.right is not None:
                if op.right is None:
                    return False
                nested.append((result.right, op.right))
        return all(calibration.matches(inner) for calibration, inner in nested)

    def output_rows(self) -> float:
        """Rows the calibrated operators return at execution, all of them run by the oracle."""
        rows = float(self.table_cardinality)
        for result in self.operators[: self.tail_start]:
            rows *= result.selectivity * (result.right.output_rows() if result.right is not None else 1.0)
        return rows


def signature(node: BaseNode) -> str:
    """Identifies an operator, so a saved calibration is not applied to another pipeline."""
    return f"{type(node).__name__}:{getattr(node, 'user_instruction', None) or node.signature()}"


def _role(node: BaseNode) -> str | None:
    """The model an operator calls once per row."""
    if isinstance(node, (PandasOpNode, PandasFilterNode)):
        return None
    return "rm" if isinstance(node, (SemIndexNode, LoadSemIndexNode)) else "lm"


def _same_rows(out: Any, frame: pd.DataFrame) -> bool:
    return isinstance(out, pd.DataFrame) and out.index.equals(frame.index)


def _single_token(model: Any, tokens: tuple[str, str]) -> bool:
    return all(len(model.encode_text(token)) == 1 for token in tokens)


def _filter_inputs(
    node: SemFilterNode, frame: pd.DataFrame, instruction: str, examples: pd.DataFrame | None
) -> dict[str, Any]:
    """A filter's rows, instruction and few-shot examples, as ``DataFrame.sem_filter`` prepares them."""
    cols = lotus.nl_expression.parse_cols(instruction)
    for col in cols:
        if col not in frame.columns:
            raise ValueError(f"Column {col} not found in DataFrame")
    examples_data, answers, reasoning = None, None, None
    if examples is not None:
        examples_data = task_instructions.df2multimodal_info(examples, cols)
        answers = examples["Answer"].tolist()
        if node.strategy == ReasoningStrategy.COT and "Reasoning" in examples.columns:
            reasoning = examples["Reasoning"].tolist()
    return {
        "docs": task_instructions.df2multimodal_info(frame, cols),
        "user_instruction": lotus.nl_expression.nle2str(instruction, cols),
        "examples_multimodal_data": examples_data,
        "examples_answers": answers,
        "cot_reasoning": reasoning,
    }


def _run_filter(
    node: SemFilterNode, frame: pd.DataFrame, model: Any, instruction: str, examples: pd.DataFrame | None, proxy: bool
) -> Any:
    """One model's pass of a filter over the sample."""
    return sem_filter(
        model=model,
        **_filter_inputs(node, frame, instruction, examples),
        default=node.default,
        strategy=node.strategy,
        logprobs=proxy,
        safe_mode=False,
        progress_bar_desc="Calibrating helper LM" if proxy else "Calibrating oracle",
        additional_cot_instructions="" if proxy else node.additional_cot_instructions,
        system_prompt=node.system_prompt,
        output_tokens=node.output_tokens,
    )


def _helper_instruction(node: SemFilterNode) -> str:
    helper = node.cascade_args.helper_filter_instruction if node.cascade_args is not None else None
    return helper or node.user_instruction


def _calibrate_filter_exits(
    node: SemFilterNode, frame: pd.DataFrame, metric: costs.CostMetric, proxy: EarlyExitProxy
) -> OperatorCalibration:
    """A filter on an early-exit model."""
    inputs = _filter_inputs(node, frame, node.user_instruction, node.examples)
    prompts = [
        task_instructions.filter_formatter(
            proxy.lm,
            doc,
            inputs["user_instruction"],
            inputs["examples_multimodal_data"],
            inputs["examples_answers"],
            system_prompt=node.system_prompt,
            output_tokens=node.output_tokens,
        )
        for doc in inputs["docs"]
    ]
    return _early_exit_result(node, prompts, node.system_prompt, node.output_tokens, metric, proxy)


def _early_exit_result(
    node: BaseNode,
    prompts: list[Any],
    system_prompt: str | None,
    output_tokens: tuple[str, str],
    metric: costs.CostMetric,
    proxy: EarlyExitProxy,
    groups: list[list[int]] | None = None,
) -> OperatorCalibration:
    """Labels from one full forward over the prompts, and one candidate proxy per exit layer.

    The oracle's answer is the model's choice between the two answer tokens, which is also how a
    row that does not exit is decided. Prompts that share an id in one of ``groups`` are held out
    together when the heads are scored.
    """
    if metric == "dollars":
        raise ValueError("cost_metric='dollars' cannot price an early exit; use 'seconds' or a declared cost.")
    calibration = calibrate_early_exit(proxy, with_answer_prefix(prompts, system_prompt), output_tokens, groups)
    declared = costs.declared(metric, node, "lm") if costs.is_declared(metric) else None
    result = OperatorCalibration(
        cost=calibration.oracle_seconds if declared is None else declared,
        selectivity=float(np.mean(calibration.labels)),
        labels=calibration.labels,
    )
    depth = calibration.num_layers
    for exit_layer in calibration.layers:
        cost, escalation = exit_layer.prefix_seconds, exit_layer.continuation_seconds
        if declared is not None:
            # A row that stops after L of N layers costs L / N of a call; one that continues, a whole call.
            cost, escalation = declared * exit_layer.layer / depth, declared * (depth - exit_layer.layer) / depth
        held_out = [i for i, usable in enumerate(exit_layer.held_out) if usable]
        result.proxies.append(
            ProxyCalibration(
                EARLY_EXIT,
                exit_layer.scores,
                cost,
                escalation,
                exit_layer=exit_layer.layer,
                head_path=exit_layer.head_path,
                rows=None if len(held_out) == len(exit_layer.scores) else held_out,
            )
        )
    if not result.proxies:
        result.note = "no exit layer's head could rank the rows"
    return result


def _calibrate_filter(node: SemFilterNode, frame: pd.DataFrame, metric: costs.CostMetric) -> OperatorCalibration:
    rows = len(frame)
    oracle = lotus.settings.lm
    chain_of_thought = node.strategy in (ReasoningStrategy.COT, ReasoningStrategy.ZS_COT)
    if isinstance(lotus.settings.helper_lm, EarlyExitProxy) and not chain_of_thought:
        return _calibrate_filter_exits(node, frame, metric, lotus.settings.helper_lm)
    output, oracle_cost = costs.measure(
        metric,
        node,
        "lm",
        oracle,
        rows,
        lambda: _run_filter(node, frame, oracle, node.user_instruction, node.examples, False),
    )
    labels = [bool(x) for x in output.outputs]
    result = OperatorCalibration(cost=oracle_cost, selectivity=float(np.mean(labels)) if labels else 1.0, labels=labels)

    helper = lotus.settings.helper_lm
    if chain_of_thought:
        result.note = "a proxy cannot answer with chain-of-thought"
    elif not isinstance(helper, lotus.models.LM):
        result.note = "no helper_lm is configured"
    elif not (_single_token(oracle, node.output_tokens) and _single_token(helper, node.output_tokens)):
        result.note = "the output tokens are not single tokens for both models"
    else:
        helper_output, helper_cost = costs.measure(
            metric,
            node,
            HELPER_LM,
            helper,
            rows,
            lambda: _run_filter(node, frame, helper, _helper_instruction(node), node.helper_examples, True),
        )
        scores = helper.format_logprobs_for_filter_cascade(
            helper_output.logprobs, output_tokens=node.output_tokens
        ).positive_probs
        result.proxies.append(ProxyCalibration(HELPER_LM, [float(s) for s in scores], helper_cost))
    return result


@dataclass
class Sampling:
    """Where calibration gets its data and how it prices it."""

    #: The calibration sample of a logical plan's table and the table's rows at execution.
    table: Callable[[LogicalPlan], tuple[pd.DataFrame, float]]
    #: Runs a LazyFrame that is used as written (a sem_sim_join's right input) on the training data.
    resolve: Callable[[Any], Any]
    cost_metric: costs.CostMetric
    #: Share of a join's sample pairs the oracle labels.
    join_sample_ratio: float = 0.05
    seed: int = 42


def _examples(node: SemJoinNode, left_col: str, right_col: str) -> dict[str, Any]:
    """A join's few-shot examples, as ``DataFrame.sem_join`` prepares them."""
    if node.examples is None:
        return {}
    reasoning = node.examples["Reasoning"].tolist() if node.strategy == ReasoningStrategy.COT else None
    return {
        "examples_multimodal_data": task_instructions.df2multimodal_info(node.examples, [left_col, right_col]),
        "examples_answers": node.examples["Answer"].tolist(),
        "cot_reasoning": reasoning,
    }


def _pair_scores(left: pd.Series, right: pd.Series) -> np.ndarray:
    """The similarity of every pair, as the join cascade computes it when it runs."""
    with tempfile.TemporaryDirectory() as index_dir:
        indexed = right.to_frame().sem_index(right.name, index_dir)
        out = left.to_frame().sem_sim_join(
            indexed, left_on=left.name, right_on=right.name, K=len(right), keep_index=True
        )
    scores = np.full((len(left), len(right)), np.nan)
    rows, cols = out["_left_id"].to_numpy(dtype=int), out["_right_id"].to_numpy(dtype=int)
    scores[rows, cols] = np.clip(out["_scores"].to_numpy(dtype=float), 0.0, 1.0)
    return scores


def _runs_as_calibrated(plan: LogicalPlan, ops: list[Operator]) -> bool:
    """Whether the rows a logical plan has after ``ops`` are the ones it has there at execution.

    True for a DataFrame written into the pipeline. A table from ``train_data`` stands in for
    other rows, and a join pairs the table with rows that may be new.
    """
    return plan.frame is not None and not any(op.kind in (Kind.JOIN, Kind.EXPAND) for op in ops)


def _calibrate_sem_join(
    node: SemJoinNode, left: pd.DataFrame, right: pd.DataFrame, sampling: Sampling, new_rows: tuple[bool, bool]
) -> tuple[OperatorCalibration, pd.DataFrame]:
    """Oracle answers and embedding similarities on a uniform sample of the pairs.

    ``new_rows`` says, for the left and the right input, whether the join will run on rows other
    than the sample's. An exit head is then scored on each pair by a head trained on no pair of
    that pair's row: a head that has seen a row in other pairs scores its pairs better than
    those of a new row.
    """
    metric, oracle = sampling.cost_metric, lotus.settings.lm
    assert oracle is not None
    left_on, right_on = join_columns(node.join_instruction, left.columns, right.columns)
    left_values = left[real_column(left_on)].reset_index(drop=True).rename(left_on)
    right_values = right[real_column(right_on)].reset_index(drop=True).rename(right_on)

    pairs = len(left) * len(right)
    count = min(pairs, max(MIN_JOIN_PAIRS, math.ceil(sampling.join_sample_ratio * pairs)))
    chosen = np.sort(np.random.default_rng(sampling.seed).choice(pairs, size=count, replace=False))
    left_rows, right_rows = chosen // len(right), chosen % len(right)
    left_docs = task_instructions.df2multimodal_info(left_values.to_frame(), [left_on])
    right_docs = task_instructions.df2multimodal_info(right_values.to_frame(), [right_on])
    docs = [
        task_instructions.merge_multimodal_info([left_docs[i]], [right_docs[j]])[0]
        for i, j in zip(left_rows, right_rows)
    ]
    examples = _examples(node, real_column(left_on), real_column(right_on))
    helper = lotus.settings.helper_lm
    if isinstance(helper, EarlyExitProxy) and node.strategy not in (ReasoningStrategy.COT, ReasoningStrategy.ZS_COT):
        # On an early-exit model the exit layers are proxies too, each paid per pair.
        answers = lotus.sem_ops.sem_join.JOIN_ANSWER_TOKENS
        prompts = [
            task_instructions.filter_formatter(
                oracle,
                doc,
                node.join_instruction,
                examples.get("examples_multimodal_data"),
                examples.get("examples_answers"),
                output_tokens=answers,
            )
            for doc in docs
        ]
        # Rows with the same text make the same half of a prompt, so they are one group.
        groups = [
            pd.factorize(values.astype(str))[0][rows].tolist()
            for values, rows, new in zip((left_values, right_values), (left_rows, right_rows), new_rows)
            if new
        ]
        result = _early_exit_result(node, prompts, None, answers, metric, helper, groups)
    else:
        output, oracle_cost = costs.measure(
            metric,
            node,
            "lm",
            oracle,
            count,
            lambda: sem_filter(
                docs,
                oracle,
                node.join_instruction,
                default=node.default,
                strategy=node.strategy,
                progress_bar_desc="Calibrating join",
                **examples,
            ),
        )
        result = OperatorCalibration(cost=oracle_cost, labels=[bool(x) for x in output.outputs])
    assert result.labels is not None
    labels = result.labels
    result.selectivity = float(np.mean(labels))

    if lotus.settings.rm is None or lotus.settings.vs is None:
        result.note = result.note or "no retrieval model and vector store are configured"
    else:
        scores, side_cost = costs.measure(
            metric, node, "rm", None, len(left) + len(right), lambda: _pair_scores(left_values, right_values)
        )
        result.proxies.append(ProxyCalibration(EMBEDDING, [float(x) for x in scores[left_rows, right_rows]], side_cost))

    # The matching pairs, shaped as DataFrame.sem_join returns them.
    shared = [col for col in left.columns if col in right.columns]
    matched = np.asarray(labels, dtype=bool)
    left_part = left.rename(columns={col: f"{col}:left" for col in shared}).iloc[left_rows[matched]]
    right_part = right.rename(columns={col: f"{col}:right" for col in shared}).iloc[right_rows[matched]]
    joined = pd.concat([left_part.reset_index(drop=True), right_part.reset_index(drop=True)], axis=1)
    if node.return_explanations:
        joined.insert(len(left_part.columns), f"explanation{node.suffix}", None)
    return result, joined


def _calibrate_merge(op: Operator, left: pd.DataFrame, right: pd.DataFrame) -> tuple[OperatorCalibration, pd.DataFrame]:
    """An exact join: free, and its share of matching pairs is that of the samples."""
    joined = op.node(left, lambda ref: right)
    if not isinstance(joined, pd.DataFrame):
        raise ValueError("the merge does not return a table")
    return OperatorCalibration(selectivity=len(joined) / (len(left) * len(right))), joined


def _changed(frame: pd.DataFrame, out: pd.DataFrame) -> list[str]:
    """Columns an operator adds, or overwrites with other values."""
    return [str(c) for c in out.columns if c not in frame.columns or not out[c].equals(frame[c])]


def _filter_frame(reads: frozenset[str], frame: pd.DataFrame, inputs: list[pd.DataFrame]) -> pd.DataFrame:
    """The rows a filter written after a join is calibrated on.

    A join repeats the rows of its inputs, once per match. A filter is certified on distinct
    rows, so it is calibrated on the join input that has the columns it reads. Failing that, on
    the joined rows that differ in those columns.
    """
    if not inputs or not reads:
        return frame
    for candidate in inputs:
        if reads <= set(candidate.columns):
            return candidate
    if reads <= set(frame.columns):
        try:
            return frame.drop_duplicates(subset=sorted(reads))
        except TypeError:  # unhashable values
            pass
    return frame


def calibrate_plan(
    plan: LogicalPlan, sampling: Sampling
) -> tuple[Calibration, pd.DataFrame | None, list[pd.DataFrame]]:
    """Calibrate a logical plan and the plans it reads from.

    Records on each operator the columns it writes and removes. Returns the calibration, the sample
    as the plan's operators leave it (``None`` if some could not be calibrated), and the samples its
    joins read, smallest first.
    """
    ops, metric = plan.ops, sampling.cost_metric
    branches = [calibrate_plan(branch, sampling)[:2] for branch in plan.branches]
    inputs: list[pd.DataFrame] = []
    calibration = Calibration(
        signatures=[signature(op.node) for op in ops],
        sample_size=0,
        table_cardinality=0.0,
        operators=[OperatorCalibration() for _ in ops],
        tail_start=0,
        branches=[branch for branch, _ in branches],
    )
    if plan.union is None:
        frame, calibration.table_cardinality = sampling.table(plan)
    elif any(branch_frame is None for _, branch_frame in branches):
        return calibration, None, inputs
    else:
        frame = plan.union.fn([branch_frame for _, branch_frame in branches], **(plan.union.kwargs or {}))
        calibration.table_cardinality = sum(branch.output_rows() for branch, _ in branches)
    calibration.sample_size, calibration.columns = len(frame), [str(col) for col in frame.columns]
    calibration.output_columns = list(calibration.columns)
    most_rows = len(frame)
    # Rows reaching each operator at execution if the plan ran as written.
    expected = float(calibration.table_cardinality)

    for position, op in enumerate(ops):
        node, result, rows = op.node, calibration.operators[position], len(frame)
        if op.kind == Kind.TERMINAL or (op.kind == Kind.OPAQUE and not isinstance(node, PandasOpNode)):
            return calibration, None, inputs
        try:
            filter_frame = _filter_frame(op.reads, frame, inputs)
            if len(filter_frame if op.kind == Kind.FILTER else frame) == 0:
                raise ValueError("no sample row reaches it")
            if op.kind == Kind.FILTER:
                assert isinstance(node, SemFilterNode)
                result = _calibrate_filter(node, filter_frame, metric)
            elif op.kind == Kind.PANDAS_FILTER:
                result.selectivity = len(node(frame)) / rows
            elif op.kind == Kind.WHOLE_TABLE:
                if op.out_rows is not None:
                    result.selectivity = min(1.0, op.out_rows / expected) if expected > 0 else 1.0
                elif isinstance(node, PandasOpNode):
                    result.selectivity = len(node(frame)) / rows
            elif op.kind == Kind.JOIN:
                assert op.right is not None
                right, right_frame, right_inputs = calibrate_plan(op.right, sampling)
                if right_frame is None or len(right_frame) == 0:
                    raise ValueError("its right input could not be calibrated")
                if isinstance(node, SemJoinNode):
                    new_rows = (
                        not _runs_as_calibrated(plan, ops[:position]),
                        not _runs_as_calibrated(op.right, op.right.ops),
                    )
                    result, joined = _calibrate_sem_join(node, frame, right_frame, sampling, new_rows)
                else:
                    result, joined = _calibrate_merge(op, frame, right_frame)
                result.right = right
                given = set(frame.columns) | set(right_frame.columns)
                result.writes = [str(c) for c in joined.columns if c not in given]
                result.removes = [str(c) for c in given if c not in joined.columns]
                inputs += right_inputs + [frame, right_frame]
                frame = joined
                expected *= right.output_rows()
            elif op.kind == Kind.EXPAND:
                out, result.cost = costs.measure(metric, node, "rm", None, rows, lambda: node(frame, sampling.resolve))
                result.selectivity = len(out) / rows
                result.writes = [str(c) for c in out.columns if c not in frame.columns]
                result.removes = [str(c) for c in frame.columns if c not in out.columns]
                inputs.append(frame)
                frame = out
            elif op.runs_on_sample:
                out, result.cost = costs.measure(
                    metric, node, _role(node), lotus.settings.lm, rows, lambda: node(frame)
                )
                if not _same_rows(out, frame):
                    raise ValueError("the operator does not return the rows it was given")
                result.writes = _changed(frame, out)
                result.removes = [str(c) for c in frame.columns if c not in out.columns]
                frame = out
            elif isinstance(node, SemIndexNode) and costs.is_declared(metric):
                # Indexing writes to the user's index directory, so it is not run here.
                result.cost = costs.declared(metric, node, "rm")
        except Exception as error:
            lotus.logger.warning(
                f"MooseOptimizer: could not calibrate {node.signature()} ({error}); "
                "it and the operators after it stay as written."
            )
            return calibration, None, inputs
        if len(frame) > most_rows:
            frame = frame.sample(n=most_rows, random_state=sampling.seed)
        expected *= result.selectivity
        calibration.operators[position] = result
        calibration.tail_start = position + 1
        calibration.output_columns = [str(col) for col in frame.columns]
        op.writes |= set(result.writes)
        op.removes |= set(result.removes)

    return calibration, frame, inputs


def calibrate_pipeline(plan: LogicalPlan, sampling: Sampling) -> Calibration:
    """Calibrate a whole pipeline on its calibration samples."""
    if lotus.settings.lm is None:
        raise ValueError("MooseOptimizer needs an oracle: configure one with lotus.settings.configure(lm=...)")
    if isinstance(lotus.settings.helper_lm, EarlyExitProxy):
        check_early_exit_settings()
    with lotus.settings.context(enable_cache=False):
        calibration = calibrate_plan(plan, sampling)[0]
    if calibration.sample_size == 0 and plan.union is None:
        raise ValueError("train_data has no rows to calibrate on")
    return calibration
