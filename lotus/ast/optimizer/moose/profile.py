"""Runs each operator of a pipeline on the calibration sample.

Every operator is profiled on the whole sample, not on the rows the operators before it keep, so
the measurements do not depend on the order the solver later picks. A filter is evaluated but not
applied; an operator that adds columns is applied, so later operators find their inputs.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import lotus
import lotus.nl_expression
from lotus.ast.nodes import BaseNode, LoadSemIndexNode, PandasFilterNode, PandasOpNode, SemFilterNode, SemIndexNode
from lotus.sem_ops.sem_filter import sem_filter
from lotus.templates import task_instructions
from lotus.types import ReasoningStrategy

from . import cost as costs
from .plan import Kind, Stage

HELPER_LM = "helper_lm"


@dataclass
class ProxyProfile:
    """One candidate proxy of a filter: its score for each sample row and what a call costs."""

    name: str
    scores: list[float]
    cost: float
    #: Cost of the oracle on a row the proxy passed on. ``None``: the oracle's usual cost.
    escalation_cost: float | None = None
    layer: int | None = None


@dataclass
class StageProfile:
    #: Cost of the operator per input row. For a filter, the cost of the oracle.
    cost: float = 0.0
    #: Share of input rows the operator keeps.
    keep: float = 1.0
    #: A filter's oracle answer for each sample row.
    labels: list[bool] | None = None
    proxies: list[ProxyProfile] = field(default_factory=list)
    writes: list[str] = field(default_factory=list)
    removes: list[str] = field(default_factory=list)
    note: str = ""


@dataclass
class Profile:
    """What profiling learned. ``stages`` is aligned with the pipeline's operators."""

    signatures: list[str]
    sample_size: int
    table_size: int
    stages: list[StageProfile]
    #: Operators from this position on could not be profiled and stay as written.
    tail_start: int

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self)))

    @classmethod
    def load(cls, path: str | Path) -> "Profile":
        data = json.loads(Path(path).read_text())
        stages = [
            StageProfile(**{**stage, "proxies": [ProxyProfile(**proxy) for proxy in stage["proxies"]]})
            for stage in data.pop("stages")
        ]
        return cls(stages=stages, **data)


def signature(node: BaseNode) -> str:
    """Identifies an operator, so a saved profile is not applied to another pipeline."""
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


def _run_filter(
    node: SemFilterNode, frame: pd.DataFrame, model: Any, instruction: str, examples: pd.DataFrame | None, proxy: bool
) -> Any:
    """One model's pass of a filter over the sample, with the arguments ``DataFrame.sem_filter`` builds."""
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
    return sem_filter(
        task_instructions.df2multimodal_info(frame, cols),
        model,
        lotus.nl_expression.nle2str(instruction, cols),
        default=node.default,
        examples_multimodal_data=examples_data,
        examples_answers=answers,
        cot_reasoning=reasoning,
        strategy=node.strategy,
        logprobs=proxy,
        safe_mode=False,
        progress_bar_desc="Profiling helper LM" if proxy else "Profiling oracle",
        additional_cot_instructions="" if proxy else node.additional_cot_instructions,
        system_prompt=node.system_prompt,
        output_tokens=node.output_tokens,
    )


def _helper_instruction(node: SemFilterNode) -> str:
    helper = node.cascade_args.helper_filter_instruction if node.cascade_args is not None else None
    return helper or node.user_instruction


def _profile_filter(node: SemFilterNode, frame: pd.DataFrame, metric: costs.CostMetric) -> StageProfile:
    rows = len(frame)
    oracle = lotus.settings.lm
    output, oracle_cost = costs.measure(
        metric,
        node,
        "lm",
        oracle,
        rows,
        lambda: _run_filter(node, frame, oracle, node.user_instruction, node.examples, False),
    )
    labels = [bool(x) for x in output.outputs]
    result = StageProfile(cost=oracle_cost, keep=float(np.mean(labels)) if labels else 1.0, labels=labels)

    helper = lotus.settings.helper_lm
    if not isinstance(helper, lotus.models.LM):
        result.note = "no helper_lm is configured"
    elif node.strategy in (ReasoningStrategy.COT, ReasoningStrategy.ZS_COT):
        result.note = "a helper LM cannot answer with chain-of-thought"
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
        result.proxies.append(ProxyProfile(HELPER_LM, [float(s) for s in scores], helper_cost))
    return result


def profile_pipeline(
    stages: list[Stage], sample: pd.DataFrame, table_size: int, cost_metric: costs.CostMetric
) -> Profile:
    """Profile ``stages`` on ``sample`` and record on each stage the columns it writes and removes."""
    if lotus.settings.lm is None:
        raise ValueError("MooseOptimizer needs an oracle: configure one with lotus.settings.configure(lm=...)")
    rows = len(sample)
    if rows == 0:
        raise ValueError("train_data has no rows to profile on")

    frame = sample
    profiles = [StageProfile() for _ in stages]
    tail_start = len(stages)
    with lotus.settings.context(enable_cache=False):
        for position, stage in enumerate(stages):
            node, result = stage.node, profiles[position]
            if stage.kind == Kind.TERMINAL or (stage.kind == Kind.OPAQUE and not isinstance(node, PandasOpNode)):
                tail_start = position
                break
            try:
                if stage.kind == Kind.FILTER:
                    assert isinstance(node, SemFilterNode)
                    profiles[position] = _profile_filter(node, frame, cost_metric)
                elif stage.kind == Kind.PANDAS_FILTER:
                    result.keep = len(node(frame)) / rows
                elif stage.kind == Kind.WHOLE_TABLE:
                    if isinstance(node, PandasOpNode) and stage.out_rows is None:
                        result.keep = len(node(frame)) / rows
                elif stage.kind in (Kind.ROW_LOCAL, Kind.OPAQUE):
                    if not stage.runs_on_sample:
                        # Indexing writes to the user's index directory, so it is not run here.
                        if isinstance(node, SemIndexNode) and costs.is_declared(cost_metric):
                            result.cost = costs.declared(cost_metric, node, "rm")
                        continue
                    out, result.cost = costs.measure(
                        cost_metric, node, _role(node), lotus.settings.lm, rows, lambda: node(frame)
                    )
                    if not _same_rows(out, frame):
                        raise ValueError("the operator does not return the rows it was given")
                    result.writes = [str(c) for c in out.columns if c not in frame.columns]
                    result.removes = [str(c) for c in frame.columns if c not in out.columns]
                    frame = out
            except Exception as error:
                lotus.logger.warning(
                    f"MooseOptimizer: could not profile {node.signature()} ({error}); "
                    "it and the operators after it stay as written."
                )
                tail_start = position
                break
            stage.writes |= set(profiles[position].writes)
            stage.removes |= set(profiles[position].removes)

    return Profile([signature(s.node) for s in stages], rows, table_size, profiles, tail_start)


def apply_columns(stages: list[Stage], profile: Profile) -> None:
    """Copy the columns recorded in a reloaded profile onto freshly built stages."""
    for stage, result in zip(stages, profile.stages):
        stage.writes |= set(result.writes)
        stage.removes |= set(result.removes)
