"""MOOSE: picks the operator order and the cascade of every filter for a whole-pipeline target."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import numpy as np
import pandas as pd

import lotus
from lotus.types import CascadeArgs, ProxyModel

from ...nodes import BaseNode, SemFilterNode, SourceNode
from ..base import BaseOptimizer
from . import accuracy
from . import cost as costs
from .plan import Kind, Stage, classify, dependencies
from .profile import (
    EARLY_EXIT,
    HELPER_LM,
    Profile,
    ProxyProfile,
    StageProfile,
    apply_columns,
    profile_pipeline,
    signature,
)
from .solver import (
    DiscreteProblem,
    LinearPricing,
    SolveConfig,
    build_threshold_sweeps,
    fixed_stage_operating_point,
    operating_point_menu,
    ordered_cascade_cost,
    pareto_filter,
    solve,
)
from .types import Key, Menus, OperatingPoint

if TYPE_CHECKING:
    from ...lazyframe import LazyFrame

PROXIES = (HELPER_LM, EARLY_EXIT)
_MIN_BUCKETS = 8


@dataclass
class OperatorReport:
    """What the optimizer decided for one operator, in execution order."""

    operator: str
    #: Cost per input row and share of input rows kept.
    cost: float
    keep: float
    #: ``None`` when the oracle answers every row.
    proxy: str | None = None
    layer: int | None = None
    neg_threshold: float | None = None
    pos_threshold: float | None = None
    #: Certified lower bounds of this operator on its own.
    precision: float = 1.0
    recall: float = 1.0
    note: str = ""


@dataclass
class MooseReport:
    operators: list[OperatorReport] = field(default_factory=list)
    #: Operators the optimizer left where they were written.
    unchanged: list[str] = field(default_factory=list)
    #: Expected cost per source row of the tuned plan, and of the pipeline as written on the oracle.
    expected_cost: float = 0.0
    oracle_cost: float = 0.0
    #: Certified lower bounds of the whole pipeline.
    precision: float = 1.0
    recall: float = 1.0
    failure_probability: float = 0.0
    solver: str = ""
    note: str = ""

    def __str__(self) -> str:
        lines = [
            f"MOOSE plan ({self.solver or 'not optimized'}): certified precision {self.precision:.3f}, "
            f"recall {self.recall:.3f}, each with failure probability {self.failure_probability:g}",
            f"expected cost per row {self.expected_cost:.4g} (oracle plan as written: {self.oracle_cost:.4g})",
        ]
        for number, op in enumerate(self.operators, 1):
            line = f"{number}. {op.operator}  cost={op.cost:.4g} keep={op.keep:.3f}"
            if op.proxy is not None:
                layer = f"@{op.layer}" if op.layer is not None else ""
                line += (
                    f"  proxy={op.proxy}{layer} reject<={op.neg_threshold:.4g} accept>={op.pos_threshold:.4g}"
                    f" precision>={op.precision:.3f} recall>={op.recall:.3f}"
                )
            lines.append(line + (f"  [{op.note}]" if op.note else ""))
        lines += [f"-  {name}  [left as written]" for name in self.unchanged]
        return "\n".join(lines + ([self.note] if self.note else []))


class MooseOptimizer(BaseOptimizer):
    """Minimises the cost of a pipeline subject to precision and recall targets on its result.

    The targets are relative to running every operator with ``lotus.settings.lm``. The optimizer
    profiles each operator on ``train_data``, then jointly picks the operator order and, for each
    ``sem_filter``, a helper-LM cascade with thresholds certified on that sample. The guarantee
    holds if ``train_data`` is a uniform sample of the data later executed.

    Args:
        precision_target: Lower bound on the precision of the pipeline's result.
        recall_target: Lower bound on its recall.
        failure_probability: Probability, per target, that the bound does not hold. It is split
            evenly over the tuned operators.
        cost_metric: ``"seconds"`` or ``"dollars"`` measured while profiling, a mapping with the
            cost of one call to ``"lm"``, ``"helper_lm"`` and ``"rm"``, or a function
            ``fn(node, model) -> float`` giving it per operator.
        reorder: If False, operators keep their order and only cascades are chosen.
        proxies: Proxy kinds to consider. Defaults to every kind the settings provide.
        sample_ratio: Profile on a uniform subsample of ``train_data`` of this share.
        sample_seed: Seed of that subsample.
        table_sizes: Rows of the table at execution. Defaults to the size of ``train_data``.
        assume_whole_table_preserves_accuracy: Tune filters that run before a top-K, ``head`` or
            dedup. By default they stay on the oracle, because such an operator can amplify the
            errors of its input.
        profile_path: Save the profile here, or reuse the one saved here.
        max_threshold_levels: Thresholds kept per operator and axis.
        budget_buckets: Resolution of the accuracy budget in the dynamic program.
        max_states: Largest dynamic program to run; beyond it the resolution is lowered.

    Example::

        optimizer = MooseOptimizer(precision_target=0.9, recall_target=0.9)
        tuned = lf.optimize([optimizer], train_data=sample_df)
        print(optimizer.report)
        result = tuned.execute(df)
    """

    requires_train_data: bool = True

    def __init__(
        self,
        precision_target: float,
        recall_target: float,
        failure_probability: float = 0.2,
        cost_metric: costs.CostMetric = "seconds",
        reorder: bool = True,
        proxies: Sequence[str] | None = None,
        sample_ratio: float | None = None,
        sample_seed: int = 42,
        table_sizes: int | dict["LazyFrame", int] | None = None,
        assume_whole_table_preserves_accuracy: bool = False,
        profile_path: str | Path | None = None,
        max_threshold_levels: int = 64,
        budget_buckets: int = 96,
        max_states: int = 2_000_000,
    ) -> None:
        for name, value in (("precision_target", precision_target), ("recall_target", recall_target)):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1, got {value}")
        if not 0.0 < failure_probability < 1.0:
            raise ValueError(f"failure_probability must be between 0 and 1, got {failure_probability}")
        costs.validate(cost_metric)
        unknown = set(proxies or ()) - set(PROXIES)
        if unknown:
            raise ValueError(f"unknown proxies {sorted(unknown)}; choose from {list(PROXIES)}")
        self.precision_target = precision_target
        self.recall_target = recall_target
        self.failure_probability = failure_probability
        self.cost_metric = cost_metric
        self.reorder = reorder
        self.proxies = tuple(PROXIES if proxies is None else proxies)
        self.sample_ratio = sample_ratio
        self.sample_seed = sample_seed
        self.table_sizes = table_sizes
        self.assume_whole_table_preserves_accuracy = assume_whole_table_preserves_accuracy
        self.profile_path = Path(profile_path) if profile_path is not None else None
        self.max_threshold_levels = max_threshold_levels
        self.budget_buckets = budget_buckets
        self.max_states = max_states
        self.report = MooseReport()

    # ------------------------------------------------------------------
    # Entry points
    # ------------------------------------------------------------------

    def optimize(
        self,
        nodes: list[BaseNode],
        train_data: dict["LazyFrame", pd.DataFrame] | pd.DataFrame | None = None,
    ) -> list[BaseNode]:
        """Profile the pipeline on ``train_data`` (or reuse a saved profile) and tune it."""
        if self.profile_path is not None and self.profile_path.exists():
            profile = Profile.load(self.profile_path)
        elif train_data is None:
            raise ValueError(
                "MooseOptimizer requires train_data. Pass it via lf.optimize([optimizer], train_data=...)."
            )
        else:
            profile = self.profile(nodes, train_data)
            if self.profile_path is not None:
                profile.save(self.profile_path)
        return self.tune(nodes, profile)

    def profile(self, nodes: list[BaseNode], train_data: dict["LazyFrame", pd.DataFrame] | pd.DataFrame) -> Profile:
        """Run every operator on the sample. The result can be tuned for several targets."""
        source, stages = self._stages(nodes)
        sample, table_size = self._sample(source, train_data)
        return profile_pipeline(stages, sample, table_size, self.cost_metric)

    def tune(self, nodes: list[BaseNode], profile: Profile) -> list[BaseNode]:
        """Pick the order and the cascades from a profile, without calling a model."""
        source, stages = self._stages(nodes)
        if [signature(stage.node) for stage in stages] != profile.signatures:
            raise ValueError("The profile was made for a different pipeline.")
        apply_columns(stages, profile)
        head, tail = stages[: profile.tail_start], stages[profile.tail_start :]
        self.report = MooseReport(
            unchanged=[stage.node.signature() for stage in tail], failure_probability=self.failure_probability
        )
        if not head:
            self.report.note = "Nothing to optimize."
            return nodes

        # An operator that may amplify errors in its input needs that input to be exact.
        barriers = [stage.index for stage in head if self._needs_exact_input(stage)]
        if tail and tail[0].kind != Kind.TERMINAL:
            barriers.append(tail[0].index)
        last_barrier = max(barriers, default=-1)

        notes: dict[int, str] = {}
        candidates: dict[int, list[ProxyProfile]] = {}
        for stage in head:
            if stage.kind != Kind.FILTER:
                continue
            result = profile.stages[stage.index]
            if stage.index < last_barrier:
                notes[stage.index] = f"kept on the oracle: {stages[last_barrier].node.signature()} needs exact input"
            elif not [p for p in result.proxies if p.name in self.proxies]:
                notes[stage.index] = f"kept on the oracle: {result.note or 'no proxy was requested'}"
            else:
                candidates[stage.index] = [p for p in result.proxies if p.name in self.proxies]

        menus = self._menus(head, profile, candidates)
        keys = tuple(stage.index for stage in head)
        problem = DiscreteProblem(menus, dependencies(head, self.reorder), keys=keys, selectable=tuple(candidates))
        target = (self.precision_target, self.recall_target, 1.0 - self.failure_probability)
        allocation = solve(problem, target, self._solve_config(len(head)))
        if allocation is None:
            self.report.note = "No plan was found; the pipeline is unchanged."
            lotus.logger.warning(f"MooseOptimizer: {self.report.note}")
            return nodes

        by_index: dict[Key, Stage] = {stage.index: stage for stage in head}
        ordered = [by_index[key] for key in allocation.order]
        certified = self._derive_type(ordered, allocation.plan, tail)
        if not accuracy.meets(certified, self.precision_target, self.recall_target):
            self.report.note = "The plan found does not meet the target under the composition rules; unchanged."
            lotus.logger.warning(f"MooseOptimizer: {self.report.note}")
            return nodes
        assert certified is not None

        share = self.failure_probability / max(len(candidates), 1)
        new_nodes: list[BaseNode] = [source]
        for stage in ordered:
            point = allocation.plan[stage.index]
            node = stage.node
            if isinstance(node, SemFilterNode) and stage.kind == Kind.FILTER:
                proxies = profile.stages[stage.index].proxies
                node = node.model_copy(update={"cascade_args": self._cascade_args(node, point, share, proxies)})
            new_nodes.append(node)
            self.report.operators.append(self._operator_report(stage, point, notes.get(stage.index, "")))

        self.report.precision, self.report.recall = certified
        self.report.expected_cost = allocation.cost
        self.report.oracle_cost = ordered_cascade_cost(
            [self._fixed_point(stage, profile.stages[stage.index]) for stage in head], list(range(len(head)))
        )
        self.report.solver = allocation.solver
        return new_nodes + [stage.node for stage in tail]

    # ------------------------------------------------------------------
    # Steps
    # ------------------------------------------------------------------

    @staticmethod
    def _stages(nodes: list[BaseNode]) -> tuple[SourceNode, list[Stage]]:
        if not nodes or not isinstance(nodes[0], SourceNode):
            raise ValueError("MooseOptimizer needs a pipeline that starts from a source table.")
        return nodes[0], [classify(index, node) for index, node in enumerate(nodes[1:])]

    def _sample(
        self, source: SourceNode, train_data: dict["LazyFrame", pd.DataFrame] | pd.DataFrame
    ) -> tuple[pd.DataFrame, int]:
        if isinstance(train_data, pd.DataFrame):
            table = train_data
        elif source.lazyframe_ref in train_data:
            table = train_data[source.lazyframe_ref]
        elif len(train_data) == 1:
            table = next(iter(train_data.values()))
        else:
            raise ValueError("train_data has no DataFrame for this pipeline's source.")
        size = self.table_sizes
        if isinstance(size, dict):
            size = size.get(source.lazyframe_ref)
        sample = table
        if self.sample_ratio is not None:
            sample = table.sample(frac=self.sample_ratio, random_state=self.sample_seed)
        return sample, int(size) if size is not None else len(table)

    def _needs_exact_input(self, stage: Stage) -> bool:
        if stage.kind == Kind.WHOLE_TABLE:
            return not self.assume_whole_table_preserves_accuracy
        return stage.kind == Kind.OPAQUE

    @staticmethod
    def _fixed_point(stage: Stage, result: StageProfile) -> OperatingPoint:
        """The point of an operator run as written, a filter on the oracle."""
        return replace(fixed_stage_operating_point(result.cost, None), s=result.keep)

    def _menus(self, head: list[Stage], profile: Profile, candidates: dict[int, list[ProxyProfile]]) -> Menus:
        # A whole-table operator with a fixed output size keeps K of the rows reaching it. The
        # operators that change that number cannot cross it, so it follows from the written order.
        rows = float(profile.table_size)
        for stage in head:
            result = profile.stages[stage.index]
            if stage.kind == Kind.WHOLE_TABLE and stage.out_rows is not None:
                result.keep = min(1.0, stage.out_rows / rows) if rows > 0 else 1.0
            if stage.changes_rows:
                rows *= result.keep

        # The union bound over the tuned operators, on each of the two axes.
        confidence = 1.0 - self.failure_probability / max(len(candidates), 1)
        menus: Menus = {}
        for stage in head:
            result = profile.stages[stage.index]
            points = [self._fixed_point(stage, result)]
            if stage.index in candidates:
                labels = np.asarray(result.labels, dtype=bool)
                proxies = candidates[stage.index]
                for proxy in proxies:
                    escalation = result.cost if proxy.escalation_cost is None else proxy.escalation_cost
                    certify_on = slice(None) if proxy.rows is None else proxy.rows
                    scores = np.asarray(proxy.scores, dtype=float)[certify_on]
                    points += operating_point_menu(
                        build_threshold_sweeps(scores, labels[certify_on]),
                        proxy.cost,
                        result.cost,
                        precision_confidence=confidence,
                        recall_confidence=confidence,
                        max_axis=self.max_threshold_levels,
                        proxy_impl_id=proxy.name,
                        family_size=len(proxies),
                        include_pure_oracle=False,
                        pricing=LinearPricing(proxy.cost, escalation),
                        layer_candidate=proxy.layer,
                    )
                points = pareto_filter(points)
            menus[stage.index] = points
        return menus

    def _solve_config(self, num_stages: int) -> SolveConfig:
        # The joint order-and-budget search has 2^stages * (buckets + 1)^2 states. A long pipeline
        # gets a coarser budget instead of no search at all.
        buckets = self.budget_buckets
        while buckets > _MIN_BUCKETS and (1 << num_stages) * (buckets + 1) ** 2 > self.max_states:
            buckets //= 2
        return SolveConfig(k_buckets=buckets, max_theoretical_states=self.max_states)

    def _derive_type(self, ordered: list[Stage], plan: dict, tail: list[Stage]) -> accuracy.AccuracyType:
        """The type of the finished plan under the composition rules, independent of the solver."""
        current = accuracy.EXACT
        for stage in ordered:
            point = plan[stage.index]
            if stage.kind == Kind.FILTER:
                current = accuracy.select(current, (point.pi, point.rho))
            elif self._needs_exact_input(stage):
                current = accuracy.exact_inputs_only([current])
            else:
                current = accuracy.select(current)
        if tail and tail[0].kind != Kind.TERMINAL:
            current = accuracy.exact_inputs_only([current])
        return current

    @staticmethod
    def _cascade_args(
        node: SemFilterNode, point: OperatingPoint, failure_probability: float, proxies: list[ProxyProfile]
    ) -> CascadeArgs | None:
        exits = {proxy.layer: proxy.head_path for proxy in proxies if proxy.name == EARLY_EXIT}
        if exits:
            # The labels came from the model's choice between the answer tokens, so every row is
            # decided that way: one that exits by the head, any other by the full model.
            layer = None if point.pure_oracle else point.layer_candidate
            return CascadeArgs(
                recall_target=point.rho,
                precision_target=point.pi,
                failure_probability=failure_probability,
                proxy_model=ProxyModel.EARLY_EXIT,
                early_exit_layer=layer,
                early_exit_head=exits.get(layer),
                filter_pos_cascade_threshold=point.pos_threshold,
                filter_neg_cascade_threshold=point.neg_threshold,
            )
        if point.pure_oracle:
            return None
        helper_instruction = node.cascade_args.helper_filter_instruction if node.cascade_args is not None else None
        return CascadeArgs(
            recall_target=point.rho,
            precision_target=point.pi,
            failure_probability=failure_probability,
            proxy_model=ProxyModel.HELPER_LM,
            helper_filter_instruction=helper_instruction,
            calibrate_proxy_scores=False,
            filter_pos_cascade_threshold=point.pos_threshold,
            filter_neg_cascade_threshold=point.neg_threshold,
        )

    @staticmethod
    def _operator_report(stage: Stage, point: OperatingPoint, note: str) -> OperatorReport:
        report = OperatorReport(stage.node.signature(), cost=point.r, keep=point.s, note=note)
        if stage.kind == Kind.FILTER and not point.pure_oracle:
            report.proxy, report.layer = point.proxy_impl_id, point.layer_candidate
            report.neg_threshold, report.pos_threshold = point.neg_threshold, point.pos_threshold
            report.precision, report.recall = point.pi, point.rho
        return report
