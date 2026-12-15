"""MOOSE: picks the operator order and the cascade of every filter and join for a whole-pipeline target."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import numpy as np
import pandas as pd

import lotus
from lotus.types import CascadeArgs, ProxyModel

from ...nodes import BaseNode, SemFilterNode, SemJoinNode
from ..base import BaseOptimizer
from . import accuracy
from . import cost as costs
from .groups import Groups, Step, solve_groups
from .plan import Block, Chain, ColumnOrderNode, FrameNode, Kind, Stage, build_block, chain_of, dependencies
from .profile import (
    EARLY_EXIT,
    EMBEDDING,
    HELPER_LM,
    Profile,
    ProxyProfile,
    Sampling,
    StageProfile,
    profile_pipeline,
)
from .solver import (
    DiscreteProblem,
    LinearPricing,
    SolveConfig,
    build_threshold_sweeps,
    fixed_stage_operating_point,
    operating_point_menu,
    pareto_filter,
    solve,
)
from .types import OperatingPoint

if TYPE_CHECKING:
    from ...lazyframe import LazyFrame

PROXIES = (HELPER_LM, EARLY_EXIT, EMBEDDING)
_MIN_BUCKETS = 8
#: Shares of an accuracy budget tried when it is split between a union and the operators after
#: it, or between the branches of a union.
_SPLITS = (0.0, 0.25, 0.5, 0.75, 1.0)


@dataclass
class _Plan:
    """A block with what the optimizer may choose in it, and the same for its unions' branches."""

    block: Block
    #: The proxies of each operator that is tuned, by its position in the block.
    candidates: dict[int, list[ProxyProfile]] = field(default_factory=dict)
    notes: dict[int, str] = field(default_factory=dict)
    #: Why the unions the block reads must be exact, if they must.
    exact_unions: str | None = None
    #: Branch plans of each union, by the position of its table.
    children: dict[int, list["_Plan"]] = field(default_factory=dict)
    menus: list[list[OperatingPoint]] = field(default_factory=list)
    #: For a join, the cost per row of either input of comparing embeddings.
    embedding_costs: list[float] = field(default_factory=list)

    def side_cost(self, position: int, point: OperatingPoint) -> float:
        return self.embedding_costs[position] if point.proxy_impl_id == EMBEDDING else 0.0

    def steps(self, after: list[set[int]]) -> list[Step]:
        ops, results = self.block.ops, self.block.results
        return [
            Step(op.tables, results[i].keep, frozenset(after[i]), op.left_tables, op.right_tables)
            for i, op in enumerate(ops)
        ]

    def groups(self, reorder: bool = True) -> Groups:
        sizes = [table.size for table in self.block.tables]
        return Groups(sizes, self.steps(dependencies(self.block.ops, reorder)))


@dataclass
class _Solved:
    """The plan chosen for a block: the order and point of its operators, and its unions' plans."""

    cost: float
    order: list[int]
    points: list[OperatingPoint]
    solver: str = ""
    unions: dict[int, list["_Solved"]] = field(default_factory=dict)


def _within(target: float, share: float) -> float:
    """The bound whose error odds, ``1 / bound - 1``, are ``share`` of the target's."""
    return 0.0 if target <= 0.0 else 1.0 / (1.0 + share * (1.0 / target - 1.0))


def _with_right(node: BaseNode, right: list[BaseNode]) -> BaseNode:
    """A join node reading its right input from the LazyFrame made of ``right``."""
    from ...lazyframe import LazyFrame

    first = right[0]
    bare = len(right) == 1 and isinstance(first, FrameNode)
    frame = first.args[0] if isinstance(first, FrameNode) and bare else None
    lazy = None if bare else LazyFrame(_nodes=right)
    if isinstance(node, SemJoinNode):
        return node.model_copy(update={"right_lf": lazy, "right_df": frame, "right_source_node": None})
    args, kwargs = list(getattr(node, "args")), dict(getattr(node, "kwargs") or {})
    if args:
        args[0] = frame
    else:
        kwargs["right"] = frame
    update = {
        "args": tuple(args),
        "kwargs": kwargs or None,
        "lf_args": {"_lf_arg_0": lazy} if lazy is not None and args else None,
        "lf_kwargs": {"_lf_kwarg_right": lazy} if lazy is not None and not args else None,
    }
    return node.model_copy(update=update)


@dataclass
class OperatorReport:
    """What the optimizer decided for one operator, in execution order."""

    operator: str
    #: Cost per input row and rows out per input row. For a join, both are per pair of rows.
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
    #: Expected cost of the tuned plan, and of the pipeline as written on the oracle, both per
    #: row of the table the pipeline starts from.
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
    profiles each operator on ``train_data``, then jointly picks the operator order and a cascade
    for each ``sem_filter`` and ``sem_join``, with thresholds certified on that sample. Operators
    move across joins: a filter on one table may run before the join, in the join's right input,
    or after it. The guarantee holds if ``train_data`` is a uniform sample of the data later
    executed.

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
        table_sizes: Rows of the table at execution, or of each table, keyed like
            ``train_data``. Defaults to the size of ``train_data``.
        join_sample_ratio: Share of the pairs of a join's two samples that the oracle labels.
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
        join_sample_ratio: float = 0.05,
        assume_whole_table_preserves_accuracy: bool = False,
        profile_path: str | Path | None = None,
        max_threshold_levels: int = 64,
        budget_buckets: int = 192,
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
        self.join_sample_ratio = join_sample_ratio
        self.assume_whole_table_preserves_accuracy = assume_whole_table_preserves_accuracy
        self.profile_path = Path(profile_path) if profile_path is not None else None
        self.max_threshold_levels = max_threshold_levels
        self.budget_buckets = budget_buckets
        self.max_states = max_states
        self.report = MooseReport()
        self._solved: dict[tuple[int, float, float], _Solved | None] = {}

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
        from ...lazyframe import LazyFrame
        from ...run import LazyFrameRun

        sampling = Sampling(
            table=lambda chain: self._table(chain, train_data),
            resolve=LazyFrameRun(LazyFrame(), train_data)._resolve_ref,
            cost_metric=self.cost_metric,
            join_sample_ratio=self.join_sample_ratio,
            seed=self.sample_seed,
        )
        return profile_pipeline(self._chain(nodes), sampling)

    def tune(self, nodes: list[BaseNode], profile: Profile) -> list[BaseNode]:
        """Pick the order and the cascades from a profile, without calling a model."""
        chain = self._chain(nodes)
        if not profile.matches(chain):
            raise ValueError("The profile was made for a different pipeline.")
        plan = self._plan(build_block(chain, profile))
        plans = self._all(plan)
        self.report = MooseReport(
            unchanged=[stage.node.signature() for each in plans for stage in each.block.tail],
            failure_probability=self.failure_probability,
        )
        if not any(each.block.ops for each in plans):
            self.report.note = "Nothing to optimize."
            return nodes

        # The union bound over the tuned operators, on each of the two axes.
        share = self.failure_probability / max(sum(len(each.candidates) for each in plans), 1)
        for each in plans:
            self._set_menus(each, 1.0 - share)
        self._solved = {}
        solved = self._solve(plan, self.precision_target, self.recall_target)
        if solved is None:
            return self._unchanged(nodes, "No plan was found; the pipeline is unchanged.")
        certified = self._derive_type(plan, solved)
        if not accuracy.meets(certified, self.precision_target, self.recall_target):
            return self._unchanged(
                nodes, "The plan found does not meet the target under the composition rules; unchanged."
            )
        assert certified is not None

        self.report.operators = self._operator_reports(plan, solved)
        self.report.precision, self.report.recall = certified
        rows = max(plan.block.tables[0].size, 1.0)
        self.report.expected_cost = solved.cost / rows
        self.report.oracle_cost = sum(self._written_cost(each) for each in plans) / rows
        self.report.solver = ", ".join(sorted(self._solvers(solved)))
        return self._nodes(plan, solved, share)

    # ------------------------------------------------------------------
    # Steps
    # ------------------------------------------------------------------

    @staticmethod
    def _chain(nodes: list[BaseNode]) -> Chain:
        chain = chain_of(nodes)
        if chain is None:
            raise ValueError("MooseOptimizer needs a pipeline that starts from a source table or a concat.")
        return chain

    def _solvers(self, solved: _Solved) -> set[str]:
        below = [self._solvers(branch) for branches in solved.unions.values() for branch in branches]
        return {solved.solver}.union(*below) - {""}

    def _tail_needs_exact_input(self, tail: list[Stage]) -> Stage | None:
        """The first operator left as written that needs exact input, if one comes before a
        terminal operator. The others run on the oracle and keep the bounds of their input."""
        for stage in tail:
            if stage.kind == Kind.TERMINAL:
                return None
            if self._needs_exact_input(stage):
                return stage
        return None

    def _unchanged(self, nodes: list[BaseNode], note: str) -> list[BaseNode]:
        self.report.note = note
        lotus.logger.warning(f"MooseOptimizer: {note}")
        return nodes

    def _table(
        self, chain: Chain, train_data: dict["LazyFrame", pd.DataFrame] | pd.DataFrame
    ) -> tuple[pd.DataFrame, float]:
        """The calibration sample of a chain's table and its rows at execution.

        Sources are matched to ``train_data`` as execution matches them to its inputs.
        """
        if chain.frame is not None:
            return chain.frame, float(len(chain.frame))
        assert chain.source is not None
        ref = chain.source.lazyframe_ref
        table = train_data.get(ref) if isinstance(train_data, dict) and ref is not None else None
        if table is None and isinstance(train_data, pd.DataFrame):
            table = train_data
        elif table is None and len(train_data) == 1:
            table = next(iter(train_data.values()))
        if table is None:
            table = chain.source.df
        if table is None:
            raise ValueError("train_data has no DataFrame for one of the pipeline's sources")
        size = self.table_sizes.get(ref) if isinstance(self.table_sizes, dict) else self.table_sizes
        sample = table
        if self.sample_ratio is not None:
            sample = table.sample(frac=self.sample_ratio, random_state=self.sample_seed)
        return sample, float(size) if size is not None else float(len(table))

    def _needs_exact_input(self, stage: Stage) -> bool:
        if stage.kind == Kind.WHOLE_TABLE:
            return not self.assume_whole_table_preserves_accuracy
        return stage.kind == Kind.OPAQUE

    def _plan(self, block: Block, exact: str | None = None) -> _Plan:
        """Decide which operators of a block are tuned. ``exact`` says why none may be."""
        plan = _Plan(block)
        ops = block.ops
        # An operator that may amplify errors in its input needs that input to be exact: every
        # operator written before it stays on the oracle.
        reasons: dict[int, str] = {}
        for position, stage in enumerate(ops):
            before = range(stage.scope, position)
            if stage.takes_rows_by_position:
                reason = f"{stage.node.signature()} takes rows by position, and a join cascade reorders them"
                reasons.update({i: reason for i in before if ops[i].kind == Kind.JOIN})
            if self._needs_exact_input(stage):
                reason = f"{stage.node.signature()} needs exact input"
                reasons.update({i: reason for i in before})
                plan.exact_unions = reason
        barrier = self._tail_needs_exact_input(block.tail)
        if barrier is not None:
            exact = f"{barrier.node.signature()} needs exact input"
        if exact is not None:
            reasons = {position: exact for position in range(len(ops))}
            plan.exact_unions = exact

        for position, stage in enumerate(ops):
            if stage.kind != Kind.FILTER and not isinstance(stage.node, SemJoinNode):
                continue
            result = block.results[position]
            proxies = [proxy for proxy in result.proxies if proxy.name in self.proxies]
            if position in reasons:
                plan.notes[position] = f"kept on the oracle: {reasons[position]}"
            elif not proxies:
                plan.notes[position] = f"kept on the oracle: {result.note or 'no proxy was requested'}"
            else:
                plan.candidates[position] = proxies
        for position, table in enumerate(block.tables):
            if table.branches:
                plan.children[position] = [self._plan(branch, plan.exact_unions) for branch in table.branches]
        return plan

    def _all(self, plan: _Plan) -> list[_Plan]:
        """A plan and the plans of every union below it."""
        return [plan] + [each for branches in plan.children.values() for child in branches for each in self._all(child)]

    @staticmethod
    def _as_written(result: StageProfile) -> OperatingPoint:
        """The point of an operator run as written, a filter or join on the oracle."""
        return replace(fixed_stage_operating_point(result.cost, None), s=result.keep)

    def _set_menus(self, plan: _Plan, confidence: float) -> None:
        """The points each operator can run at: as written on the oracle, or a certified cascade."""
        block = plan.block
        plan.menus, plan.embedding_costs = [], [0.0] * len(block.ops)
        for position, stage in enumerate(block.ops):
            result = block.results[position]
            points = [self._as_written(result)]
            proxies = plan.candidates.get(position, [])
            labels = np.asarray(result.labels, dtype=bool)
            for proxy in proxies:
                # Embeddings are paid per row of a join's inputs, which the search adds itself.
                own_cost = 0.0 if proxy.name == EMBEDDING else proxy.cost
                if proxy.name == EMBEDDING:
                    plan.embedding_costs[position] = proxy.cost
                escalation = result.cost if proxy.escalation_cost is None else proxy.escalation_cost
                certify_on = slice(None) if proxy.rows is None else proxy.rows
                scores = np.asarray(proxy.scores, dtype=float)[certify_on]
                points += operating_point_menu(
                    build_threshold_sweeps(scores, labels[certify_on]),
                    own_cost,
                    result.cost,
                    precision_confidence=confidence,
                    recall_confidence=confidence,
                    max_axis=self.max_threshold_levels,
                    proxy_impl_id=proxy.name,
                    family_size=len(proxies),
                    include_pure_oracle=False,
                    pricing=LinearPricing(own_cost, escalation),
                    layer_candidate=proxy.layer,
                )
            plan.menus.append(pareto_filter(points) if proxies else points)

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def _solve(self, plan: _Plan, precision: float, recall: float) -> _Solved | None:
        """The cheapest plan of a block and of the unions it reads, for a target on its result.

        The block's result is as accurate as its own operators times the unions it reads, so
        the budget is split between the two. Costs add up and do not depend on the split's
        other side, because an operator's share of rows kept does not depend on its point.
        """
        key = (id(plan), round(precision, 12), round(recall, 12))
        if key not in self._solved:
            self._solved[key] = self._solve_split(plan, precision, recall)
        return self._solved[key]

    def _solve_split(self, plan: _Plan, precision: float, recall: float) -> _Solved | None:
        if not plan.children:
            return self._solve_ops(plan, precision, recall)
        splits: tuple[float, ...] = _SPLITS
        if plan.exact_unions is not None:
            splits = (0.0,)
        elif not plan.candidates:
            splits = (1.0,)
        best: _Solved | None = None
        for share in splits:
            own = self._solve_ops(plan, precision ** (1.0 - share), recall ** (1.0 - share))
            each = share / len(plan.children)
            unions = {table: self._solve_union(plan, table, precision**each, recall**each) for table in plan.children}
            if own is None or any(branches is None for branches in unions.values()):
                continue
            cost = own.cost + sum(branch.cost for branches in unions.values() for branch in branches or [])
            if best is None or cost < best.cost:
                best = replace(own, cost=cost, unions={table: branches or [] for table, branches in unions.items()})
        return best

    def _solve_union(self, plan: _Plan, table: int, precision: float, recall: float) -> list[_Solved] | None:
        """Plans for a union's branches that make the union meet a target."""
        branches = plan.children[table]
        if not plan.block.tables[table].chain.drop_duplicates:
            # Keeping duplicates, the union is as accurate as its weakest branch.
            plain = [self._solve(branch, precision, recall) for branch in branches]
            return None if any(one is None for one in plain) else [one for one in plain if one is not None]

        # Removing them, the error odds 1 / bound - 1 of the branches add up to the union's.
        def split(first: int, share: float) -> list[_Solved] | None:
            if first == len(branches) - 1:
                last = self._solve(branches[first], _within(precision, share), _within(recall, share))
                return None if last is None else [last]
            best: list[_Solved] | None = None
            for part in _SPLITS:
                given = share * part
                head = self._solve(branches[first], _within(precision, given), _within(recall, given))
                rest = split(first + 1, share - given)
                if head is None or rest is None:
                    continue
                if best is None or head.cost + sum(one.cost for one in rest) < sum(one.cost for one in best):
                    best = [head] + rest
            return best

        return split(0, 1.0)

    def _solve_ops(self, plan: _Plan, precision: float, recall: float) -> _Solved | None:
        """The cheapest order and points of a block's own operators."""
        ops = plan.block.ops
        if not ops:
            return _Solved(0.0, [], [])
        if len(plan.block.tables) > 1 or any(stage.kind == Kind.EXPAND for stage in ops):
            for reorder in (True, False) if self.reorder else (False,):
                found = solve_groups(
                    plan.groups(reorder),
                    plan.menus,
                    plan.side_cost,
                    (precision, recall),
                    self.budget_buckets,
                    self.max_states,
                )
                if found is not None:
                    return _Solved(found[0], found[1], found[2], "group_dp")
            return None
        problem = DiscreteProblem(
            dict(enumerate(plan.menus)),
            dependencies(ops, self.reorder),
            keys=tuple(range(len(ops))),
            selectable=tuple(plan.candidates),
        )
        target = (precision, recall, 1.0 - self.failure_probability)
        allocation = solve(problem, target, self._solve_config(len(ops)))
        if allocation is None:
            return None
        order = [int(key) for key in allocation.order]  # type: ignore[call-overload]
        points = [allocation.plan[position] for position in range(len(ops))]
        return _Solved(allocation.cost * plan.block.tables[0].size, order, points, allocation.solver)

    def _solve_config(self, num_stages: int) -> SolveConfig:
        # The joint order-and-budget search has 2^stages * (buckets + 1)^2 states. A long pipeline
        # gets a coarser budget instead of no search at all.
        buckets = self.budget_buckets
        while buckets > _MIN_BUCKETS and (1 << num_stages) * (buckets + 1) ** 2 > self.max_states:
            buckets //= 2
        return SolveConfig(k_buckets=buckets, max_theoretical_states=self.max_states)

    def _written_cost(self, plan: _Plan) -> float:
        """Cost of a block's operators in the order written, each as written on the oracle."""
        points = [self._as_written(result) for result in plan.block.results]
        return plan.groups().cost(range(len(points)), points, plan.side_cost)

    # ------------------------------------------------------------------
    # The chosen plan
    # ------------------------------------------------------------------

    def _derive_type(self, plan: _Plan, solved: _Solved) -> accuracy.AccuracyType:
        """The type of the finished plan under the composition rules, independent of the search."""
        block = plan.block
        types: dict[int, accuracy.AccuracyType] = {}
        for table, rows in enumerate(block.tables):
            types[table] = accuracy.EXACT
            if rows.branches:
                branches = [self._derive_type(*pair) for pair in zip(plan.children[table], solved.unions[table])]
                types[table] = accuracy.union(branches, rows.chain.drop_duplicates)
        group = list(range(len(block.tables)))
        for position in solved.order:
            stage, point = block.ops[position], solved.points[position]
            if stage.kind == Kind.JOIN:
                into, merged = group[min(stage.left_tables)], group[min(stage.right_tables)]
                both = accuracy.product(types[into], types.pop(merged))
                types[into] = accuracy.select(both, (point.pi, point.rho))
                group = [into if g == merged else g for g in group]
                continue
            where = group[min(stage.tables)]
            if stage.kind == Kind.FILTER:
                types[where] = accuracy.select(types[where], (point.pi, point.rho))
            elif self._needs_exact_input(stage):
                types[where] = accuracy.exact_inputs_only([types[where]])
            elif stage.kind == Kind.EXPAND:
                types[where] = accuracy.sim_join(types[where], accuracy.EXACT)
            else:
                types[where] = accuracy.select(types[where])
        result = types[group[0]]
        if self._tail_needs_exact_input(block.tail) is not None:
            result = accuracy.exact_inputs_only([result])
        return result

    def _nodes(self, plan: _Plan, solved: _Solved, failure_probability: float) -> list[BaseNode]:
        """The nodes of the chosen plan.

        Every table starts a LazyFrame. An operator is appended to the one holding the tables it
        reads; a join appends itself to its left input's and takes its right input's as its
        right LazyFrame.
        """
        from ...lazyframe import LazyFrame

        block = plan.block
        frames: dict[int, list[BaseNode]] = {}
        for table, rows in enumerate(block.tables):
            branches = None
            if rows.branches:
                pairs = zip(plan.children[table], solved.unions[table])
                branches = [LazyFrame(_nodes=self._nodes(child, part, failure_probability)) for child, part in pairs]
            frames[table] = [rows.chain.start(branches)]
        group = list(range(len(block.tables)))
        for position in solved.order:
            stage, point = block.ops[position], solved.points[position]
            node = self._configured(stage, point, failure_probability, block.results[position].proxies)
            if stage.kind == Kind.JOIN:
                into, merged = group[min(stage.left_tables)], group[min(stage.right_tables)]
                frames[into].append(_with_right(node, frames.pop(merged)))
                group = [into if g == merged else g for g in group]
            else:
                frames[group[min(stage.tables)]].append(node)
        if list(frames) != [0]:
            raise RuntimeError("the plan does not end in one table")
        nodes = frames[0]
        # The columns come out in another order when the operators that add or remove columns,
        # joins among them, run in another order.
        shapes = {
            position
            for position, stage in enumerate(block.ops)
            if stage.kind in (Kind.JOIN, Kind.EXPAND) or stage.writes or stage.removes
        }
        if block.columns and [p for p in solved.order if p in shapes] != sorted(shapes):
            nodes.append(ColumnOrderNode(columns=block.columns))
        return nodes + [stage.node for stage in block.tail]

    def _configured(
        self, stage: Stage, point: OperatingPoint, failure_probability: float, proxies: list[ProxyProfile]
    ) -> BaseNode:
        """An operator's node set to run at ``point``."""
        node = stage.node
        if isinstance(node, SemFilterNode) and stage.kind == Kind.FILTER:
            args = self._cascade_args(node, point, failure_probability, proxies)
            return node.model_copy(update={"cascade_args": args})
        if isinstance(node, SemJoinNode):
            if point.proxy_impl_id != EMBEDDING or point.pure_oracle:
                # On an early-exit model every pair is decided by its exit head or its last layer.
                return node.model_copy(
                    update={"cascade_args": self._early_exit_args(point, failure_probability, proxies)}
                )
            # The pairs the embeddings leave open go to the oracle: on an early-exit model, its last layer.
            full_model = self._early_exit_args(fixed_stage_operating_point(0.0, None), failure_probability, proxies)
            args = (full_model or CascadeArgs()).model_copy(
                update=dict(
                    recall_target=point.rho,
                    precision_target=point.pi,
                    failure_probability=failure_probability,
                    min_join_cascade_size=0,
                    join_cascade_strategy="search_filter",
                    join_cascade_pos_threshold=point.pos_threshold,
                    join_cascade_neg_threshold=point.neg_threshold,
                )
            )
            return node.model_copy(update={"cascade_args": args})
        return node

    @staticmethod
    def _early_exit_args(
        point: OperatingPoint, failure_probability: float, proxies: list[ProxyProfile]
    ) -> CascadeArgs | None:
        """Cascade args for an operator profiled on an early-exit model, ``None`` for any other.

        The labels came from the model's choice between the answer tokens, so every row is
        decided that way: one that exits by the head, any other by the full model.
        """
        exits = {proxy.layer: proxy.head_path for proxy in proxies if proxy.name == EARLY_EXIT}
        if not exits:
            return None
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

    def _cascade_args(
        self, node: SemFilterNode, point: OperatingPoint, failure_probability: float, proxies: list[ProxyProfile]
    ) -> CascadeArgs | None:
        early_exit = self._early_exit_args(point, failure_probability, proxies)
        if early_exit is not None or point.pure_oracle:
            return early_exit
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

    def _operator_reports(self, plan: _Plan, solved: _Solved, prefix: str = "") -> list[OperatorReport]:
        """A report per operator in execution order, a union's branches before what reads them."""
        reports: list[OperatorReport] = []
        for table in sorted(plan.children):
            for number, pair in enumerate(zip(plan.children[table], solved.unions[table]), 1):
                reports += self._operator_reports(*pair, prefix=f"{prefix}union branch {number}: ")
        for position in solved.order:
            stage, point = plan.block.ops[position], solved.points[position]
            name = stage.node.signature()
            name = name if len(name) <= 120 else name[:117] + "..."
            report = OperatorReport(prefix + name, cost=point.r, keep=point.s, note=plan.notes.get(position, ""))
            if stage.kind == Kind.JOIN:
                report.keep = plan.block.results[position].keep
            if position in plan.candidates and not point.pure_oracle:
                report.proxy, report.layer = point.proxy_impl_id, point.layer_candidate
                report.neg_threshold, report.pos_threshold = point.neg_threshold, point.pos_threshold
                report.precision, report.recall = point.pi, point.rho
            reports.append(report)
        return reports
