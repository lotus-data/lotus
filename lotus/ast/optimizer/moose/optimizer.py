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
from .calibration import (
    EARLY_EXIT,
    EMBEDDING,
    HELPER_LM,
    Calibration,
    OperatorCalibration,
    ProxyCalibration,
    Sampling,
    calibrate_pipeline,
)
from .partial_plans import OperatorSpec, PartialPlans, solve_partial_plans
from .plan import (
    ColumnOrderNode,
    FrameNode,
    Kind,
    LogicalPlan,
    Operator,
    QueryBlock,
    build_query_block,
    dependencies,
    logical_plan_of,
)
from .solver import (
    CascadeCost,
    OptimizationProblem,
    SolveConfig,
    build_threshold_sweeps,
    candidate_implementations,
    oracle_implementation,
    pareto_filter,
)
from .solver import solve as solve_problem
from .types import Implementation

if TYPE_CHECKING:
    from ...lazyframe import LazyFrame

PROXIES = (HELPER_LM, EARLY_EXIT, EMBEDDING)
_MIN_BUCKETS = 8
#: Shares of an accuracy budget tried when it is split between a union and the operators after
#: it, or between the branches of a union.
_SPLITS = (0.0, 0.25, 0.5, 0.75, 1.0)


@dataclass
class _Search:
    """A block with what the optimizer may choose in it, and the same for its unions' branches."""

    block: QueryBlock
    #: The proxies of each operator that gets a cascade, by its position in the block.
    proxies: dict[int, list[ProxyCalibration]] = field(default_factory=dict)
    notes: dict[int, str] = field(default_factory=dict)
    #: Why the unions the block reads must be exact, if they must.
    exact_unions: str | None = None
    #: The searches of each union's branches, by the position of its table.
    children: dict[int, list["_Search"]] = field(default_factory=dict)
    #: The candidate implementations of each operator.
    implementations: list[list[Implementation]] = field(default_factory=list)
    #: For a join, the cost per row of either input of comparing embeddings.
    embedding_costs: list[float] = field(default_factory=list)

    def side_cost(self, position: int, implementation: Implementation) -> float:
        return self.embedding_costs[position] if implementation.proxy == EMBEDDING else 0.0

    def specs(self, after: list[set[int]]) -> list[OperatorSpec]:
        ops, calibrations = self.block.ops, self.block.calibrations
        return [
            OperatorSpec(op.tables, calibrations[i].selectivity, frozenset(after[i]), op.left_tables, op.right_tables)
            for i, op in enumerate(ops)
        ]

    def partial_plans(self, reorder: bool = True) -> PartialPlans:
        cardinalities = [table.cardinality for table in self.block.tables]
        return PartialPlans(cardinalities, self.specs(dependencies(self.block.ops, reorder)))


@dataclass
class _Solved:
    """The plan chosen for a block: the order and implementation of its operators, and its unions' plans."""

    cost: float
    order: list[int]
    implementations: list[Implementation]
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
    #: Cost per input row and share of input rows kept. For a join, both are per pair of rows.
    cost: float
    selectivity: float
    #: ``None`` when the oracle answers every row.
    proxy: str | None = None
    exit_layer: int | None = None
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
    #: Execution cost of the chosen plan and of the oracle plan (the pipeline as written, every
    #: operator on the oracle), both per row of the table the pipeline starts from.
    execution_cost: float = 0.0
    oracle_plan_cost: float = 0.0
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
            f"execution cost per row {self.execution_cost:.4g} (oracle plan: {self.oracle_plan_cost:.4g})",
        ]
        for number, op in enumerate(self.operators, 1):
            line = f"{number}. {op.operator}  cost={op.cost:.4g} selectivity={op.selectivity:.3f}"
            if op.proxy is not None:
                layer = f"@{op.exit_layer}" if op.exit_layer is not None else ""
                line += (
                    f"  proxy={op.proxy}{layer} reject<={op.neg_threshold:.4g} accept>={op.pos_threshold:.4g}"
                    f" precision>={op.precision:.3f} recall>={op.recall:.3f}"
                )
            lines.append(line + (f"  [{op.note}]" if op.note else ""))
        lines += [f"-  {name}  [left as written]" for name in self.unchanged]
        return "\n".join(lines + ([self.note] if self.note else []))


class MooseOptimizer(BaseOptimizer):
    """Minimises the cost of a pipeline subject to precision and recall targets on its result.

    The targets are relative to the oracle plan: every operator run with ``lotus.settings.lm``.
    The optimizer calibrates each operator on ``train_data``, then jointly picks the operator
    order and a cascade for each ``sem_filter`` and ``sem_join``, with thresholds certified on
    that calibration sample. Operators
    move across joins: a filter on one table may run before the join, in the join's right input,
    or after it. The guarantee holds if ``train_data`` is a uniform sample of the data later
    executed.

    Args:
        precision_target: Lower bound on the precision of the pipeline's result.
        recall_target: Lower bound on its recall.
        failure_probability: Probability, per target, that the bound does not hold. It is split
            evenly over the operators that get a cascade.
        cost_metric: ``"seconds"`` or ``"dollars"`` measured during calibration, a mapping with the
            cost of one call to ``"lm"``, ``"helper_lm"`` and ``"rm"``, or a function
            ``fn(node, model) -> float`` giving it per operator.
        reorder: If False, operators keep their order and only cascades are chosen.
        proxies: Proxy kinds to consider. Defaults to every kind the settings provide.
        sample_ratio: Calibrate on a uniform subsample of ``train_data`` of this share.
        sample_seed: Seed of that subsample.
        table_cardinalities: Rows of the table at execution, or of each table, keyed like
            ``train_data``. Defaults to the rows of ``train_data``.
        join_sample_ratio: Share of the pairs of a join's two samples that the oracle labels.
        assume_whole_table_preserves_accuracy: Choose cascades for filters that run before a top-K, ``head`` or
            dedup. By default they stay on the oracle, because such an operator can amplify the
            errors of its input.
        calibration_path: Save the calibration here, or reuse the one saved here.
        max_threshold_levels: Thresholds kept per operator and axis.
        budget_buckets: Resolution of the accuracy budget in the dynamic program.
        max_states: Largest dynamic program to run; beyond it the resolution is lowered.

    Example::

        optimizer = MooseOptimizer(precision_target=0.9, recall_target=0.9)
        optimized = lf.optimize([optimizer], train_data=sample_df)
        print(optimizer.report)
        result = optimized.execute(df)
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
        table_cardinalities: int | dict["LazyFrame", int] | None = None,
        join_sample_ratio: float = 0.05,
        assume_whole_table_preserves_accuracy: bool = False,
        calibration_path: str | Path | None = None,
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
        self.table_cardinalities = table_cardinalities
        self.join_sample_ratio = join_sample_ratio
        self.assume_whole_table_preserves_accuracy = assume_whole_table_preserves_accuracy
        self.calibration_path = Path(calibration_path) if calibration_path is not None else None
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
        """Calibrate the pipeline on ``train_data`` (or reuse a saved calibration) and solve for a plan."""
        if self.calibration_path is not None and self.calibration_path.exists():
            calibration = Calibration.load(self.calibration_path)
        elif train_data is None:
            raise ValueError(
                "MooseOptimizer requires train_data. Pass it via lf.optimize([optimizer], train_data=...)."
            )
        else:
            calibration = self.calibrate(nodes, train_data)
            if self.calibration_path is not None:
                calibration.save(self.calibration_path)
        return self.solve(nodes, calibration)

    def calibrate(
        self, nodes: list[BaseNode], train_data: dict["LazyFrame", pd.DataFrame] | pd.DataFrame
    ) -> Calibration:
        """Run every operator on the calibration sample. The result can be solved for several targets."""
        from ...lazyframe import LazyFrame
        from ...run import LazyFrameRun

        sampling = Sampling(
            table=lambda plan: self._table(plan, train_data),
            resolve=LazyFrameRun(LazyFrame(), train_data)._resolve_ref,
            cost_metric=self.cost_metric,
            join_sample_ratio=self.join_sample_ratio,
            seed=self.sample_seed,
        )
        return calibrate_pipeline(self._logical_plan(nodes), sampling)

    def solve(self, nodes: list[BaseNode], calibration: Calibration) -> list[BaseNode]:
        """Pick the order and the cascades from a calibration, without calling a model."""
        plan = self._logical_plan(nodes)
        if not calibration.matches(plan):
            raise ValueError("The calibration was made for a different pipeline.")
        search = self._search(build_query_block(plan, calibration))
        searches = self._all(search)
        self.report = MooseReport(
            unchanged=[op.node.signature() for each in searches for op in each.block.tail],
            failure_probability=self.failure_probability,
        )
        if not any(each.block.ops for each in searches):
            self.report.note = "Nothing to optimize."
            return nodes

        # The union bound over the operators that get a cascade, on each of the two axes.
        share = self.failure_probability / max(sum(len(each.proxies) for each in searches), 1)
        for each in searches:
            self._set_implementations(each, 1.0 - share)
        self._solved = {}
        solved = self._solve(search, self.precision_target, self.recall_target)
        if solved is None:
            return self._unchanged(nodes, "No plan was found; the pipeline is unchanged.")
        certified = self._derive_type(search, solved)
        if not accuracy.meets(certified, self.precision_target, self.recall_target):
            return self._unchanged(
                nodes, "The plan found does not meet the target under the composition rules; unchanged."
            )
        assert certified is not None

        self.report.operators = self._operator_reports(search, solved)
        self.report.precision, self.report.recall = certified
        rows = max(search.block.tables[0].cardinality, 1.0)
        self.report.execution_cost = solved.cost / rows
        self.report.oracle_plan_cost = sum(self._written_cost(each) for each in searches) / rows
        self.report.solver = ", ".join(sorted(self._solvers(solved)))
        return self._nodes(search, solved, share)

    # ------------------------------------------------------------------
    # Candidate implementations
    # ------------------------------------------------------------------

    @staticmethod
    def _logical_plan(nodes: list[BaseNode]) -> LogicalPlan:
        plan = logical_plan_of(nodes)
        if plan is None:
            raise ValueError("MooseOptimizer needs a pipeline that starts from a source table or a concat.")
        return plan

    def _solvers(self, solved: _Solved) -> set[str]:
        below = [self._solvers(branch) for branches in solved.unions.values() for branch in branches]
        return {solved.solver}.union(*below) - {""}

    def _tail_needs_exact_input(self, tail: list[Operator]) -> Operator | None:
        """The first operator left as written that needs exact input, if one comes before a
        terminal operator. The others run on the oracle and keep the bounds of their input."""
        for op in tail:
            if op.kind == Kind.TERMINAL:
                return None
            if self._needs_exact_input(op):
                return op
        return None

    def _unchanged(self, nodes: list[BaseNode], note: str) -> list[BaseNode]:
        self.report.note = note
        lotus.logger.warning(f"MooseOptimizer: {note}")
        return nodes

    def _table(
        self, plan: LogicalPlan, train_data: dict["LazyFrame", pd.DataFrame] | pd.DataFrame
    ) -> tuple[pd.DataFrame, float]:
        """The calibration sample of a plan's table and its cardinality at execution.

        Sources are matched to ``train_data`` as execution matches them to its inputs.
        """
        if plan.frame is not None:
            return plan.frame, float(len(plan.frame))
        assert plan.source is not None
        ref = plan.source.lazyframe_ref
        table = train_data.get(ref) if isinstance(train_data, dict) and ref is not None else None
        if table is None and isinstance(train_data, pd.DataFrame):
            table = train_data
        elif table is None and len(train_data) == 1:
            table = next(iter(train_data.values()))
        if table is None:
            table = plan.source.df
        if table is None:
            raise ValueError("train_data has no DataFrame for one of the pipeline's sources")
        cardinality = self.table_cardinalities
        if isinstance(cardinality, dict):
            cardinality = cardinality.get(ref)
        sample = table
        if self.sample_ratio is not None:
            sample = table.sample(frac=self.sample_ratio, random_state=self.sample_seed)
        return sample, float(cardinality) if cardinality is not None else float(len(table))

    def _needs_exact_input(self, op: Operator) -> bool:
        if op.kind == Kind.WHOLE_TABLE:
            return not self.assume_whole_table_preserves_accuracy
        return op.kind == Kind.OPAQUE

    def _search(self, block: QueryBlock, exact: str | None = None) -> _Search:
        """Decide which operators of a block get a cascade. ``exact`` says why none may."""
        search = _Search(block)
        ops = block.ops
        # An operator that may amplify errors in its input needs that input to be exact: every
        # operator written before it stays on the oracle.
        reasons: dict[int, str] = {}
        for position, op in enumerate(ops):
            before = range(op.scope, position)
            if op.takes_rows_by_position:
                reason = f"{op.node.signature()} takes rows by position, and a join cascade reorders them"
                reasons.update({i: reason for i in before if ops[i].kind == Kind.JOIN})
            if self._needs_exact_input(op):
                reason = f"{op.node.signature()} needs exact input"
                reasons.update({i: reason for i in before})
                search.exact_unions = reason
        barrier = self._tail_needs_exact_input(block.tail)
        if barrier is not None:
            exact = f"{barrier.node.signature()} needs exact input"
        if exact is not None:
            reasons = {position: exact for position in range(len(ops))}
            search.exact_unions = exact

        for position, op in enumerate(ops):
            if op.kind != Kind.FILTER and not isinstance(op.node, SemJoinNode):
                continue
            calibration = block.calibrations[position]
            proxies = [proxy for proxy in calibration.proxies if proxy.name in self.proxies]
            if position in reasons:
                search.notes[position] = f"kept on the oracle: {reasons[position]}"
            elif not proxies:
                search.notes[position] = f"kept on the oracle: {calibration.note or 'no proxy was requested'}"
            else:
                search.proxies[position] = proxies
        for position, table in enumerate(block.tables):
            if table.branches:
                search.children[position] = [self._search(branch, search.exact_unions) for branch in table.branches]
        return search

    def _all(self, search: _Search) -> list[_Search]:
        """A search and the searches of every union below it."""
        return [search] + [
            each for branches in search.children.values() for child in branches for each in self._all(child)
        ]

    @staticmethod
    def _as_written(calibration: OperatorCalibration) -> Implementation:
        """The implementation of an operator run as written, a filter or join on the oracle."""
        return replace(oracle_implementation(calibration.cost, None), selectivity=calibration.selectivity)

    def _set_implementations(self, search: _Search, confidence: float) -> None:
        """Each operator's candidate implementations: as written on the oracle, or a certified cascade."""
        block = search.block
        search.implementations, search.embedding_costs = [], [0.0] * len(block.ops)
        for position, op in enumerate(block.ops):
            calibration = block.calibrations[position]
            candidates = [self._as_written(calibration)]
            proxies = search.proxies.get(position, [])
            labels = np.asarray(calibration.labels, dtype=bool)
            for proxy in proxies:
                # Embeddings are paid per row of a join's inputs, which the search adds itself.
                own_cost = 0.0 if proxy.name == EMBEDDING else proxy.cost
                if proxy.name == EMBEDDING:
                    search.embedding_costs[position] = proxy.cost
                escalation = calibration.cost if proxy.escalation_cost is None else proxy.escalation_cost
                certify_on = slice(None) if proxy.rows is None else proxy.rows
                scores = np.asarray(proxy.scores, dtype=float)[certify_on]
                candidates += candidate_implementations(
                    build_threshold_sweeps(scores, labels[certify_on]),
                    own_cost,
                    calibration.cost,
                    precision_confidence=confidence,
                    recall_confidence=confidence,
                    max_axis=self.max_threshold_levels,
                    proxy=proxy.name,
                    family_size=len(proxies),
                    include_pure_oracle=False,
                    cost_function=CascadeCost(own_cost, escalation),
                    exit_layer=proxy.exit_layer,
                )
            search.implementations.append(pareto_filter(candidates) if proxies else candidates)

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def _solve(self, search: _Search, precision: float, recall: float) -> _Solved | None:
        """The cheapest plan of a block and of the unions it reads, for a target on its result.

        The block's result is as accurate as its own operators times the unions it reads, so
        the budget is split between the two. Costs add up and do not depend on the split's
        other side, because an operator's selectivity does not depend on its implementation.
        """
        key = (id(search), round(precision, 12), round(recall, 12))
        if key not in self._solved:
            self._solved[key] = self._solve_split(search, precision, recall)
        return self._solved[key]

    def _solve_split(self, search: _Search, precision: float, recall: float) -> _Solved | None:
        if not search.children:
            return self._solve_ops(search, precision, recall)
        splits: tuple[float, ...] = _SPLITS
        if search.exact_unions is not None:
            splits = (0.0,)
        elif not search.proxies:
            splits = (1.0,)
        best: _Solved | None = None
        for share in splits:
            own = self._solve_ops(search, precision ** (1.0 - share), recall ** (1.0 - share))
            each = share / len(search.children)
            unions = {
                table: self._solve_union(search, table, precision**each, recall**each) for table in search.children
            }
            if own is None or any(branches is None for branches in unions.values()):
                continue
            cost = own.cost + sum(branch.cost for branches in unions.values() for branch in branches or [])
            if best is None or cost < best.cost:
                best = replace(own, cost=cost, unions={table: branches or [] for table, branches in unions.items()})
        return best

    def _solve_union(self, search: _Search, table: int, precision: float, recall: float) -> list[_Solved] | None:
        """Plans for a union's branches that make the union meet a target."""
        branches = search.children[table]
        if not search.block.tables[table].plan.drop_duplicates:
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

    def _solve_ops(self, search: _Search, precision: float, recall: float) -> _Solved | None:
        """The cheapest order and implementations of a block's own operators."""
        ops = search.block.ops
        if not ops:
            return _Solved(0.0, [], [])
        if len(search.block.tables) > 1 or any(op.kind == Kind.EXPAND for op in ops):
            for reorder in (True, False) if self.reorder else (False,):
                found = solve_partial_plans(
                    search.partial_plans(reorder),
                    search.implementations,
                    search.side_cost,
                    (precision, recall),
                    self.budget_buckets,
                    self.max_states,
                )
                if found is not None:
                    return _Solved(found[0], found[1], found[2], "dp")
            return None
        problem = OptimizationProblem(
            dict(enumerate(search.implementations)),
            dependencies(ops, self.reorder),
            keys=tuple(range(len(ops))),
            selectable=tuple(search.proxies),
        )
        target = (precision, recall, 1.0 - self.failure_probability)
        solution = solve_problem(problem, target, self._solve_config(len(ops)))
        if solution is None:
            return None
        order = [int(key) for key in solution.order]  # type: ignore[call-overload]
        implementations = [solution.implementations[position] for position in range(len(ops))]
        cardinality = search.block.tables[0].cardinality
        return _Solved(solution.cost * cardinality, order, implementations, solution.solver)

    def _solve_config(self, num_operators: int) -> SolveConfig:
        # The joint order-and-budget search has 2^operators * (buckets + 1)^2 states. A long pipeline
        # gets a coarser budget instead of no search at all.
        buckets = self.budget_buckets
        while buckets > _MIN_BUCKETS and (1 << num_operators) * (buckets + 1) ** 2 > self.max_states:
            buckets //= 2
        return SolveConfig(k_buckets=buckets, max_theoretical_states=self.max_states)

    def _written_cost(self, search: _Search) -> float:
        """Cost of a block's operators in the order written, each as written on the oracle."""
        implementations = [self._as_written(calibration) for calibration in search.block.calibrations]
        return search.partial_plans().cost(range(len(implementations)), implementations, search.side_cost)

    # ------------------------------------------------------------------
    # The chosen plan
    # ------------------------------------------------------------------

    def _derive_type(self, search: _Search, solved: _Solved) -> accuracy.AccuracyType:
        """The type of the finished plan under the composition rules, independent of the search."""
        block = search.block
        types: dict[int, accuracy.AccuracyType] = {}
        for table, rows in enumerate(block.tables):
            types[table] = accuracy.EXACT
            if rows.branches:
                branches = [self._derive_type(*pair) for pair in zip(search.children[table], solved.unions[table])]
                types[table] = accuracy.union(branches, rows.plan.drop_duplicates)
        tree = list(range(len(block.tables)))
        for position in solved.order:
            op, implementation = block.ops[position], solved.implementations[position]
            if op.kind == Kind.JOIN:
                into, merged = tree[min(op.left_tables)], tree[min(op.right_tables)]
                both = accuracy.product(types[into], types.pop(merged))
                types[into] = accuracy.select(both, (implementation.pi, implementation.rho))
                tree = [into if t == merged else t for t in tree]
                continue
            where = tree[min(op.tables)]
            if op.kind == Kind.FILTER:
                types[where] = accuracy.select(types[where], (implementation.pi, implementation.rho))
            elif self._needs_exact_input(op):
                types[where] = accuracy.exact_inputs_only([types[where]])
            elif op.kind == Kind.EXPAND:
                types[where] = accuracy.sim_join(types[where], accuracy.EXACT)
            else:
                types[where] = accuracy.select(types[where])
        result = types[tree[0]]
        if self._tail_needs_exact_input(block.tail) is not None:
            result = accuracy.exact_inputs_only([result])
        return result

    def _nodes(self, search: _Search, solved: _Solved, failure_probability: float) -> list[BaseNode]:
        """The nodes of the chosen plan.

        Every table starts a LazyFrame. An operator is appended to the one holding the tables it
        reads; a join appends itself to its left input's and takes its right input's as its
        right LazyFrame.
        """
        from ...lazyframe import LazyFrame

        block = search.block
        frames: dict[int, list[BaseNode]] = {}
        for table, rows in enumerate(block.tables):
            branches = None
            if rows.branches:
                pairs = zip(search.children[table], solved.unions[table])
                branches = [LazyFrame(_nodes=self._nodes(child, part, failure_probability)) for child, part in pairs]
            frames[table] = [rows.plan.start(branches)]
        tree = list(range(len(block.tables)))
        for position in solved.order:
            op, implementation = block.ops[position], solved.implementations[position]
            node = self._configured(op, implementation, failure_probability, block.calibrations[position].proxies)
            if op.kind == Kind.JOIN:
                into, merged = tree[min(op.left_tables)], tree[min(op.right_tables)]
                frames[into].append(_with_right(node, frames.pop(merged)))
                tree = [into if t == merged else t for t in tree]
            else:
                frames[tree[min(op.tables)]].append(node)
        if list(frames) != [0]:
            raise RuntimeError("the plan does not end in one table")
        nodes = frames[0]
        # The columns come out in another order when the operators that add or remove columns,
        # joins among them, run in another order.
        shapes = {
            position
            for position, op in enumerate(block.ops)
            if op.kind in (Kind.JOIN, Kind.EXPAND) or op.writes or op.removes
        }
        if block.columns and [p for p in solved.order if p in shapes] != sorted(shapes):
            nodes.append(ColumnOrderNode(columns=block.columns))
        return nodes + [op.node for op in block.tail]

    def _configured(
        self, op: Operator, implementation: Implementation, failure_probability: float, proxies: list[ProxyCalibration]
    ) -> BaseNode:
        """An operator's node configured to run as ``implementation``."""
        node = op.node
        if isinstance(node, SemFilterNode) and op.kind == Kind.FILTER:
            args = self._cascade_args(node, implementation, failure_probability, proxies)
            return node.model_copy(update={"cascade_args": args})
        if isinstance(node, SemJoinNode):
            if implementation.proxy != EMBEDDING or implementation.pure_oracle:
                # On an early-exit model every pair is decided by its exit head or its last layer.
                return node.model_copy(
                    update={"cascade_args": self._early_exit_args(implementation, failure_probability, proxies)}
                )
            # The pairs the embeddings leave open go to the oracle: on an early-exit model, its last layer.
            full_model = self._early_exit_args(oracle_implementation(0.0, None), failure_probability, proxies)
            args = (full_model or CascadeArgs()).model_copy(
                update=dict(
                    recall_target=implementation.rho,
                    precision_target=implementation.pi,
                    failure_probability=failure_probability,
                    min_join_cascade_size=0,
                    join_cascade_strategy="search_filter",
                    join_cascade_pos_threshold=implementation.pos_threshold,
                    join_cascade_neg_threshold=implementation.neg_threshold,
                )
            )
            return node.model_copy(update={"cascade_args": args})
        return node

    @staticmethod
    def _early_exit_args(
        implementation: Implementation, failure_probability: float, proxies: list[ProxyCalibration]
    ) -> CascadeArgs | None:
        """Cascade args for an operator calibrated on an early-exit model, ``None`` for any other.

        The labels came from the model's choice between the answer tokens, so every row is
        decided that way: one that exits by the head, any other by the full model.
        """
        exits = {proxy.exit_layer: proxy.head_path for proxy in proxies if proxy.name == EARLY_EXIT}
        if not exits:
            return None
        layer = None if implementation.pure_oracle else implementation.exit_layer
        return CascadeArgs(
            recall_target=implementation.rho,
            precision_target=implementation.pi,
            failure_probability=failure_probability,
            proxy_model=ProxyModel.EARLY_EXIT,
            early_exit_layer=layer,
            early_exit_head=exits.get(layer),
            filter_pos_cascade_threshold=implementation.pos_threshold,
            filter_neg_cascade_threshold=implementation.neg_threshold,
        )

    def _cascade_args(
        self,
        node: SemFilterNode,
        implementation: Implementation,
        failure_probability: float,
        proxies: list[ProxyCalibration],
    ) -> CascadeArgs | None:
        early_exit = self._early_exit_args(implementation, failure_probability, proxies)
        if early_exit is not None or implementation.pure_oracle:
            return early_exit
        helper_instruction = node.cascade_args.helper_filter_instruction if node.cascade_args is not None else None
        return CascadeArgs(
            recall_target=implementation.rho,
            precision_target=implementation.pi,
            failure_probability=failure_probability,
            proxy_model=ProxyModel.HELPER_LM,
            helper_filter_instruction=helper_instruction,
            calibrate_proxy_scores=False,
            filter_pos_cascade_threshold=implementation.pos_threshold,
            filter_neg_cascade_threshold=implementation.neg_threshold,
        )

    def _operator_reports(self, search: _Search, solved: _Solved, prefix: str = "") -> list[OperatorReport]:
        """A report per operator in execution order, a union's branches before what reads them."""
        reports: list[OperatorReport] = []
        for table in sorted(search.children):
            for number, pair in enumerate(zip(search.children[table], solved.unions[table]), 1):
                reports += self._operator_reports(*pair, prefix=f"{prefix}union branch {number}: ")
        for position in solved.order:
            op, implementation = search.block.ops[position], solved.implementations[position]
            name = op.node.signature()
            name = name if len(name) <= 120 else name[:117] + "..."
            report = OperatorReport(
                prefix + name,
                cost=implementation.cost,
                selectivity=implementation.selectivity,
                note=search.notes.get(position, ""),
            )
            if op.kind == Kind.JOIN:
                report.selectivity = search.block.calibrations[position].selectivity
            if position in search.proxies and not implementation.pure_oracle:
                report.proxy, report.exit_layer = implementation.proxy, implementation.exit_layer
                report.neg_threshold, report.pos_threshold = implementation.neg_threshold, implementation.pos_threshold
                report.precision, report.recall = implementation.pi, implementation.rho
            reports.append(report)
        return reports
