"""Turns a LazyFrame's nodes into operators the solver can order, and says which orders are legal.

Two operators may swap unless one reads a column the other writes or removes, or one is a
whole-table operator (its result depends on which rows are present) and the other changes the
row set.

A pipeline with joins is a tree of logical plans: the main LazyFrame and the right input of each join.
The operators of all of them are ordered together. An operator may run on either side of a join
as long as the tables whose columns it reads are joined by then.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable

import pandas as pd

import lotus.nl_expression
from lotus.ast.nodes import (
    ApplyFnNode,
    BaseNode,
    LLMAsJudgeNode,
    LoadSemIndexNode,
    PairwiseJudgeNode,
    PandasFilterNode,
    PandasOpNode,
    SemAggNode,
    SemDedupNode,
    SemExtractNode,
    SemFilterNode,
    SemIndexNode,
    SemJoinNode,
    SemMapNode,
    SemSearchNode,
    SemSimJoinNode,
    SemTopKNode,
    SourceNode,
    concat_unique,
)


class Kind(Enum):
    FILTER = "filter"  # sem_filter: the only operator with thresholds to choose
    ROW_LOCAL = "row_local"  # treats each row on its own and keeps every row
    PANDAS_FILTER = "pandas_filter"  # exact, free selection whose function is not inspected
    SORT = "sort"  # changes row order only
    WHOLE_TABLE = "whole_table"  # result depends on which rows are present
    OPAQUE = "opaque"  # nothing is known about it
    TERMINAL = "terminal"  # its output is not a table (sem_agg, a single column)
    JOIN = "join"  # sem_join or an inner merge: pairs the rows of two inputs
    EXPAND = "expand"  # sem_sim_join: each row becomes its K nearest rows of a table used as written


# pandas methods that only add, drop or rename columns
_COLUMN_OPS = {"__getitem__", "drop", "rename"}
_SORT_OPS = {"sort_values", "sort_index"}
_WHOLE_TABLE_OPS = {"head", "tail", "nlargest", "nsmallest", "drop_duplicates"}


_INDEX_PREFIX = "<index of "


def _index_of(col_name: str) -> str:
    """Stands for the semantic index of a column, so a search stays after the indexing it uses."""
    return f"{_INDEX_PREFIX}{col_name}>"


def _given(frame: pd.DataFrame) -> pd.DataFrame:
    return frame


class FrameNode(ApplyFnNode):
    """Starts the LazyFrame built over a join's right DataFrame when operators are moved onto it.

    A source node would not do: execution with a single input feeds that input to every source.
    """

    fn: Any = _given

    def signature(self) -> str:
        return f"DataFrame({len(self.args[0])} rows)"


class ColumnOrderNode(BaseNode):
    """Puts the columns in the order the written plan returns them, after operators were moved.

    A column it does not list comes after those it lists.
    """

    columns: list[str]

    def __call__(self, df: pd.DataFrame | None = None, resolver: Any = None, **context: Any) -> pd.DataFrame:
        assert df is not None
        if not df.columns.is_unique:
            return df
        listed = [col for col in self.columns if col in df.columns]
        return df[listed + [col for col in df.columns if col not in listed]]

    def signature(self) -> str:
        return f"column_order({self.columns})"


@dataclass
class Operator:
    """One node of the pipeline, with what the optimizer needs to know about it."""

    index: int
    node: BaseNode
    kind: Kind
    reads: frozenset[str] = frozenset()
    reads_all: bool = False
    out_rows: int | None = None
    # Filled in by calibration: the columns the node adds or changes, and those it drops.
    writes: set[str] = field(default_factory=set)
    removes: set[str] = field(default_factory=set)
    #: A join's other input. ``None`` for a sem_sim_join, whose right input is used as written.
    right: "LogicalPlan | None" = None
    #: The key columns of a merge.
    left_keys: tuple[str, ...] = ()
    right_keys: tuple[str, ...] = ()
    # Filled in by ``build_query_block``.
    #: Position in the query block of the first operator of this operator's logical plan: the
    #: operators from there up to this one were written before it.
    scope: int = 0
    #: Tables whose rows the operator needs. For a join, ``left_tables`` and ``right_tables``.
    tables: frozenset[int] = frozenset()
    left_tables: frozenset[int] = frozenset()
    right_tables: frozenset[int] = frozenset()
    #: A join whose inputs share column names renames them, so nothing may cross it.
    rigid: bool = False

    @property
    def changes_rows(self) -> bool:
        return self.kind in (Kind.FILTER, Kind.PANDAS_FILTER, Kind.WHOLE_TABLE, Kind.JOIN, Kind.EXPAND)

    @property
    def takes_rows_by_position(self) -> bool:
        return isinstance(self.node, PandasOpNode) and not self.node.is_attr and self.node.op_name in ("head", "tail")

    @property
    def runs_on_sample(self) -> bool:
        """Calibration executes the node on the sample to learn its columns, cost or selectivity."""
        if self.kind in (Kind.PANDAS_FILTER, Kind.OPAQUE, Kind.JOIN, Kind.EXPAND):
            return True
        # Index nodes write to the user's index directory, so they are never run on the sample.
        return self.kind == Kind.ROW_LOCAL and not isinstance(self.node, (SemIndexNode, LoadSemIndexNode))


def _instruction_cols(text: str) -> frozenset[str]:
    try:
        return frozenset(lotus.nl_expression.parse_cols(text))
    except ValueError:
        return frozenset()


def _key_list(value: Any) -> tuple[str, ...]:
    keys = [value] if isinstance(value, str) else value
    return tuple(keys) if isinstance(keys, (list, tuple)) and all(isinstance(k, str) for k in keys) else ()


def _merge_operator(index: int, node: PandasOpNode) -> Operator | None:
    """An inner ``merge`` on named columns is a join that needs no model."""
    kwargs = node.kwargs or {}
    refs = {**(node.lf_args or {}), **(node.lf_kwargs or {})}
    right = refs.get("_lf_arg_0", refs.get("_lf_kwarg_right"))
    if right is None:
        right = node.args[0] if node.args else kwargs.get("right")
    left_keys = _key_list(kwargs.get("on", kwargs.get("left_on")))
    right_keys = _key_list(kwargs.get("on", kwargs.get("right_on")))
    options = set(kwargs) - {"right", "on", "left_on", "right_on", "how", "suffixes"}
    plan = _right_plan(right)
    if len(node.args) > 1 or len(refs) > 1 or options or kwargs.get("how", "inner") != "inner":
        return None
    if plan is None or not left_keys or len(left_keys) != len(right_keys):
        return None
    reads = frozenset(left_keys) | frozenset(right_keys)
    return Operator(index, node, Kind.JOIN, reads=reads, right=plan, left_keys=left_keys, right_keys=right_keys)


def _pandas_operator(index: int, node: PandasOpNode) -> Operator:
    kwargs = node.kwargs or {}
    if not node.is_attr and node.op_name == "merge":
        return _merge_operator(index, node) or Operator(index, node, Kind.OPAQUE)
    plain = not node.is_attr and not node.lf_args and not node.lf_kwargs
    if plain and node.op_name == "__getitem__" and node.args and isinstance(node.args[0], str):
        return Operator(index, node, Kind.TERMINAL)  # one column, as a Series
    if plain and node.op_name in _COLUMN_OPS:
        column_list = node.op_name != "__getitem__" or (bool(node.args) and isinstance(node.args[0], list))
        named = node.op_name == "__getitem__" or "columns" in kwargs
        if column_list and named:
            # Selecting columns drops every other one, so operators that add columns do not cross it.
            return Operator(index, node, Kind.ROW_LOCAL, reads_all=node.op_name == "__getitem__")
    if plain and node.op_name in _SORT_OPS:
        by = kwargs.get("by", node.args[0] if node.args else [])
        return Operator(index, node, Kind.SORT, reads=frozenset([by] if isinstance(by, str) else by))
    if plain and node.op_name in _WHOLE_TABLE_OPS:
        if node.op_name == "drop_duplicates":
            return Operator(index, node, Kind.WHOLE_TABLE, reads_all=True)
        n = kwargs.get("n", node.args[0] if node.args else 5)
        cols = kwargs.get("columns", node.args[1] if len(node.args) > 1 else [])
        if isinstance(n, int) and n >= 0:
            reads = frozenset([cols] if isinstance(cols, str) else cols)
            return Operator(index, node, Kind.WHOLE_TABLE, reads=reads, out_rows=n)
    return Operator(index, node, Kind.OPAQUE)


def classify(index: int, node: BaseNode) -> Operator:
    """The operator for one node. Anything not recognised is opaque: nothing moves across it."""
    if getattr(node, "return_stats", False):
        return Operator(index, node, Kind.OPAQUE)  # returns a (frame, stats) tuple
    if isinstance(node, ColumnOrderNode):
        return Operator(index, node, Kind.ROW_LOCAL, reads_all=True)
    if isinstance(node, SemFilterNode):
        reads = _instruction_cols(node.user_instruction)
        if node.cascade_args is not None and node.cascade_args.helper_filter_instruction:
            reads |= _instruction_cols(node.cascade_args.helper_filter_instruction)
        # With return_all the node labels rows instead of dropping them.
        extra = (("explanation", node.return_explanations), ("raw_output", node.return_raw_outputs))
        writes = {name + node.suffix for name, requested in extra if requested}
        return Operator(index, node, Kind.ROW_LOCAL if node.return_all else Kind.FILTER, reads=reads, writes=writes)
    if isinstance(node, SemMapNode):
        return Operator(index, node, Kind.ROW_LOCAL, reads=_instruction_cols(node.user_instruction))
    if isinstance(node, SemExtractNode):
        return Operator(index, node, Kind.ROW_LOCAL, reads=frozenset(node.input_cols))
    if isinstance(node, LLMAsJudgeNode):
        reads = _instruction_cols(node.judge_instruction) | frozenset(node.extra_cols_to_include or [])
        return Operator(index, node, Kind.ROW_LOCAL, reads=reads)
    if isinstance(node, PairwiseJudgeNode):
        reads = _instruction_cols(node.judge_instruction) | {node.col1, node.col2}
        return Operator(index, node, Kind.ROW_LOCAL, reads=reads)
    if isinstance(node, (SemIndexNode, LoadSemIndexNode)):
        return Operator(
            index, node, Kind.ROW_LOCAL, reads=frozenset([node.col_name]), writes={_index_of(node.col_name)}
        )
    if isinstance(node, PandasFilterNode):
        return Operator(index, node, Kind.PANDAS_FILTER, reads_all=True)
    if isinstance(node, PandasOpNode):
        return _pandas_operator(index, node)
    if isinstance(node, SemTopKNode) and not node.return_explanations and not node.group_by:
        return Operator(index, node, Kind.WHOLE_TABLE, reads=_instruction_cols(node.user_instruction), out_rows=node.K)
    if isinstance(node, SemSearchNode) and not node.return_scores:
        k = node.n_rerank if node.n_rerank is not None else node.K
        reads = frozenset([node.col_name, _index_of(node.col_name)])
        return Operator(index, node, Kind.WHOLE_TABLE, reads=reads, out_rows=k)
    if isinstance(node, SemDedupNode):
        return Operator(index, node, Kind.WHOLE_TABLE, reads=frozenset([node.col_name, _index_of(node.col_name)]))
    if isinstance(node, SemAggNode):
        return Operator(index, node, Kind.TERMINAL)
    if isinstance(node, SemJoinNode) and node.how == "inner":
        plan = _right_plan(node.right_df if node.right_df is not None else node.right_lf or node.right_source_node)
        if plan is not None:
            writes = {f"explanation{node.suffix}"} if node.return_explanations else set()
            reads = frozenset(real_column(col) for col in _instruction_cols(node.join_instruction))
            return Operator(index, node, Kind.JOIN, reads=reads, writes=writes, right=plan)
    if isinstance(node, SemSimJoinNode):
        return Operator(index, node, Kind.EXPAND, reads=frozenset([node.left_on, _index_of(node.left_on)]))
    return Operator(index, node, Kind.OPAQUE)


# ------------------------------------------------------------------
# Logical plans
# ------------------------------------------------------------------


@dataclass
class LogicalPlan:
    """One LazyFrame: where its rows come from and its operators, in the order written."""

    #: A source table, or ``None`` when the rows come from ``frame`` or ``union``.
    source: SourceNode | None = None
    #: A join's right input given as a DataFrame.
    frame: pd.DataFrame | None = None
    #: A concatenation of the logical plans in ``branches``.
    union: ApplyFnNode | None = None
    branches: list["LogicalPlan"] = field(default_factory=list)
    ops: list[Operator] = field(default_factory=list)

    @property
    def drop_duplicates(self) -> bool:
        return self.union is not None and self.union.fn is concat_unique

    def start(self, branches: list[Any] | None = None) -> BaseNode:
        """The node a LazyFrame over this plan begins with, given its rebuilt union branches."""
        if self.source is not None:
            return self.source
        if self.union is not None:
            return self.union.model_copy(update={"args": (branches,) + tuple(self.union.args[1:])})
        return FrameNode(args=(self.frame,))


def _union_branches(node: BaseNode) -> list[Any] | None:
    """The LazyFrames a node concatenates row-wise, if that is what it does."""
    from lotus.ast.lazyframe import LazyFrame

    if not isinstance(node, ApplyFnNode) or node.fn not in (pd.concat, concat_unique) or not node.args:
        return None
    kwargs = node.kwargs or {}
    branches = node.args[0]
    row_wise = len(node.args) == 1 and kwargs.get("axis", 0) in (0, "index") and "keys" not in kwargs
    if not row_wise or not isinstance(branches, (list, tuple)) or not branches:
        return None
    return list(branches) if all(isinstance(branch, LazyFrame) for branch in branches) else None


def logical_plan_of(nodes: list[BaseNode]) -> LogicalPlan | None:
    """The logical plan of a LazyFrame's nodes. ``None`` if it does not start from a table or a union."""
    if not nodes:
        return None
    first = nodes[0]
    ops = [classify(index, node) for index, node in enumerate(nodes[1:])]
    if isinstance(first, SourceNode):
        return LogicalPlan(source=first, ops=ops)
    branches = _union_branches(first)
    if branches is None:
        return None
    plans = [logical_plan_of(branch._nodes) for branch in branches]
    if any(plan is None for plan in plans):
        return None
    assert isinstance(first, ApplyFnNode)
    return LogicalPlan(union=first, branches=[plan for plan in plans if plan is not None], ops=ops)


def _right_plan(right: Any) -> LogicalPlan | None:
    from lotus.ast.lazyframe import LazyFrame

    if isinstance(right, pd.DataFrame):
        return LogicalPlan(frame=right)
    if isinstance(right, SourceNode):
        return LogicalPlan(source=right)
    return logical_plan_of(right._nodes) if isinstance(right, LazyFrame) else None


def join_columns(instruction: str, left_cols: Iterable[str], right_cols: Iterable[str]) -> tuple[str, str]:
    """The column of each side a sem_join compares, as named in its instruction.

    Follows ``DataFrame.sem_join``: ``{name:left}`` and ``{name:right}``, or a bare name that
    only one side has.
    """
    cols = lotus.nl_expression.parse_cols(instruction)
    left_cols, right_cols = set(left_cols), set(right_cols)
    left = next((c for c in reversed(cols) if ":left" in c), None)
    right = next((c for c in reversed(cols) if ":right" in c), None)
    left = left or next((c for c in cols if c in left_cols and c not in right_cols), None)
    right = right or next((c for c in cols if c in right_cols and c not in left_cols), None)
    if left is None or right is None:
        raise ValueError(f"cannot tell which columns {instruction!r} joins")
    return left, right


def real_column(label: str) -> str:
    """``name`` for ``name:left`` or ``name:right``."""
    return label.split(":left")[0].split(":right")[0]


def must_precede(first: Operator, second: Operator) -> bool:
    """Whether ``first``, written before ``second``, has to stay before it."""
    fixed = (Kind.OPAQUE, Kind.TERMINAL)
    if first.kind in fixed or second.kind in fixed or first.rigid or second.rigid:
        return True
    for whole, other in ((first, second), (second, first)):
        if whole.kind == Kind.WHOLE_TABLE and (other.changes_rows or other.kind == Kind.SORT):
            return True
        # A join does not keep the order of its rows, and adds columns to both of its inputs.
        if whole.kind in (Kind.JOIN, Kind.EXPAND) and (other.kind == Kind.SORT or other.reads_all):
            return True
    first_out = first.writes | first.removes
    second_out = second.writes | second.removes
    if first_out & (second.reads | second_out) or first.reads & second_out:
        return True
    return bool((first.reads_all and second_out) or (second.reads_all and first_out))


def dependencies(ops: list[Operator], reorder: bool = True) -> list[set[int]]:
    """For each operator, the positions of the earlier operators that must run before it.

    Only the operators written before an operator can constrain it: those of its own logical plan
    and of the right inputs joined into it. With ``reorder`` off they all do.
    """
    return [{i for i in range(op.scope, j) if not reorder or must_precede(ops[i], op)} for j, op in enumerate(ops)]


# ------------------------------------------------------------------
# Query blocks
# ------------------------------------------------------------------


@dataclass
class BaseTable:
    """Rows a query block starts from: a source, a join's right DataFrame, or a union of other blocks."""

    plan: LogicalPlan
    #: Rows at execution.
    cardinality: float
    #: The query blocks of a union's branches.
    branches: list["QueryBlock"] = field(default_factory=list)


@dataclass
class QueryBlock:
    """The operators that are ordered together: a logical plan's and those of its joins' right inputs.

    ``ops`` lists a right input's operators before the join that reads it, so the operators
    written before ``ops[i]`` are ``ops[ops[i].scope:i]``. ``calibrations`` holds what calibration
    measured for each. ``tail`` are the main plan's operators that stay as written.
    """

    tables: list[BaseTable] = field(default_factory=list)
    ops: list[Operator] = field(default_factory=list)
    calibrations: list[Any] = field(default_factory=list)
    tail: list[Operator] = field(default_factory=list)
    #: The columns ``ops`` return as written, in order. Empty if not known.
    columns: list[str] = field(default_factory=list)


def _owners(owner: dict[str, frozenset[int]], cols: Iterable[str]) -> frozenset[int]:
    return frozenset().union(*(owner.get(col, frozenset()) for col in cols))


def _add_plan(
    block: QueryBlock, plan: LogicalPlan, calibration: Any
) -> tuple[dict[str, frozenset[int]], frozenset[int]]:
    """Append a logical plan's calibrated operators to the block.

    Returns the tables each of its columns comes from, and all of its tables.
    """
    table = len(block.tables)
    branches = [build_query_block(branch, result) for branch, result in zip(plan.branches, calibration.branches)]
    block.tables.append(BaseTable(plan, float(calibration.table_cardinality), branches))
    scope = len(block.ops)
    owner = {col: frozenset([table]) for col in calibration.columns}
    present = frozenset([table])
    for op, result in zip(plan.ops[: calibration.tail_start], calibration.operators):
        op.writes |= set(result.writes)
        op.removes |= set(result.removes)
        if op.kind == Kind.JOIN:
            assert op.right is not None
            right_owner, right_present = _add_plan(block, op.right, result.right)
            left_keys, right_keys = op.left_keys, op.right_keys
            if isinstance(op.node, SemJoinNode):
                left, right = join_columns(op.node.join_instruction, owner, right_owner)
                left_keys, right_keys = (real_column(left),), (real_column(right),)
            op.left_tables, op.right_tables = _owners(owner, left_keys), _owners(right_owner, right_keys)
            shared = owner.keys() & right_owner.keys()
            # A merge on a column of the same name on both sides keeps one copy of it. Any
            # other column the two sides share is renamed.
            kept = set() if isinstance(op.node, SemJoinNode) else set(left_keys) & set(right_keys)
            op.rigid = bool(shared - kept)
            owner = {**owner, **right_owner, **{col: owner[col] | right_owner[col] for col in shared}}
            present |= right_present
            op.tables = op.left_tables | op.right_tables
            created = present
        else:
            # An operator runs where the columns it reads or overwrites are; one that depends on
            # the whole frame runs where it was written.
            needs = _owners(owner, op.reads | op.writes)
            whole = op.reads_all or op.kind in (Kind.SORT, Kind.WHOLE_TABLE, Kind.OPAQUE, Kind.PANDAS_FILTER)
            op.tables = created = present if whole or not needs else needs
        if op.kind in (Kind.JOIN, Kind.EXPAND):
            # Rows are renumbered, so a semantic index of the input no longer matches them.
            op.removes |= {col for col in owner if col.startswith(_INDEX_PREFIX)}
        for col in op.removes:
            owner.pop(col, None)
        owner.update({col: created for col in op.writes})
        op.scope = scope
        block.ops.append(op)
        block.calibrations.append(result)
    return owner, present


def build_query_block(plan: LogicalPlan, calibration: Any) -> QueryBlock:
    """The query block of a calibrated logical plan, with each operator's tables and written-before range set."""
    block = QueryBlock(tail=plan.ops[calibration.tail_start :], columns=list(calibration.output_columns))
    _add_plan(block, plan, calibration)
    # A join returns its pairs in an order that depends on where the other operators run, so
    # before a head or tail every join stays where it was written.
    for position, op in enumerate(block.ops + block.tail):
        if op.takes_rows_by_position:
            before = block.ops[op.scope : position] if position < len(block.ops) else block.ops
            for earlier in before:
                earlier.rigid = earlier.rigid or earlier.kind == Kind.JOIN
    return block
