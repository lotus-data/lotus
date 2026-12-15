"""Turns a LazyFrame's nodes into stages the solver can order, and says which orders are legal.

Two operators may swap unless one reads a column the other writes or removes, or one is a
whole-table operator (its result depends on which rows are present) and the other changes the
row set.

A pipeline with joins is a tree of chains: the main LazyFrame and the right input of each join.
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
    FILTER = "filter"  # sem_filter: the only operator with thresholds to tune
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
class Stage:
    """One node of the pipeline, with what the optimizer needs to know about it."""

    index: int
    node: BaseNode
    kind: Kind
    reads: frozenset[str] = frozenset()
    reads_all: bool = False
    out_rows: int | None = None
    # Filled in by profiling: the columns the node adds or changes, and those it drops.
    writes: set[str] = field(default_factory=set)
    removes: set[str] = field(default_factory=set)
    #: A join's other input. ``None`` for a sem_sim_join, whose right input is used as written.
    right: "Chain | None" = None
    #: The key columns of a merge.
    left_keys: tuple[str, ...] = ()
    right_keys: tuple[str, ...] = ()
    # Filled in by ``build_block``.
    #: Position in the block of the first operator of this stage's chain: the operators from
    #: there up to this one were written before it.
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
        """Profiling executes the node on the sample to learn its columns, cost or keep rate."""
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


def _merge_stage(index: int, node: PandasOpNode) -> Stage | None:
    """An inner ``merge`` on named columns is a join that needs no model."""
    kwargs = node.kwargs or {}
    refs = {**(node.lf_args or {}), **(node.lf_kwargs or {})}
    right = refs.get("_lf_arg_0", refs.get("_lf_kwarg_right"))
    if right is None:
        right = node.args[0] if node.args else kwargs.get("right")
    left_keys = _key_list(kwargs.get("on", kwargs.get("left_on")))
    right_keys = _key_list(kwargs.get("on", kwargs.get("right_on")))
    options = set(kwargs) - {"right", "on", "left_on", "right_on", "how", "suffixes"}
    chain = _right_chain(right)
    if len(node.args) > 1 or len(refs) > 1 or options or kwargs.get("how", "inner") != "inner":
        return None
    if chain is None or not left_keys or len(left_keys) != len(right_keys):
        return None
    reads = frozenset(left_keys) | frozenset(right_keys)
    return Stage(index, node, Kind.JOIN, reads=reads, right=chain, left_keys=left_keys, right_keys=right_keys)


def _pandas_stage(index: int, node: PandasOpNode) -> Stage:
    kwargs = node.kwargs or {}
    if not node.is_attr and node.op_name == "merge":
        return _merge_stage(index, node) or Stage(index, node, Kind.OPAQUE)
    plain = not node.is_attr and not node.lf_args and not node.lf_kwargs
    if plain and node.op_name == "__getitem__" and node.args and isinstance(node.args[0], str):
        return Stage(index, node, Kind.TERMINAL)  # one column, as a Series
    if plain and node.op_name in _COLUMN_OPS:
        column_list = node.op_name != "__getitem__" or (bool(node.args) and isinstance(node.args[0], list))
        named = node.op_name == "__getitem__" or "columns" in kwargs
        if column_list and named:
            # Selecting columns drops every other one, so operators that add columns do not cross it.
            return Stage(index, node, Kind.ROW_LOCAL, reads_all=node.op_name == "__getitem__")
    if plain and node.op_name in _SORT_OPS:
        by = kwargs.get("by", node.args[0] if node.args else [])
        return Stage(index, node, Kind.SORT, reads=frozenset([by] if isinstance(by, str) else by))
    if plain and node.op_name in _WHOLE_TABLE_OPS:
        if node.op_name == "drop_duplicates":
            return Stage(index, node, Kind.WHOLE_TABLE, reads_all=True)
        n = kwargs.get("n", node.args[0] if node.args else 5)
        cols = kwargs.get("columns", node.args[1] if len(node.args) > 1 else [])
        if isinstance(n, int) and n >= 0:
            reads = frozenset([cols] if isinstance(cols, str) else cols)
            return Stage(index, node, Kind.WHOLE_TABLE, reads=reads, out_rows=n)
    return Stage(index, node, Kind.OPAQUE)


def classify(index: int, node: BaseNode) -> Stage:
    """The stage for one node. Anything not recognised is opaque: nothing moves across it."""
    if getattr(node, "return_stats", False):
        return Stage(index, node, Kind.OPAQUE)  # returns a (frame, stats) tuple
    if isinstance(node, ColumnOrderNode):
        return Stage(index, node, Kind.ROW_LOCAL, reads_all=True)
    if isinstance(node, SemFilterNode):
        reads = _instruction_cols(node.user_instruction)
        if node.cascade_args is not None and node.cascade_args.helper_filter_instruction:
            reads |= _instruction_cols(node.cascade_args.helper_filter_instruction)
        # With return_all the node labels rows instead of dropping them.
        extra = (("explanation", node.return_explanations), ("raw_output", node.return_raw_outputs))
        writes = {name + node.suffix for name, requested in extra if requested}
        return Stage(index, node, Kind.ROW_LOCAL if node.return_all else Kind.FILTER, reads=reads, writes=writes)
    if isinstance(node, SemMapNode):
        return Stage(index, node, Kind.ROW_LOCAL, reads=_instruction_cols(node.user_instruction))
    if isinstance(node, SemExtractNode):
        return Stage(index, node, Kind.ROW_LOCAL, reads=frozenset(node.input_cols))
    if isinstance(node, LLMAsJudgeNode):
        reads = _instruction_cols(node.judge_instruction) | frozenset(node.extra_cols_to_include or [])
        return Stage(index, node, Kind.ROW_LOCAL, reads=reads)
    if isinstance(node, PairwiseJudgeNode):
        reads = _instruction_cols(node.judge_instruction) | {node.col1, node.col2}
        return Stage(index, node, Kind.ROW_LOCAL, reads=reads)
    if isinstance(node, (SemIndexNode, LoadSemIndexNode)):
        return Stage(index, node, Kind.ROW_LOCAL, reads=frozenset([node.col_name]), writes={_index_of(node.col_name)})
    if isinstance(node, PandasFilterNode):
        return Stage(index, node, Kind.PANDAS_FILTER, reads_all=True)
    if isinstance(node, PandasOpNode):
        return _pandas_stage(index, node)
    if isinstance(node, SemTopKNode) and not node.return_explanations and not node.group_by:
        return Stage(index, node, Kind.WHOLE_TABLE, reads=_instruction_cols(node.user_instruction), out_rows=node.K)
    if isinstance(node, SemSearchNode) and not node.return_scores:
        k = node.n_rerank if node.n_rerank is not None else node.K
        reads = frozenset([node.col_name, _index_of(node.col_name)])
        return Stage(index, node, Kind.WHOLE_TABLE, reads=reads, out_rows=k)
    if isinstance(node, SemDedupNode):
        return Stage(index, node, Kind.WHOLE_TABLE, reads=frozenset([node.col_name, _index_of(node.col_name)]))
    if isinstance(node, SemAggNode):
        return Stage(index, node, Kind.TERMINAL)
    if isinstance(node, SemJoinNode) and node.how == "inner":
        chain = _right_chain(node.right_df if node.right_df is not None else node.right_lf or node.right_source_node)
        if chain is not None:
            writes = {f"explanation{node.suffix}"} if node.return_explanations else set()
            reads = frozenset(real_column(col) for col in _instruction_cols(node.join_instruction))
            return Stage(index, node, Kind.JOIN, reads=reads, writes=writes, right=chain)
    if isinstance(node, SemSimJoinNode):
        return Stage(index, node, Kind.EXPAND, reads=frozenset([node.left_on, _index_of(node.left_on)]))
    return Stage(index, node, Kind.OPAQUE)


# ------------------------------------------------------------------
# Chains
# ------------------------------------------------------------------


@dataclass
class Chain:
    """One LazyFrame: where its rows come from and its operators, in the order written."""

    #: A source table, or ``None`` when the rows come from ``frame`` or ``union``.
    source: SourceNode | None = None
    #: A join's right input given as a DataFrame.
    frame: pd.DataFrame | None = None
    #: A concatenation of the chains in ``branches``.
    union: ApplyFnNode | None = None
    branches: list["Chain"] = field(default_factory=list)
    stages: list[Stage] = field(default_factory=list)

    @property
    def drop_duplicates(self) -> bool:
        return self.union is not None and self.union.fn is concat_unique

    def start(self, branches: list[Any] | None = None) -> BaseNode:
        """The node a LazyFrame over this chain begins with, given its rebuilt union branches."""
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


def chain_of(nodes: list[BaseNode]) -> Chain | None:
    """The chain for a LazyFrame's nodes. ``None`` if it does not start from a table or a union."""
    if not nodes:
        return None
    first = nodes[0]
    stages = [classify(index, node) for index, node in enumerate(nodes[1:])]
    if isinstance(first, SourceNode):
        return Chain(source=first, stages=stages)
    branches = _union_branches(first)
    if branches is None:
        return None
    chains = [chain_of(branch._nodes) for branch in branches]
    if any(chain is None for chain in chains):
        return None
    assert isinstance(first, ApplyFnNode)
    return Chain(union=first, branches=[chain for chain in chains if chain is not None], stages=stages)


def _right_chain(right: Any) -> Chain | None:
    from lotus.ast.lazyframe import LazyFrame

    if isinstance(right, pd.DataFrame):
        return Chain(frame=right)
    if isinstance(right, SourceNode):
        return Chain(source=right)
    return chain_of(right._nodes) if isinstance(right, LazyFrame) else None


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


def must_precede(first: Stage, second: Stage) -> bool:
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


def dependencies(stages: list[Stage], reorder: bool = True) -> list[set[int]]:
    """For each stage, the positions of the earlier stages that must run before it.

    Only the stages written before a stage can constrain it: those of its own chain and of the
    right inputs joined into it. With ``reorder`` off they all do.
    """
    return [
        {i for i in range(stage.scope, j) if not reorder or must_precede(stages[i], stage)}
        for j, stage in enumerate(stages)
    ]


# ------------------------------------------------------------------
# Blocks
# ------------------------------------------------------------------


@dataclass
class Table:
    """Rows a block starts from: a source, a join's right DataFrame, or a union of other blocks."""

    chain: Chain
    #: Rows at execution.
    size: float
    #: The blocks of a union's branches.
    branches: list["Block"] = field(default_factory=list)


@dataclass
class Block:
    """The operators that are ordered together: a chain's and those of its joins' right inputs.

    ``ops`` lists a right input's operators before the join that reads it, so the operators
    written before ``ops[i]`` are ``ops[ops[i].scope:i]``. ``results`` holds what profiling
    measured for each. ``tail`` are the main chain's operators that stay as written.
    """

    tables: list[Table] = field(default_factory=list)
    ops: list[Stage] = field(default_factory=list)
    results: list[Any] = field(default_factory=list)
    tail: list[Stage] = field(default_factory=list)
    #: The columns ``ops`` return as written, in order. Empty if not known.
    columns: list[str] = field(default_factory=list)


def _owners(owner: dict[str, frozenset[int]], cols: Iterable[str]) -> frozenset[int]:
    return frozenset().union(*(owner.get(col, frozenset()) for col in cols))


def _add_chain(block: Block, chain: Chain, profile: Any) -> tuple[dict[str, frozenset[int]], frozenset[int]]:
    """Append a chain's profiled operators to the block.

    Returns the tables each of its columns comes from, and all of its tables.
    """
    table = len(block.tables)
    branches = [build_block(branch, result) for branch, result in zip(chain.branches, profile.branches)]
    block.tables.append(Table(chain, float(profile.table_size), branches))
    scope = len(block.ops)
    owner = {col: frozenset([table]) for col in profile.columns}
    present = frozenset([table])
    for stage, result in zip(chain.stages[: profile.tail_start], profile.stages):
        stage.writes |= set(result.writes)
        stage.removes |= set(result.removes)
        if stage.kind == Kind.JOIN:
            assert stage.right is not None
            right_owner, right_present = _add_chain(block, stage.right, result.right)
            left_keys, right_keys = stage.left_keys, stage.right_keys
            if isinstance(stage.node, SemJoinNode):
                left, right = join_columns(stage.node.join_instruction, owner, right_owner)
                left_keys, right_keys = (real_column(left),), (real_column(right),)
            stage.left_tables, stage.right_tables = _owners(owner, left_keys), _owners(right_owner, right_keys)
            shared = owner.keys() & right_owner.keys()
            # A merge on a column of the same name on both sides keeps one copy of it. Any
            # other column the two sides share is renamed.
            kept = set() if isinstance(stage.node, SemJoinNode) else set(left_keys) & set(right_keys)
            stage.rigid = bool(shared - kept)
            owner = {**owner, **right_owner, **{col: owner[col] | right_owner[col] for col in shared}}
            present |= right_present
            stage.tables = stage.left_tables | stage.right_tables
            created = present
        else:
            # An operator runs where the columns it reads or overwrites are; one that depends on
            # the whole frame runs where it was written.
            needs = _owners(owner, stage.reads | stage.writes)
            whole = stage.reads_all or stage.kind in (Kind.SORT, Kind.WHOLE_TABLE, Kind.OPAQUE, Kind.PANDAS_FILTER)
            stage.tables = created = present if whole or not needs else needs
        if stage.kind in (Kind.JOIN, Kind.EXPAND):
            # Rows are renumbered, so a semantic index of the input no longer matches them.
            stage.removes |= {col for col in owner if col.startswith(_INDEX_PREFIX)}
        for col in stage.removes:
            owner.pop(col, None)
        owner.update({col: created for col in stage.writes})
        stage.scope = scope
        block.ops.append(stage)
        block.results.append(result)
    return owner, present


def build_block(chain: Chain, profile: Any) -> Block:
    """The block of a profiled chain, with each operator's tables and written-before range set."""
    block = Block(tail=chain.stages[profile.tail_start :], columns=list(profile.output_columns))
    _add_chain(block, chain, profile)
    # A join returns its pairs in an order that depends on where the other operators run, so
    # before a head or tail every join stays where it was written.
    for position, stage in enumerate(block.ops + block.tail):
        if stage.takes_rows_by_position:
            before = block.ops[stage.scope : position] if position < len(block.ops) else block.ops
            for earlier in before:
                earlier.rigid = earlier.rigid or earlier.kind == Kind.JOIN
    return block
