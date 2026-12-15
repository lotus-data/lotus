"""Turns a LazyFrame's nodes into stages the solver can order, and says which orders are legal.

Two operators may swap unless one reads a column the other writes or removes, or one is a
whole-table operator (its result depends on which rows are present) and the other changes the
row set.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import lotus.nl_expression
from lotus.ast.nodes import (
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
    SemMapNode,
    SemSearchNode,
    SemTopKNode,
)


class Kind(Enum):
    FILTER = "filter"  # sem_filter: the only operator with thresholds to tune
    ROW_LOCAL = "row_local"  # treats each row on its own and keeps every row
    PANDAS_FILTER = "pandas_filter"  # exact, free selection whose function is not inspected
    SORT = "sort"  # changes row order only
    WHOLE_TABLE = "whole_table"  # result depends on which rows are present
    OPAQUE = "opaque"  # nothing is known about it
    TERMINAL = "terminal"  # its output is not a table (sem_agg, a single column)


# pandas methods that only add, drop or rename columns
_COLUMN_OPS = {"__getitem__", "drop", "rename"}
_SORT_OPS = {"sort_values", "sort_index"}
_WHOLE_TABLE_OPS = {"head", "tail", "nlargest", "nsmallest", "drop_duplicates"}


def _index_of(col_name: str) -> str:
    """Stands for the semantic index of a column, so a search stays after the indexing it uses."""
    return f"<index of {col_name}>"


@dataclass
class Stage:
    """One node of the pipeline, with what the optimizer needs to know about it."""

    index: int
    node: BaseNode
    kind: Kind
    reads: frozenset[str] = frozenset()
    reads_all: bool = False
    out_rows: int | None = None
    # Filled in by profiling: the columns the node adds and drops on the sample.
    writes: set[str] = field(default_factory=set)
    removes: set[str] = field(default_factory=set)

    @property
    def changes_rows(self) -> bool:
        return self.kind in (Kind.FILTER, Kind.PANDAS_FILTER, Kind.WHOLE_TABLE)

    @property
    def runs_on_sample(self) -> bool:
        """Profiling executes the node on the sample to learn its columns, cost or keep rate."""
        if self.kind in (Kind.PANDAS_FILTER, Kind.OPAQUE):
            return True
        # Index nodes write to the user's index directory, so they are never run on the sample.
        return self.kind == Kind.ROW_LOCAL and not isinstance(self.node, (SemIndexNode, LoadSemIndexNode))


def _instruction_cols(text: str) -> frozenset[str]:
    try:
        return frozenset(lotus.nl_expression.parse_cols(text))
    except ValueError:
        return frozenset()


def _pandas_stage(index: int, node: PandasOpNode) -> Stage:
    kwargs = node.kwargs or {}
    plain = not node.is_attr and not node.lf_args and not node.lf_kwargs
    if plain and node.op_name == "__getitem__" and node.args and isinstance(node.args[0], str):
        return Stage(index, node, Kind.TERMINAL)  # one column, as a Series
    if plain and node.op_name in _COLUMN_OPS:
        column_list = node.op_name != "__getitem__" or (bool(node.args) and isinstance(node.args[0], list))
        named = node.op_name == "__getitem__" or "columns" in kwargs
        if column_list and named:
            return Stage(index, node, Kind.ROW_LOCAL)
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
    return Stage(index, node, Kind.OPAQUE)


def must_precede(first: Stage, second: Stage) -> bool:
    """Whether ``first``, written before ``second``, has to stay before it."""
    fixed = (Kind.OPAQUE, Kind.TERMINAL)
    if first.kind in fixed or second.kind in fixed:
        return True
    for whole, other in ((first, second), (second, first)):
        if whole.kind == Kind.WHOLE_TABLE and (other.changes_rows or other.kind == Kind.SORT):
            return True
    first_out = first.writes | first.removes
    second_out = second.writes | second.removes
    if first_out & (second.reads | second_out) or first.reads & second_out:
        return True
    return bool((first.reads_all and second_out) or (second.reads_all and first_out))


def dependencies(stages: list[Stage], reorder: bool = True) -> list[set[int]] | None:
    """For each stage, the positions of the earlier stages that must run before it.

    ``None`` keeps the order as written.
    """
    if not reorder:
        return None
    return [{i for i in range(j) if must_precede(stages[i], stages[j])} for j in range(len(stages))]
