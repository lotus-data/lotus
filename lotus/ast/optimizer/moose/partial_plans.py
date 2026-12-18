"""Orders the operators of a query that joins several tables, and picks their implementations.

The plan is built one operator at a time. A partial plan is one or more operator trees: the joins
applied so far say which base tables are in the same tree. An operator that is not a join is
eligible once the tables it reads are in one tree, and costs its cost per row times the
cardinality of that tree. A join is eligible once each of its sides is in one tree, and costs its
cost per pair times the pairs of the two trees, plus, when it uses its proxy, the proxy's cost
per row of both.

Each operator has a fixed selectivity, whichever implementation it runs with, so the cardinality
of every tree follows from the set of operators applied. The search is then a dynamic program
over that set and the accuracy budget left, like the single-table one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .solver import _axis_mode, _bucket_array, _products_meet
from .types import Implementation

_MIN_BUCKETS = 8

#: For operator ``i`` and one of its implementations, the cost per row of both inputs of a join's
#: proxy that embeds them. Zero for every other implementation.
SideCost = Callable[[int, Implementation], float]


@dataclass(frozen=True)
class OperatorSpec:
    """What the search needs to know about one operator."""

    #: Tables whose rows it needs. For a join, the tables of each side's columns instead.
    tables: frozenset[int]
    #: Rows out per row in. For a join, per pair.
    selectivity: float
    #: Operators that must run before it.
    after: frozenset[int]
    left: frozenset[int] = frozenset()
    right: frozenset[int] = frozenset()

    @property
    def is_join(self) -> bool:
        return bool(self.right)


class PartialPlans:
    """The operator trees, and their cardinalities, after any set of applied operators."""

    def __init__(self, cardinalities: Sequence[float], specs: Sequence[OperatorSpec]) -> None:
        #: Rows of each base table.
        self.cardinalities = list(cardinalities)
        self.specs = list(specs)
        self._trees: dict[int, tuple[list[int], list[float]]] = {}

    def trees(self, applied: int) -> tuple[list[int], list[float]]:
        """For each base table, the tree it is in and the cardinality of that tree."""
        if applied not in self._trees:
            tree = list(range(len(self.cardinalities)))
            done = [spec for i, spec in enumerate(self.specs) if applied >> i & 1]
            for spec in done:
                if spec.is_join:
                    into, merged = tree[min(spec.left)], tree[min(spec.right)]
                    tree = [into if t == merged else t for t in tree]
            rows = [0.0] * len(self.cardinalities)
            for t in set(tree):
                rows[t] = math.prod(n for table, n in enumerate(self.cardinalities) if tree[table] == t)
            for spec in done:
                rows[tree[min(spec.left or spec.tables)]] *= spec.selectivity
            self._trees[applied] = (tree, [rows[t] for t in tree])
        return self._trees[applied]

    def eligible(self, applied: int, i: int) -> bool:
        """Whether operator ``i`` may be applied next."""
        spec = self.specs[i]
        if applied >> i & 1 or any(not applied >> j & 1 for j in spec.after):
            return False
        tree, _ = self.trees(applied)
        if not spec.is_join:
            return len({tree[table] for table in spec.tables}) == 1
        left, right = {tree[table] for table in spec.left}, {tree[table] for table in spec.right}
        return len(left) == 1 and len(right) == 1 and left != right

    def units(self, applied: int, i: int) -> tuple[float, float]:
        """Rows (pairs, for a join) operator ``i`` runs on, and the rows a join's proxy embeds."""
        spec = self.specs[i]
        _, rows = self.trees(applied)
        if not spec.is_join:
            return rows[min(spec.tables)], 0.0
        left, right = rows[min(spec.left)], rows[min(spec.right)]
        return left * right, left + right

    def cost(self, order: Sequence[int], implementations: Sequence[Implementation], side_cost: SideCost) -> float:
        """Cost of running the operators in ``order``, operator ``i`` with ``implementations[i]``."""
        total, applied = 0.0, 0
        for i in order:
            units, side = self.units(applied, i)
            total += implementations[i].cost * units + side_cost(i, implementations[i]) * side
            applied |= 1 << i
        return total

    def reachable(self) -> list[int] | None:
        """Every set of operators some legal order passes through, or ``None`` if none finishes."""
        seen, frontier = {0}, [0]
        while frontier:
            applied = frontier.pop()
            for i in range(len(self.specs)):
                if self.eligible(applied, i) and applied | 1 << i not in seen:
                    seen.add(applied | 1 << i)
                    frontier.append(applied | 1 << i)
        return sorted(seen) if (1 << len(self.specs)) - 1 in seen else None


def solve_partial_plans(
    partial_plans: PartialPlans,
    implementations: Sequence[Sequence[Implementation]],
    side_cost: SideCost,
    target: tuple[float, float],
    k_buckets: int = 192,
    max_states: int = 2_000_000,
) -> tuple[float, list[int], list[Implementation]] | None:
    """The cheapest legal order and implementation per operator whose precision and recall products
    meet ``target``. Returns the cost, the order and the implementations, or ``None`` if the search
    is too large.

    The budget on each axis is ``-log`` of its target, cut into ``k_buckets``. Each implementation's
    use of it is rounded up, so the plan returned meets the target.
    """
    m = len(partial_plans.specs)
    states = partial_plans.reachable()
    if states is None:
        return None
    modes = _axis_mode(target[0]), _axis_mode(target[1])
    budgets = [-math.log(t) if mode == "budget" else 0.0 for t, mode in zip(target, modes)]
    budgeted = sum(mode == "budget" for mode in modes)
    while k_buckets > _MIN_BUCKETS and len(states) * (k_buckets + 1) ** budgeted > max_states:
        k_buckets //= 2
    if len(states) * (k_buckets + 1) ** budgeted > max_states:
        return None
    caps = [k_buckets if mode == "budget" else 0 for mode in modes]
    shape = (caps[0] + 1, caps[1] + 1)

    # Per operator: the implementations within budget, cheapest per bucket among those with the
    # same cost per row of a join's inputs.
    usable: list[list[tuple[int, int, int]]] = []
    for i, candidates in enumerate(implementations):
        uses_pi = _bucket_array(np.array([p.b_pi for p in candidates]), modes[0], budgets[0], k_buckets)
        uses_rho = _bucket_array(np.array([p.b_rho for p in candidates]), modes[1], budgets[1], k_buckets)
        best: dict[tuple[int, int, float], int] = {}
        for j, candidate in enumerate(candidates):
            key = (int(uses_pi[j]), int(uses_rho[j]), side_cost(i, candidate))
            cheaper = key not in best or candidate.cost < candidates[best[key]].cost
            if key[0] <= caps[0] and key[1] <= caps[1] and cheaper:
                best[key] = j
        if not best:
            return None
        usable.append([(key[0], key[1], j) for key, j in best.items()])

    full = (1 << m) - 1
    values: dict[int, np.ndarray] = {full: np.zeros(shape)}
    picks: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for applied in sorted(states, key=lambda mask: -bin(mask).count("1")):
        if applied == full:
            continue
        current = np.full(shape, np.inf)
        pick_op = np.full(shape, -1, dtype=np.int64)
        pick_implementation = np.full(shape, -1, dtype=np.int64)
        for i in range(m):
            if not partial_plans.eligible(applied, i):
                continue
            tail = values[applied | 1 << i]
            units, side = partial_plans.units(applied, i)
            for use_pi, use_rho, j in usable[i]:
                implementation = implementations[i][j]
                cost = implementation.cost * units + side_cost(i, implementation) * side
                total = cost + tail[: shape[0] - use_pi, : shape[1] - use_rho]
                view = current[use_pi:, use_rho:]
                better = total < view
                view[better] = total[better]
                pick_op[use_pi:, use_rho:][better] = i
                pick_implementation[use_pi:, use_rho:][better] = j
        values[applied] = current
        picks[applied] = (pick_op, pick_implementation)

    left_pi, left_rho = caps
    if not math.isfinite(values[0][left_pi, left_rho]):
        return None
    cost = float(values[0][left_pi, left_rho])
    order: list[int] = []
    chosen: dict[int, Implementation] = {}
    applied = 0
    while applied != full:
        i, j = int(picks[applied][0][left_pi, left_rho]), int(picks[applied][1][left_pi, left_rho])
        implementation = implementations[i][j]
        order.append(i)
        chosen[i] = implementation
        applied |= 1 << i
        left_pi -= int(_bucket_array(np.array([implementation.b_pi]), modes[0], budgets[0], k_buckets)[0])
        left_rho -= int(_bucket_array(np.array([implementation.b_rho]), modes[1], budgets[1], k_buckets)[0])
    result = [chosen[i] for i in range(m)]
    if not _products_meet(result, (target[0], target[1], 0.0)):
        return None
    return cost, order, result
