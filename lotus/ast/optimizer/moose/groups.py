"""Orders and tunes the operators of a pipeline that joins several tables.

The plan is built one operator at a time. The joins applied so far split the tables into groups
of joined tables. An operator that is not a join can run once the tables it reads are in one
group, and costs its cost per row times the rows of that group. A join can run once each of its
sides is in one group, and costs its cost per pair times the pairs of the two groups, plus, when
it uses its proxy, the proxy's cost per row of both.

Each operator keeps a fixed share of its input, whichever point it runs at, so the rows of every
group follow from the set of operators applied. The search is then a dynamic program over that
set and the accuracy budget left, like the single-table one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .solver import _axis_mode, _bucket_array, _products_meet
from .types import OperatingPoint

_MIN_BUCKETS = 8

#: For operator ``i`` at a point, the cost per row of both inputs of a join's proxy that
#: embeds them. Zero for every other point.
SideCost = Callable[[int, OperatingPoint], float]


@dataclass(frozen=True)
class Step:
    """What the search needs to know about one operator."""

    #: Tables whose rows it needs. For a join, the tables of each side's columns instead.
    tables: frozenset[int]
    #: Rows out per row in. For a join, per pair.
    keep: float
    #: Operators that must run before it.
    after: frozenset[int]
    left: frozenset[int] = frozenset()
    right: frozenset[int] = frozenset()

    @property
    def is_join(self) -> bool:
        return bool(self.right)


class Groups:
    """The groups of joined tables, and their rows, after any set of operators."""

    def __init__(self, sizes: Sequence[float], steps: Sequence[Step]) -> None:
        self.sizes = list(sizes)
        self.steps = list(steps)
        self._states: dict[int, tuple[list[int], list[float]]] = {}

    def state(self, applied: int) -> tuple[list[int], list[float]]:
        """For each table, the group it is in and the rows of that group."""
        if applied not in self._states:
            group = list(range(len(self.sizes)))
            done = [step for i, step in enumerate(self.steps) if applied >> i & 1]
            for step in done:
                if step.is_join:
                    into, merged = group[min(step.left)], group[min(step.right)]
                    group = [into if g == merged else g for g in group]
            rows = [0.0] * len(self.sizes)
            for g in set(group):
                rows[g] = math.prod(size for table, size in enumerate(self.sizes) if group[table] == g)
            for step in done:
                rows[group[min(step.left or step.tables)]] *= step.keep
            self._states[applied] = (group, [rows[g] for g in group])
        return self._states[applied]

    def ready(self, applied: int, i: int) -> bool:
        step = self.steps[i]
        if applied >> i & 1 or any(not applied >> j & 1 for j in step.after):
            return False
        group, _ = self.state(applied)
        if not step.is_join:
            return len({group[table] for table in step.tables}) == 1
        left, right = {group[table] for table in step.left}, {group[table] for table in step.right}
        return len(left) == 1 and len(right) == 1 and left != right

    def units(self, applied: int, i: int) -> tuple[float, float]:
        """Rows (pairs, for a join) operator ``i`` runs on, and the rows a join's proxy embeds."""
        step = self.steps[i]
        group, rows = self.state(applied)
        if not step.is_join:
            return rows[min(step.tables)], 0.0
        left, right = rows[min(step.left)], rows[min(step.right)]
        return left * right, left + right

    def cost(self, order: Sequence[int], points: Sequence[OperatingPoint], side_cost: SideCost) -> float:
        """Cost of running the operators in ``order``, operator ``i`` at ``points[i]``."""
        total, applied = 0.0, 0
        for i in order:
            units, side = self.units(applied, i)
            total += points[i].r * units + side_cost(i, points[i]) * side
            applied |= 1 << i
        return total

    def reachable(self) -> list[int] | None:
        """Every set of operators some legal order passes through, or ``None`` if none finishes."""
        seen, frontier = {0}, [0]
        while frontier:
            applied = frontier.pop()
            for i in range(len(self.steps)):
                if self.ready(applied, i) and applied | 1 << i not in seen:
                    seen.add(applied | 1 << i)
                    frontier.append(applied | 1 << i)
        return sorted(seen) if (1 << len(self.steps)) - 1 in seen else None


def solve_groups(
    groups: Groups,
    menus: Sequence[Sequence[OperatingPoint]],
    side_cost: SideCost,
    target: tuple[float, float],
    k_buckets: int = 192,
    max_states: int = 2_000_000,
) -> tuple[float, list[int], list[OperatingPoint]] | None:
    """The cheapest legal order and point per operator whose precision and recall products meet
    ``target``. Returns the cost, the order and the points, or ``None`` if the search is too large.

    The budget on each axis is ``-log`` of its target, cut into ``k_buckets``. Each point's use of
    it is rounded up, so the plan returned meets the target.
    """
    m = len(groups.steps)
    states = groups.reachable()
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

    # Per operator: the points within budget, cheapest per bucket among those with the same
    # cost per row of a join's inputs.
    usable: list[list[tuple[int, int, int]]] = []
    for i, points in enumerate(menus):
        uses_pi = _bucket_array(np.array([p.b_pi for p in points]), modes[0], budgets[0], k_buckets)
        uses_rho = _bucket_array(np.array([p.b_rho for p in points]), modes[1], budgets[1], k_buckets)
        best: dict[tuple[int, int, float], int] = {}
        for j, point in enumerate(points):
            key = (int(uses_pi[j]), int(uses_rho[j]), side_cost(i, point))
            if key[0] <= caps[0] and key[1] <= caps[1] and (key not in best or point.r < points[best[key]].r):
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
        pick_point = np.full(shape, -1, dtype=np.int64)
        for i in range(m):
            if not groups.ready(applied, i):
                continue
            tail = values[applied | 1 << i]
            units, side = groups.units(applied, i)
            for use_pi, use_rho, j in usable[i]:
                point = menus[i][j]
                cost = point.r * units + side_cost(i, point) * side
                candidate = cost + tail[: shape[0] - use_pi, : shape[1] - use_rho]
                view = current[use_pi:, use_rho:]
                better = candidate < view
                view[better] = candidate[better]
                pick_op[use_pi:, use_rho:][better] = i
                pick_point[use_pi:, use_rho:][better] = j
        values[applied] = current
        picks[applied] = (pick_op, pick_point)

    left_pi, left_rho = caps
    if not math.isfinite(values[0][left_pi, left_rho]):
        return None
    cost = float(values[0][left_pi, left_rho])
    order: list[int] = []
    chosen: dict[int, OperatingPoint] = {}
    applied = 0
    while applied != full:
        i, j = int(picks[applied][0][left_pi, left_rho]), int(picks[applied][1][left_pi, left_rho])
        point = menus[i][j]
        order.append(i)
        chosen[i] = point
        applied |= 1 << i
        left_pi -= int(_bucket_array(np.array([point.b_pi]), modes[0], budgets[0], k_buckets)[0])
        left_rho -= int(_bucket_array(np.array([point.b_rho]), modes[1], budgets[1], k_buckets)[0])
    points = [chosen[i] for i in range(m)]
    if not _products_meet(points, (target[0], target[1], 0.0)):
        return None
    return cost, order, points
