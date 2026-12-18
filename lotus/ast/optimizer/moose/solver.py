"""Certified candidate implementations of each operator and the budget DP that picks one per operator.

Thresholds follow Lotus's cascade rule: a row is accepted at ``score >= pos_threshold``,
otherwise rejected at ``score <= neg_threshold``, otherwise sent to the oracle. A NaN score
satisfies neither comparison, so its row always goes to the oracle.
"""

from __future__ import annotations

import math
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np
from scipy.special import betaincinv

from .types import AccuracyTarget, Implementation, Implementations, Key, Solution, ThresholdSweeps

EPS_DOMINATION = 1e-12


# --------------------------------------------------------------------------- #
# Clopper-Pearson
# --------------------------------------------------------------------------- #


def clopper_pearson_lower(k: np.ndarray, n: np.ndarray, error_rate: float) -> np.ndarray:
    """Exact one-sided Clopper-Pearson lower bound ``BetaInv(alpha; k, n-k+1)`` over aligned arrays."""
    k = np.rint(np.clip(np.asarray(k, dtype=np.float64), 0.0, None))
    n = np.asarray(n, dtype=np.float64)
    k = np.minimum(k, np.maximum(n, 0.0))
    alpha = min(0.5, float(error_rate))
    out = np.zeros(np.broadcast(k, n).shape, dtype=np.float64)
    empty = n <= 0
    if alpha <= 0.0:
        return np.where(empty, np.nan, out)
    full = (~empty) & (k >= n)
    interior = (~empty) & (k > 0) & (k < n)
    if np.any(full):
        out = np.where(full, alpha ** (1.0 / np.where(n > 0, n, 1.0)), out)
    if np.any(interior):
        a = np.where(interior, k, 1.0)
        b = np.where(interior, n - k + 1.0, 1.0)
        out = np.where(interior, betaincinv(a, b, alpha), out)
    return np.where(empty, np.nan, out)


# --------------------------------------------------------------------------- #
# Threshold sweeps
# --------------------------------------------------------------------------- #


def accept_rank(sorted_scores: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Count of scores not accepted: the rank of the first ``score >= pos``."""
    return np.searchsorted(sorted_scores, pos, side="left")


def reject_rank(sorted_scores: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """Count of scores rejected: ``score <= neg``."""
    return np.searchsorted(sorted_scores, neg, side="right")


def build_threshold_sweeps(scores: np.ndarray, oracle_keep: np.ndarray) -> ThresholdSweeps:
    """Sort a sample's proxy scores and count the oracle positives above each of them.

    Scores are finite or NaN: ``pos_threshold = inf`` has to accept no row and
    ``neg_threshold = -inf`` has to reject none.
    """
    values = np.asarray(scores, dtype=np.float64)
    keep = np.asarray(oracle_keep, dtype=bool)
    if np.isinf(values).any():
        raise ValueError("proxy scores must be finite or NaN")
    order = np.argsort(values, kind="stable")  # NaN sorts last
    scored = order[: int(np.count_nonzero(~np.isnan(values)))]
    suffix = np.zeros(scored.size + 1, dtype=np.int64)
    suffix[:-1] = np.cumsum(keep[scored][::-1])[::-1]
    return ThresholdSweeps(
        sorted_scores=values[scored],
        suffix_keep=suffix,
        sample_size=int(values.shape[0]),
        total_oracle=int(keep.sum()),
        sorted_row_positions=order,
    )


# --------------------------------------------------------------------------- #
# Cost of an implementation
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class CascadeCost:
    """Proxy on every row plus oracle on the share of rows the proxy leaves uncertain."""

    c_proxy: float
    c_oracle: float

    def costs(self, uncertain: np.ndarray) -> np.ndarray:
        return self.c_proxy + self.c_oracle * np.clip(uncertain, 0.0, None)


# --------------------------------------------------------------------------- #
# Candidate implementations
# --------------------------------------------------------------------------- #


def thin_levels(levels: list[tuple[float, float]], max_axis: int) -> list[tuple[float, float]]:
    """Evenly subsample an axis of (threshold, accuracy) levels down to ``max_axis``."""
    if len(levels) <= max_axis:
        return levels
    idx = np.linspace(0, len(levels) - 1, max_axis).round().astype(int)
    seen: set[int] = set()
    out: list[tuple[float, float]] = []
    for i in idx:
        if int(i) not in seen:
            seen.add(int(i))
            out.append(levels[int(i)])
    return out


def pareto_filter(implementations: Sequence[Implementation]) -> list[Implementation]:
    """Keep implementations not dominated in ``(b_pi, b_rho, cost, selectivity)`` (all minimized)."""
    if len(implementations) <= 1:
        return list(implementations)
    objectives = np.array([[p.b_pi, p.b_rho, p.cost, p.selectivity] for p in implementations], dtype=np.float64)
    return [p for p, k in zip(implementations, _pareto_mask_exact(objectives)) if k]


def _pareto_mask_exact(objectives: np.ndarray) -> np.ndarray:
    """Exact pairwise dominance mask, chunked to bound the temporaries."""
    m = objectives.shape[0]
    block = max(1, int(4_000_000 / max(1, m)))
    keep = np.ones(m, dtype=bool)
    columns = [np.ascontiguousarray(objectives[:, d]) for d in range(objectives.shape[1])]
    for start in range(0, m, block):
        stop = min(m, start + block)
        le = np.ones((stop - start, m), dtype=bool)
        lt = np.zeros((stop - start, m), dtype=bool)
        for column in columns:
            chunk = column[start:stop, None]
            le &= column[None, :] <= chunk + EPS_DOMINATION
            lt |= column[None, :] < chunk - EPS_DOMINATION
        dominated = le & lt
        dominated[np.arange(stop - start), np.arange(start, stop)] = False
        keep[start:stop] = ~dominated.any(axis=1)
    return keep


def candidate_implementations(
    sweeps: ThresholdSweeps,
    c_proxy: float,
    c_oracle: float,
    precision_confidence: float,
    recall_confidence: float,
    max_axis: int = 64,
    proxy: str | None = None,
    family_size: float = 1,
    include_pure_oracle: bool = True,
    cost_function: CascadeCost | None = None,
    exit_layer: int | None = None,
) -> list[Implementation]:
    """An operator's implementations over one proxy's threshold grid, priced and Clopper-Pearson certified.

    The error rate of each axis is split over its threshold grid and over the ``family_size``
    candidate proxies of the operator.
    """
    n = sweeps.sample_size
    if n <= 0:
        return []
    full, suffix = sweeps.sorted_scores, sweeps.suffix_keep
    scored = int(full.size)
    total_oracle = int(sweeps.total_oracle)
    # Rows with a NaN score are sent to the oracle by every implementation.
    unscored = n - scored
    unscored_pos = total_oracle - int(suffix[0])
    if cost_function is None:
        cost_function = CascadeCost(float(c_proxy), float(c_oracle))

    candidates: list[Implementation] = []
    grid = np.unique(full)
    if grid.size:
        # ``pos = grid[j + 1]`` accepts exactly the rows scoring above ``grid[j]``, so the accepted
        # sets are those of a strict comparison at every observed score; ``inf`` accepts none.
        pos_grid = np.append(grid[1:], np.inf)
        # A weighted Bonferroni split may hand a proxy a fractional family.
        fam = max(1.0, float(family_size))
        alpha_prec = (1.0 - float(precision_confidence)) / (pos_grid.size * fam)
        alpha_rec = (1.0 - float(recall_confidence)) / ((grid.size + 1) * fam)

        below = accept_rank(full, pos_grid)
        kept = scored - below
        pi_values = np.where(kept <= 0, 0.0, clopper_pearson_lower(suffix[below], kept, alpha_prec))
        # The leading level accepts no row and so spends no precision; the grid's own ``inf``
        # level is the same decision at a bound of 0, which the dominance filter drops.
        prec = [(math.inf, 1.0)] + list(zip(pos_grid.tolist(), pi_values.tolist()))

        retained = suffix[reject_rank(full, grid)] + unscored_pos
        if total_oracle <= 0:
            rho_values = np.zeros(grid.shape, dtype=np.float64)
        else:
            rho_values = clopper_pearson_lower(retained, np.full(retained.shape, total_oracle), alpha_rec)
        rec = list(zip(grid.tolist(), rho_values.tolist()))

        prec = thin_levels(prec, max_axis)
        rec = thin_levels(rec, max_axis)
        t_pos = np.array([t for t, _ in prec], dtype=np.float64)
        pi_axis = np.clip(np.array([p for _, p in prec], dtype=np.float64), 0.0, 1.0)
        t_neg = np.array([t for t, _ in rec], dtype=np.float64)
        rho_axis = np.clip(np.array([r for _, r in rec], dtype=np.float64), 0.0, 1.0)

        up_rank = accept_rank(full, t_pos)[None, :]
        lo_rank = reject_rank(full, t_neg)[:, None]
        # A row cannot be both accepted and rejected: ``neg < pos`` always.
        legal = t_pos[None, :] > t_neg[:, None]

        uncertain = (up_rank - lo_rank + unscored) / float(n)
        band = suffix[lo_rank] - suffix[up_rank] + unscored_pos
        selectivity = np.clip((scored - up_rank + np.clip(band, 0, None)) / float(n), 0.0, 1.0)
        cost = cost_function.costs(uncertain)
        if np.any(legal & (~np.isfinite(cost) | (cost < 0.0))):
            raise RuntimeError("an implementation was priced at an invalid cost")

        with np.errstate(divide="ignore"):
            b_pi = np.where(pi_axis > 0.0, -np.log(np.where(pi_axis > 0.0, pi_axis, 1.0)), np.inf)
            b_rho = np.where(rho_axis > 0.0, -np.log(np.where(rho_axis > 0.0, rho_axis, 1.0)), np.inf)

        candidates = [
            Implementation(
                pi=float(pi_axis[c]),
                rho=float(rho_axis[r]),
                cost=float(cost[r, c]),
                selectivity=float(selectivity[r, c]),
                b_pi=float(b_pi[c]),
                b_rho=float(b_rho[r]),
                neg_threshold=float(t_neg[r]),
                pos_threshold=float(t_pos[c]),
                proxy=proxy,
                exit_layer=exit_layer,
                uncertain_fraction=float(max(0.0, uncertain[r, c])),
            )
            for r, c in zip(*np.nonzero(legal))
        ]
    if include_pure_oracle:
        candidates.append(
            replace(
                oracle_implementation(c_oracle, None),
                selectivity=float(min(1.0, max(0.0, total_oracle / float(n)))),
                proxy=proxy,
                exit_layer=exit_layer,
            )
        )
    return pareto_filter(candidates)


def oracle_implementation(c_oracle: float, oracle_keep: np.ndarray | None) -> Implementation:
    """The implementation that runs the oracle on every row: exact, at the oracle's cost."""
    selectivity = 1.0
    if oracle_keep is not None and np.asarray(oracle_keep).size > 0:
        selectivity = float(np.asarray(oracle_keep, dtype=float).mean())
        if not math.isfinite(selectivity):
            selectivity = 1.0
    return Implementation(
        pi=1.0,
        rho=1.0,
        cost=float(c_oracle),
        selectivity=float(min(1.0, max(0.0, selectivity))),
        b_pi=0.0,
        b_rho=0.0,
        neg_threshold=-math.inf,
        pos_threshold=math.inf,
        pure_oracle=True,
        uncertain_fraction=1.0,
    )


# --------------------------------------------------------------------------- #
# Cascade cost over executed operators and legal orders
# --------------------------------------------------------------------------- #


def dependency_predecessors(
    num_operators: int, dependencies: Sequence[AbstractSet[int]] | None = None
) -> tuple[frozenset[int], ...]:
    """Validate a topological precedence DAG; ``None`` means a serial order."""
    if num_operators < 0:
        raise ValueError(f"num_operators must be non-negative, got {num_operators}")
    if dependencies is None:
        return tuple(frozenset({i - 1}) if i else frozenset() for i in range(num_operators))
    raw = list(dependencies)
    if not raw and num_operators <= 1:
        return tuple(frozenset() for _ in range(num_operators))
    if len(raw) != num_operators:
        raise ValueError(
            f"dependency metadata needs one predecessor set per operator; got {len(raw)} for {num_operators}"
        )
    out: list[frozenset[int]] = []
    for i, predecessors_raw in enumerate(raw):
        values = list(predecessors_raw)
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in values):
            raise ValueError(f"dependency metadata must contain integer indexes; operator {i}: {values!r}")
        predecessors = {int(v) for v in values}
        invalid = sorted(v for v in predecessors if v < 0 or v >= i)
        if invalid:
            raise ValueError(f"dependency metadata must be topologically ordered: operator {i} has {invalid}")
        out.append(frozenset(predecessors))
    return tuple(out)


def ordered_cascade_cost(implementations: Sequence[Implementation], order: Sequence[int]) -> float:
    """Cost of executing ``implementations`` in ``order``, each priced on the rows reaching it."""
    if len(order) != len(implementations) or set(order) != set(range(len(implementations))):
        raise ValueError(f"order must contain every operator index once; got {list(order)!r}")
    cost = 0.0
    rows_reaching = 1.0
    for index in order:
        op = implementations[index]
        cost += rows_reaching * op.cost
        rows_reaching *= op.selectivity
    return cost


def minimum_topological_solution(
    implementations: Sequence[Implementation], predecessors: Sequence[AbstractSet[int]]
) -> tuple[float, tuple[int, ...]]:
    """``V(S)=min_i[cost_i + selectivity_i*V(S u {i})]`` over legal orders, with the winning order."""
    m = len(implementations)
    if len(predecessors) != m:
        raise ValueError("cost requires one predecessor set per implementation")
    masks = _predecessor_masks(predecessors)
    full_mask = (1 << m) - 1
    choices: dict[int, int] = {}
    memo: dict[int, float] = {}

    def _cost(covered: int) -> float:
        if covered == full_mask:
            return 0.0
        cached = memo.get(covered)
        if cached is not None:
            return cached
        best = float("inf")
        for i, op in enumerate(implementations):
            bit = 1 << i
            if covered & bit or masks[i] & ~covered:
                continue
            candidate = op.cost + op.selectivity * _cost(covered | bit)
            if candidate < best:
                best = candidate
                choices[covered] = i
        memo[covered] = best
        return best

    result = _cost(0)
    if not math.isfinite(result):
        raise ValueError("dependency metadata contains a cycle")
    covered = 0
    order: list[int] = []
    while covered != full_mask:
        i = choices[covered]
        order.append(i)
        covered |= 1 << i
    return result, tuple(order)


def cascade_cost(
    implementations: Sequence[Implementation], dependencies: Sequence[AbstractSet[int]] | None = None
) -> float:
    """Minimum cascade cost of one implementation per operator over the legal orders."""
    predecessors = dependency_predecessors(len(implementations), dependencies)
    return minimum_topological_solution(implementations, predecessors)[0]


# --------------------------------------------------------------------------- #
# Solvers
# --------------------------------------------------------------------------- #


def meets_target(prod: float, target: float) -> bool:
    """Whether a product of per-operator rates clears a pipeline target."""
    if target <= 0.0:
        return True
    if prod <= 0.0:
        return False
    return math.log(prod) >= math.log(target) - 1e-9


def _meets_target_array(prod: np.ndarray, target: float) -> np.ndarray:
    """``meets_target`` over an array of products."""
    if target <= 0.0:
        return np.ones(prod.shape, dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (prod > 0.0) & (np.log(np.where(prod > 0.0, prod, 1.0)) >= math.log(target) - 1e-9)


def _p_each(target_p: float, m: int) -> float:
    return min(1.0, float(target_p) ** (1.0 / m)) if m > 0 else 1.0


def operator_confidences(keys: Sequence[Key], selectable: Sequence[Key] | None, target_p: float) -> dict[Key, float]:
    """Split the confidence over the operators the optimizer chooses for; any other operator carries 1.0."""
    if selectable is None:
        return {k: _p_each(target_p, len(keys)) for k in keys}
    chosen = set(selectable)
    p_each = _p_each(target_p, sum(1 for k in keys if k in chosen))
    return {k: (p_each if k in chosen else 1.0) for k in keys}


def _predecessor_masks(predecessors: Sequence[AbstractSet[int]]) -> list[int]:
    """Predecessor sets as bitmasks."""
    masks = []
    for deps in predecessors:
        mask = 0
        for dependency in deps:
            mask |= 1 << int(dependency)
        masks.append(mask)
    return masks


def _axis_mode(target: float) -> str:
    """Whether an axis is free, exact or budgeted."""
    if target <= 0.0:
        return "free"
    if target >= 1.0:
        return "exact"
    return "budget"


def _bucket_array(values: np.ndarray, mode: str, budget: float, k_buckets: int) -> np.ndarray:
    """Quantize an array of ``-log`` budgets onto the DP grid."""
    values = np.asarray(values, dtype=np.float64)
    if mode == "free":
        return np.zeros(values.shape, dtype=np.int64)
    if mode == "exact":
        return np.where(values <= 1e-9, 0, k_buckets + 1).astype(np.int64)
    scaled = np.ceil((values / budget) * k_buckets)
    return np.where(np.isfinite(values), scaled, k_buckets + 1).astype(np.int64)


@dataclass(frozen=True)
class SolveConfig:
    """Knobs of the discrete solve: bucket resolution and the exhaustive-search cap."""

    k_buckets: int = 192
    exhaustive_cap: int = 5_000_000
    max_theoretical_states: int = 2_000_000


@dataclass(frozen=True)
class OptimizationProblem:
    """One query's candidate implementations per operator plus its precedence DAG."""

    implementations: Implementations
    dependencies: Sequence[AbstractSet[int]] | None = None
    keys: tuple[Key, ...] = ()
    #: Operators the optimizer chooses an implementation for; ``None`` means every operator.
    selectable: tuple[Key, ...] | None = None

    def operator_keys(self) -> list[Key]:
        return list(self.keys) if self.keys else list(self.implementations.keys())


Target = tuple[float, float, float]
OperatorArray = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int]]


def _operator_arrays(
    implementations: Implementations,
    keys: Sequence[Key],
    mode_pi: str,
    mode_rho: str,
    budget_pi: float,
    budget_rho: float,
    k_buckets: int,
    cap_pi: int,
    cap_rho: int,
) -> list[OperatorArray] | None:
    """Bucketed, dominance-pruned (cost, selectivity) arrays per operator.

    ``None`` if an operator has no implementation in budget.
    """
    arrays = []
    for key in keys:
        candidates = implementations[key]
        bpi = _bucket_array(np.array([p.b_pi for p in candidates], dtype=np.float64), mode_pi, budget_pi, k_buckets)
        brho = _bucket_array(np.array([p.b_rho for p in candidates], dtype=np.float64), mode_rho, budget_rho, k_buckets)
        cost = np.array([p.cost for p in candidates], dtype=np.float64)
        selectivity = np.array([p.selectivity for p in candidates], dtype=np.float64)
        index = np.nonzero((bpi <= cap_pi) & (brho <= cap_rho))[0]
        if index.size == 0:
            return None
        bpi, brho, cost, selectivity = bpi[index], brho[index], cost[index], selectivity[index]
        keep = _bucket_skyline(bpi, brho, cost, selectivity)
        arrays.append((bpi[keep], brho[keep], cost[keep], selectivity[keep], [int(i) for i in index[keep]]))
    return arrays


def _bucket_skyline(bpi: np.ndarray, brho: np.ndarray, cost: np.ndarray, selectivity: np.ndarray) -> np.ndarray:
    """Indexes of the (cost, selectivity) skyline within each (b_pi, b_rho) bucket."""
    keys = bpi.astype(np.int64) * (brho.max(initial=0) + 2) + brho.astype(np.int64)
    order = np.lexsort((np.arange(cost.size), selectivity, cost, keys))
    keep: list[int] = []
    current_key = None
    best = np.inf
    for idx in order:
        if keys[idx] != current_key:
            current_key = keys[idx]
            best = np.inf
        if selectivity[idx] < best:
            best = selectivity[idx]
            keep.append(int(idx))
    return np.sort(np.array(keep, dtype=np.int64))


def _products_meet(implementations: Sequence[Implementation], target: Target) -> bool:
    """Whether the implementations' precision and recall products clear the pipeline targets."""
    return meets_target(math.prod(p.pi for p in implementations), target[0]) and meets_target(
        math.prod(p.rho for p in implementations), target[1]
    )


def _solution(
    problem: OptimizationProblem,
    keys: Sequence[Key],
    chosen: dict[Key, Implementation],
    target_p: float,
    predecessors: Sequence[AbstractSet[int]],
    solver: str,
) -> Solution:
    """The chosen implementations in their cheapest legal order."""
    cost, order = minimum_topological_solution([chosen[k] for k in keys], predecessors)
    confidence = operator_confidences(keys, problem.selectable, target_p)
    targets = {k: AccuracyTarget(chosen[k].pi, chosen[k].rho, confidence[k]) for k in keys}
    return Solution(targets, cost, chosen, tuple(keys[i] for i in order), solver)


def solve_budget_dp(problem: OptimizationProblem, target: Target, cfg: SolveConfig = SolveConfig()) -> Solution | None:
    """Backward DP over quantized ``(b_pi, b_rho)`` budgets in the fixed pipeline order."""
    target_pi, target_rho, target_p = target
    keys = problem.operator_keys()
    if not keys or any(not problem.implementations[k] for k in keys):
        return None
    k_buckets = int(cfg.k_buckets)
    mode_pi, mode_rho = _axis_mode(target_pi), _axis_mode(target_rho)
    budget_pi = -math.log(target_pi) if mode_pi == "budget" else 0.0
    budget_rho = -math.log(target_rho) if mode_rho == "budget" else 0.0
    arrays = _operator_arrays(
        problem.implementations, keys, mode_pi, mode_rho, budget_pi, budget_rho, k_buckets, k_buckets, k_buckets
    )
    if arrays is None:
        return None

    m = len(keys)
    side = k_buckets + 1
    cost_next = np.zeros((side, side), dtype=np.float64)
    choices: list[np.ndarray] = [np.empty(0, dtype=np.int64)] * m
    for i in range(m - 1, -1, -1):
        bpi, brho, cost, selectivity, _ = arrays[i]
        current = np.full((side, side), np.inf, dtype=np.float64)
        pick = np.full((side, side), -1, dtype=np.int64)
        for j in range(cost.size):
            bp, br = int(bpi[j]), int(brho[j])
            candidate = cost[j] + selectivity[j] * cost_next[: side - bp, : side - br]
            view = current[bp:, br:]
            better = candidate < view
            view[better] = candidate[better]
            pick[bp:, br:][better] = j
        cost_next = current
        choices[i] = pick

    if not math.isfinite(cost_next[k_buckets, k_buckets]):
        return None
    chosen: dict[Key, Implementation] = {}
    remaining_pi, remaining_rho = k_buckets, k_buckets
    for i in range(m):
        j = int(choices[i][remaining_pi, remaining_rho])
        if j < 0:
            return None
        bpi, brho, _, _, index = arrays[i]
        chosen[keys[i]] = problem.implementations[keys[i]][index[j]]
        remaining_pi -= int(bpi[j])
        remaining_rho -= int(brho[j])
    if not _products_meet([chosen[k] for k in keys], target):
        return None
    return _solution(problem, keys, chosen, target_p, dependency_predecessors(m), "dp")


def solve_dag_budget_dp(
    problem: OptimizationProblem, target: Target, cfg: SolveConfig = SolveConfig()
) -> Solution | None:
    """Subset x quantized-budget DP that jointly picks implementations and a legal order."""
    target_pi, target_rho, target_p = target
    keys = problem.operator_keys()
    if not keys or any(not problem.implementations[k] for k in keys):
        return None
    m = len(keys)
    k_buckets = int(cfg.k_buckets)
    if k_buckets <= 0:
        raise ValueError(f"k_buckets must be positive, got {cfg.k_buckets}")
    predecessors = dependency_predecessors(m, problem.dependencies)
    mode_pi, mode_rho = _axis_mode(target_pi), _axis_mode(target_rho)
    budget_pi = -math.log(target_pi) if mode_pi == "budget" else 0.0
    budget_rho = -math.log(target_rho) if mode_rho == "budget" else 0.0
    cap_pi = k_buckets if mode_pi == "budget" else 0
    cap_rho = k_buckets if mode_rho == "budget" else 0
    if (1 << m) * (cap_pi + 1) * (cap_rho + 1) > int(cfg.max_theoretical_states):
        return None
    arrays = _operator_arrays(
        problem.implementations, keys, mode_pi, mode_rho, budget_pi, budget_rho, k_buckets, cap_pi, cap_rho
    )
    if arrays is None:
        return None

    masks = _predecessor_masks(predecessors)
    full_mask = (1 << m) - 1
    shape = (cap_pi + 1, cap_rho + 1)
    values: dict[int, np.ndarray] = {full_mask: np.zeros(shape, dtype=np.float64)}
    picks: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for covered in sorted(range(full_mask), key=lambda mask: -bin(mask).count("1")):
        current = np.full(shape, np.inf, dtype=np.float64)
        pick_operator = np.full(shape, -1, dtype=np.int64)
        pick_implementation = np.full(shape, -1, dtype=np.int64)
        for i in range(m):
            bit = 1 << i
            if covered & bit or masks[i] & ~covered:
                continue
            tail = values.get(covered | bit)
            if tail is None:
                continue
            bpi, brho, cost, selectivity, _ = arrays[i]
            for j in range(cost.size):
                bp, br = int(bpi[j]), int(brho[j])
                candidate = cost[j] + selectivity[j] * tail[: shape[0] - bp, : shape[1] - br]
                view = current[bp:, br:]
                better = candidate < view
                view[better] = candidate[better]
                pick_operator[bp:, br:][better] = i
                pick_implementation[bp:, br:][better] = j
        values[covered] = current
        picks[covered] = (pick_operator, pick_implementation)

    if not math.isfinite(values[0][cap_pi, cap_rho]):
        return None
    chosen: dict[Key, Implementation] = {}
    covered = 0
    remaining_pi, remaining_rho = cap_pi, cap_rho
    while covered != full_mask:
        pick_operator, pick_implementation = picks[covered]
        i = int(pick_operator[remaining_pi, remaining_rho])
        j = int(pick_implementation[remaining_pi, remaining_rho])
        if i < 0 or j < 0:
            return None
        bpi, brho, _, _, index = arrays[i]
        chosen[keys[i]] = problem.implementations[keys[i]][index[j]]
        covered |= 1 << i
        remaining_pi -= int(bpi[j])
        remaining_rho -= int(brho[j])
    if not _products_meet([chosen[k] for k in keys], target):
        return None
    return _solution(problem, keys, chosen, target_p, predecessors, "dp")


def structural_fallback_plan(problem: OptimizationProblem, target: Target) -> Solution | None:
    """Most accurate implementation per operator; used when there are too many candidates to search."""
    keys = problem.operator_keys()
    if not keys or any(not problem.implementations[k] for k in keys):
        return None
    chosen = {k: max(problem.implementations[k], key=lambda p: (min(p.pi, p.rho), -p.cost)) for k in keys}
    if not _products_meet([chosen[k] for k in keys], target):
        return None
    predecessors = dependency_predecessors(len(keys), problem.dependencies)
    return _solution(problem, keys, chosen, target[2], predecessors, "structural")


def _subset_cost_arrays(
    cost: list[np.ndarray], selectivity: list[np.ndarray], predecessors: Sequence[AbstractSet[int]]
) -> np.ndarray:
    """``V(S)`` evaluated over a whole block of candidate combinations."""
    m = len(cost)
    masks = _predecessor_masks(predecessors)
    full_mask = (1 << m) - 1
    shape = np.broadcast(*cost).shape if m > 1 else cost[0].shape
    values: dict[int, np.ndarray] = {full_mask: np.zeros(shape, dtype=np.float64)}
    for covered in sorted(range(full_mask), key=lambda mask: -bin(mask).count("1")):
        best = np.full(shape, np.inf, dtype=np.float64)
        for i in range(m):
            bit = 1 << i
            if covered & bit or masks[i] & ~covered:
                continue
            tail = values.get(covered | bit)
            if tail is None:
                continue
            candidate = cost[i] + selectivity[i] * tail
            best = np.where(candidate < best, candidate, best)
        values[covered] = best
    return values[0]


def _product(columns: Sequence[np.ndarray]) -> np.ndarray:
    """Broadcast product of one column per operator."""
    out = columns[0]
    for column in columns[1:]:
        out = out * column
    return out


def solve_exhaustive(problem: OptimizationProblem, target: Target) -> Solution | None:
    """Joint implementation/order search over every combination that meets the product guarantees."""
    target_pi, target_rho, target_p = target
    keys = problem.operator_keys()
    if not keys or any(not problem.implementations[k] for k in keys):
        return None
    m = len(keys)
    predecessors = dependency_predecessors(m, problem.dependencies)
    per_operator = [problem.implementations[k] for k in keys]

    def _column(values: Sequence[float], op: int) -> np.ndarray:
        shape = [1] * m
        shape[op] = len(values)
        return np.asarray(values, dtype=np.float64).reshape(shape)

    pi_cols = [_column([p.pi for p in candidates], i) for i, candidates in enumerate(per_operator)]
    rho_cols = [_column([p.rho for p in candidates], i) for i, candidates in enumerate(per_operator)]
    cost_cols = [_column([p.cost for p in candidates], i) for i, candidates in enumerate(per_operator)]
    selectivity_cols = [_column([p.selectivity for p in candidates], i) for i, candidates in enumerate(per_operator)]

    best_cost = float("inf")
    best_combo: tuple[int, ...] | None = None
    for outer in range(len(per_operator[0])):
        # One implementation of the first operator at a time, which bounds the size of a block.
        pi_block, rho_block, cost_block, selectivity_block = (
            [cols[0][outer : outer + 1]] + cols[1:] for cols in (pi_cols, rho_cols, cost_cols, selectivity_cols)
        )
        feasible = _meets_target_array(_product(pi_block), target_pi) & _meets_target_array(
            _product(rho_block), target_rho
        )
        if not np.any(feasible):
            continue
        costs = _subset_cost_arrays(cost_block, selectivity_block, predecessors)
        costs = np.where(np.broadcast_to(feasible, costs.shape), costs, np.inf)
        index = int(np.argmin(costs))
        if costs.flat[index] < best_cost:
            best_cost = float(costs.flat[index])
            combo = [int(c) for c in np.unravel_index(index, costs.shape)]
            best_combo = (outer, *combo[1:])
    if best_combo is None or not math.isfinite(best_cost):
        return None
    chosen = {k: per_operator[i][best_combo[i]] for i, k in enumerate(keys)}
    return _solution(problem, keys, chosen, target_p, predecessors, "exhaustive")


def solve(
    problem: OptimizationProblem | Implementations,
    target: AccuracyTarget | Target,
    cfg: SolveConfig = SolveConfig(),
) -> Solution | None:
    """Solve one (query, target): exhaustive when there are few candidates, DP otherwise."""
    if not isinstance(problem, OptimizationProblem):
        problem = OptimizationProblem(implementations=problem)
    if isinstance(target, AccuracyTarget):
        target = (target.precision, target.recall, target.confidence)
    target = (float(target[0]), float(target[1]), float(target[2]))
    keys = problem.operator_keys()
    if not keys or any(not problem.implementations[k] for k in keys):
        return None
    predecessors = dependency_predecessors(len(keys), problem.dependencies)
    is_serial = all((not pset if i == 0 else (i - 1) in pset) for i, pset in enumerate(predecessors))
    total = math.prod(len(problem.implementations[key]) for key in keys)
    problem = replace(problem, dependencies=predecessors, keys=tuple(keys))
    if total > cfg.exhaustive_cap:
        dp = solve_budget_dp(problem, target, cfg) if is_serial else solve_dag_budget_dp(problem, target, cfg)
        return dp if dp is not None else structural_fallback_plan(problem, target)
    return solve_exhaustive(problem, target)
