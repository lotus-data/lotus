import itertools
import math

import numpy as np
import pytest

from lotus.ast.optimizer.moose import accuracy, solver
from lotus.ast.optimizer.moose.groups import Groups, Step, solve_groups
from lotus.ast.optimizer.moose.types import OperatingPoint

C_PROXY, C_ORACLE = 0.15, 1.0


def sample(seed, n=300):
    """Proxy scores and oracle labels of one operator; the rounded scores have ties."""
    rng = np.random.default_rng(seed)
    labels = rng.random(n) < 0.5
    scores = np.where(labels, rng.normal(1.5, 1.0, n), rng.normal(-1.5, 1.0, n)).round(1)
    return scores, labels


def menu(seed, operators, **kwargs):
    confidence = 1.0 - 0.05 / operators
    sweeps = solver.build_threshold_sweeps(*sample(seed))
    return solver.operating_point_menu(sweeps, C_PROXY, C_ORACLE, confidence, confidence, **kwargs)


def exact_point(r, s):
    """An operator without a proxy: ``r`` per input row, keeping a share ``s`` of the rows."""
    return solver.fixed_stage_operating_point(r, np.arange(100) < 100 * s)


def test_menu_points_match_the_sample_under_the_cascade_rule():
    scores, labels = sample(seed=0)
    scores[:10] = np.nan  # neither accepted nor rejected: these rows go to the oracle
    points = solver.operating_point_menu(solver.build_threshold_sweeps(scores, labels), C_PROXY, C_ORACLE, 0.95, 0.95)

    assert sum(p.pure_oracle for p in points) == 1
    cascades = [p for p in points if not p.pure_oracle]
    assert len(cascades) > 10
    for p in cascades:
        assert p.neg_threshold < p.pos_threshold
        accepted = scores >= p.pos_threshold
        rejected = ~accepted & (scores <= p.neg_threshold)
        escalated = ~accepted & ~rejected
        precision = labels[accepted].mean() if accepted.any() else 1.0
        recall = labels[~rejected].sum() / labels.sum()
        assert p.pi <= precision
        assert p.rho <= recall
        assert p.r == pytest.approx(C_PROXY + C_ORACLE * escalated.mean())
        assert p.s == pytest.approx((accepted.sum() + labels[escalated].sum()) / len(scores))


def test_budget_dp_agrees_with_exhaustive_search_on_three_operators():
    menus = {f"op{i}": menu(seed=10 + i, operators=3, max_axis=16) for i in range(3)}
    problem = solver.DiscreteProblem(menus=menus)
    for target in [(0.7, 0.7, 0.95), (0.8, 0.8, 0.95)]:
        exhaustive = solver.solve_exhaustive(problem, target)
        assert not all(p.pure_oracle for p in exhaustive.plan.values())
        assert solver.solve_budget_dp(problem, target).cost == pytest.approx(exhaustive.cost, abs=1e-9)
        assert solver.solve_dag_budget_dp(problem, target).cost == pytest.approx(exhaustive.cost, abs=1e-9)


def test_cheap_selective_filter_is_ordered_first():
    menus = {"costly": [exact_point(r=1.0, s=0.9)], "cheap": [exact_point(r=0.1, s=0.1)]}
    plan = solver.solve(solver.DiscreteProblem(menus=menus, dependencies=[set(), set()]), (0.9, 0.9, 0.95))

    assert plan.order == ("cheap", "costly")
    assert plan.cost == pytest.approx(0.1 + 0.1 * 1.0)


def test_operator_never_precedes_the_operator_it_depends_on():
    # "filter" reads what "map" writes; left free, it would run first.
    menus = {"map": [exact_point(1.0, 1.0)], "filter": [exact_point(0.01, 0.1)], "other": [exact_point(0.5, 0.5)]}
    free = solver.DiscreteProblem(menus=menus, dependencies=[set(), set(), set()])
    bound = solver.DiscreteProblem(menus=menus, dependencies=[set(), {0}, set()])
    for exhaustive_cap in (5_000_000, 0):  # exhaustive search, then the DAG budget DP
        cfg = solver.SolveConfig(exhaustive_cap=exhaustive_cap)
        assert solver.solve(free, (0.9, 0.9, 0.95), cfg).order == ("filter", "other", "map")
        assert solver.solve(bound, (0.9, 0.9, 0.95), cfg).order == ("other", "map", "filter")


def test_unreachable_target_returns_no_plan():
    menus = {f"op{i}": menu(seed=20 + i, operators=2, include_pure_oracle=False) for i in range(2)}

    assert solver.solve(menus, (0.6, 0.6, 0.95)) is not None
    for exhaustive_cap in (5_000_000, 0):
        assert solver.solve(menus, (0.999, 0.999, 0.95), solver.SolveConfig(exhaustive_cap=exhaustive_cap)) is None


# Allocations of the MOOSE reference solver (reasondb.optimizers.accuracy.dp_core) on the problems
# ``reference_menus`` builds. Its thresholds follow a different comparison rule and are not compared.
# Per problem: seed, (c_proxy, c_oracle, positive rate, proxies) per operator, score decimals,
# dependencies, (precision, recall) target, exhaustive cap, expected allocation.
REFERENCE = [
    (
        11,
        [(0.1, 1.0, 0.5, 1), (0.2, 2.0, 0.3, 1), (0.05, 0.5, 0.7, 1)],
        3,
        None,
        (0.8, 0.8),
        0,
        {
            "order": ("op0", "op1", "op2"),
            "proxy": ("proxy0", "proxy0", "proxy0"),
            "pi": (0.8764747728141226, 0.9376290701332346, 1.0),
            "rho": (0.9452931217959611, 0.9187800466108148, 0.9689719024248338),
            "cost": 0.3703536111111111,
        },
    ),
    (
        23,
        [(0.3, 1.0, 0.6, 1), (0.1, 1.5, 0.2, 2), (0.05, 2.0, 0.4, 1)],
        1,
        [set(), set(), set()],
        (0.75, 0.85),
        5_000_000,
        {
            "order": ("op1", "op2", "op0"),
            "proxy": (None, "proxy1", "proxy0"),
            "pi": (1.0, 0.8074620991413469, 0.9464412074725869),
            "rho": (1.0, 0.8951779078887485, 0.9579975013997487),
            "cost": 0.26875000000000004,
        },
    ),
    (
        37,
        [(0.2, 1.0, 0.5, 1), (0.1, 3.0, 0.3, 2), (0.02, 0.4, 0.8, 1), (0.1, 1.0, 0.25, 1)],
        2,
        [set(), set(), {0}, {1}],
        (0.7, 0.75),
        0,
        {
            "order": ("op1", "op3", "op0", "op2"),
            "proxy": ("proxy0", "proxy0", "proxy0", "proxy0"),
            "pi": (0.9636720755911078, 0.8263373618111142, 0.9707603446254826, 0.9248363991511376),
            "rho": (0.9678227173353384, 0.8901702792727991, 0.9636112680720207, 0.9071705998302235),
            "cost": 0.18216378055555554,
        },
    ),
]


def reference_menus(seed, operators, decimals):
    rng = np.random.default_rng(seed)
    confidence = 1.0 - 0.05 / len(operators)
    menus = {}
    for i, (c_proxy, c_oracle, positive_rate, proxies) in enumerate(operators):
        labels = rng.random(600) < positive_rate
        points = []
        for q in range(proxies):
            scores = np.where(labels, rng.normal(2.0, 1.0, 600), rng.normal(-2.0, 1.0, 600)).round(decimals)
            points += solver.operating_point_menu(
                solver.build_threshold_sweeps(scores, labels),
                c_proxy,
                c_oracle,
                confidence,
                confidence,
                max_axis=12,
                proxy_impl_id=f"proxy{q}",
                family_size=proxies,
                include_pure_oracle=False,
            )
        points.append(solver.fixed_stage_operating_point(c_oracle, labels))
        menus[f"op{i}"] = solver.pareto_filter(points)
    return menus


@pytest.mark.parametrize("seed, operators, decimals, dependencies, target, exhaustive_cap, expected", REFERENCE)
def test_allocation_matches_the_moose_reference(
    seed, operators, decimals, dependencies, target, exhaustive_cap, expected
):
    menus = reference_menus(seed, operators, decimals)
    problem = solver.DiscreteProblem(menus=menus, dependencies=dependencies)
    plan = solver.solve(problem, (*target, 0.95), solver.SolveConfig(exhaustive_cap=exhaustive_cap))

    assert plan.order == expected["order"]
    assert tuple(None if plan.plan[k].pure_oracle else plan.plan[k].proxy_impl_id for k in menus) == expected["proxy"]
    assert tuple(plan.plan[k].pi for k in menus) == pytest.approx(expected["pi"], rel=1e-9)
    assert tuple(plan.plan[k].rho for k in menus) == pytest.approx(expected["rho"], rel=1e-9)
    assert plan.cost == pytest.approx(expected["cost"], rel=1e-9)


def cascade_point(bound, r):
    return OperatingPoint(bound, bound, r, 1.0, -math.log(bound), -math.log(bound), 0.2, 0.8, proxy_impl_id="proxy")


def test_two_table_search_agrees_with_brute_force():
    # A filter on each of two tables and the join between them. The target leaves room for two
    # of the three cascades.
    after = frozenset()
    steps = [
        Step(frozenset([0]), 0.5, after),
        Step(frozenset([1]), 0.2, after),
        Step(frozenset([0, 1]), 0.05, after, left=frozenset([0]), right=frozenset([1])),
    ]
    groups = Groups([1000.0, 50.0], steps)
    menus = [
        [exact_point(1.0, 0.5), cascade_point(0.96, 0.2)],
        [exact_point(1.0, 0.2), cascade_point(0.96, 0.2)],
        [exact_point(1.0, 0.05), cascade_point(0.97, 0.1)],
    ]
    target = (0.9, 0.9)

    def side_cost(operator, point):
        """The join's cascade embeds every row of both inputs."""
        return 0.01 if operator == 2 and not point.pure_oracle else 0.0

    brute = math.inf
    for order in itertools.permutations(range(3)):
        for points in itertools.product(*menus):
            if math.prod(p.pi for p in points) >= target[0]:
                brute = min(brute, groups.cost(order, points, side_cost))

    cost, order, points = solve_groups(groups, menus, side_cost, target)
    assert cost == pytest.approx(brute)
    # Both filters run on their own table before the join, which keeps its cascade.
    assert order[-1] == 2
    assert [p.pure_oracle for p in points] == [False, True, False]


@pytest.mark.parametrize(
    "derived, expected",
    [
        (accuracy.select((0.9, 0.8), (0.9, 0.5)), (0.81, 0.4)),
        (accuracy.product((0.9, 0.8), (1.0, 0.5)), (0.9, 0.4)),
        # A union that keeps duplicates is as good as its weakest branch.
        (accuracy.union([(0.9, 0.8), (0.8, 1.0)]), (0.8, 0.8)),
        # Removing duplicates: 1 / (1/0.9 + 1/0.8 - 1) and 1 / (1/0.8 + 1/1 - 1).
        (accuracy.union([(0.9, 0.8), (0.8, 1.0)], drop_duplicates=True), (0.72 / 0.98, 0.8)),
        (accuracy.union([accuracy.EXACT, accuracy.EXACT], drop_duplicates=True), (1.0, 1.0)),
        (accuracy.sim_join((0.9, 0.8), accuracy.EXACT), (0.9, 0.8)),
        (accuracy.sim_join((0.9, 0.8), (0.9, 1.0)), None),
        (accuracy.exact_inputs_only([accuracy.EXACT]), (1.0, 1.0)),
        (accuracy.exact_inputs_only([(0.9, 1.0)]), None),
    ],
)
def test_composition_rules(derived, expected):
    assert derived == pytest.approx(expected)
