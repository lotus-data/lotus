"""The cost of one call to an operator: measured during calibration, or declared by the user."""

from __future__ import annotations

import time
from typing import Any, Callable, Mapping, TypeVar, Union

from lotus.ast.nodes import BaseNode

T = TypeVar("T")

#: ``"seconds"`` or ``"dollars"`` are measured during calibration. A mapping declares the cost of one
#: call to each model (``"lm"``, ``"helper_lm"``, ``"rm"``); a function declares it per operator.
CostMetric = Union[str, Mapping[str, float], Callable[[BaseNode, str], float]]

MEASURED = ("seconds", "dollars")


def validate(metric: CostMetric) -> None:
    if isinstance(metric, str) and metric not in MEASURED:
        raise ValueError(f"cost_metric must be one of {MEASURED}, a mapping or a function; got {metric!r}")


def is_declared(metric: CostMetric) -> bool:
    return not isinstance(metric, str)


def declared(metric: CostMetric, node: BaseNode, role: str | None) -> float:
    """The declared cost of one call of ``node`` to the model in ``role`` (no model: free)."""
    if role is None:
        return 0.0
    if callable(metric):
        return float(metric(node, role))
    assert not isinstance(metric, str)
    if role not in metric:
        if role == "rm":
            return 0.0  # embeddings are taken as free unless a cost is declared for them
        raise ValueError(f"cost_metric declares no cost for {role!r}")
    return float(metric[role])


def measure(
    metric: CostMetric, node: BaseNode, role: str | None, model: Any, calls: int, run: Callable[[], T]
) -> tuple[T, float]:
    """Run ``run`` and return its result with the cost of one of its ``calls``."""
    if is_declared(metric):
        return run(), declared(metric, node, role)
    if metric == "dollars":
        if role is None or role == "rm":
            return run(), 0.0  # embedding calls report no price
        before = model.stats.physical_usage.total_cost
        result = run()
        spent = model.stats.physical_usage.total_cost - before
        if calls and spent <= 0.0:
            raise ValueError(f"cost_metric='dollars' needs token prices, and {model.model!r} reported none")
        return result, spent / max(calls, 1)
    start = time.perf_counter()
    result = run()
    return result, (time.perf_counter() - start) / max(calls, 1)
