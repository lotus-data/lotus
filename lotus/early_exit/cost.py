"""Cost of an early-exit point, per row.

``layer`` is the number of decoder layers run before the exit (``1 <= layer < num_layers``), so a
continued row still has ``num_layers - layer`` layers to run.
"""

from __future__ import annotations

from typing import Sequence


def prefix_cost(layers: Sequence[int], layer_seconds: Sequence[float], layer: int) -> float:
    """Seconds every row pays to reach ``layer``: the cumulative time ``capture`` measured for it."""
    return float(layer_seconds[list(layers).index(layer)])


def continuation_cost(a: float, b: float, batch_size: int, layer: int, num_layers: int) -> float:
    """Seconds a continued row pays after ``layer``: ``a / B + b * (N - L)``.

    A batch of ``B`` rows continued from ``layer`` costs ``a + B * b * (N - L)``; ``a`` and ``b``
    are the server's measured parameters (``status()["continuation_cost"]``).
    """
    return a / batch_size + b * (num_layers - layer)


def point_cost(prefix: float, continuation: float, uncertain_fraction: float) -> float:
    """Seconds per row of an exit point: the prefix for every row plus the continuation for the uncertain share."""
    return prefix + uncertain_fraction * continuation


def declared_point_cost(cost: float, layer: int, num_layers: int, uncertain_fraction: float) -> float:
    """Cost per row of an exit point when a full forward has the declared cost ``c``.

    An exited row costs ``c * L / N`` and a continued row costs ``c``.
    """
    return (1.0 - uncertain_fraction) * cost * layer / num_layers + uncertain_fraction * cost
