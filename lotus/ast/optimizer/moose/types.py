"""Data types of the MOOSE solver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable

import numpy as np

Key = Hashable


@dataclass(frozen=True)
class AccuracyTarget:
    precision: float
    recall: float
    probability: float


@dataclass(frozen=True)
class OperatingPoint:
    """One cascade point of an operator: a proxy, its two thresholds and the oracle on the rest.

    A row is accepted at ``score >= pos_threshold``, otherwise rejected at
    ``score <= neg_threshold``, otherwise sent to the oracle. ``pi`` and ``rho`` are the certified
    precision and recall, ``b_pi`` and ``b_rho`` their ``-log``. ``r`` is the cost per input row
    and ``s`` the share of input rows the operator keeps.
    """

    pi: float
    rho: float
    r: float
    s: float
    b_pi: float
    b_rho: float
    neg_threshold: float
    pos_threshold: float
    #: The proxy the thresholds apply to, and its exit layer when it is an early exit.
    proxy_impl_id: str | None = None
    layer_candidate: int | None = None
    #: Share of input rows sent to the oracle.
    unsure_fraction: float = 0.0
    #: The oracle runs on every row; the thresholds are not used.
    pure_oracle: bool = False


@dataclass(frozen=True)
class ThresholdSweeps:
    """A sample's proxy scores in ascending order, aligned with its oracle labels.

    Rows with a NaN score are left out of ``sorted_scores`` and ``suffix_keep``: no threshold
    accepts or rejects them. ``sorted_row_positions`` lists every row, the NaN ones last.
    """

    sorted_scores: np.ndarray
    #: ``suffix_keep[i]`` counts the oracle positives among ``sorted_scores[i:]``.
    suffix_keep: np.ndarray
    sample_size: int
    total_oracle: int
    sorted_row_positions: np.ndarray


@dataclass(frozen=True)
class Allocation:
    """Per-stage certified targets, the chosen points, their cost, their order and the solver used."""

    targets: dict[Key, AccuracyTarget]
    cost: float
    plan: dict[Key, OperatingPoint]
    order: tuple[Key, ...]
    solver: str = ""


Menus = dict[Key, list[OperatingPoint]]
