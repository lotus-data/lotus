"""How precision and recall guarantees compose through each kind of operator.

A type is ``(precision, recall)``: lower bounds on a result relative to the result of running
every operator with the oracle. ``None`` means no bound can be derived. The rules follow the
accuracy type system of the MOOSE paper (T-Table, T-Sel, T-Extract, T-Prod, T-Proj, T-Union,
T-Minus), with three refinements:

* an operator run with the oracle on exact inputs is exact, whatever the operator is;
* a union that keeps duplicates is bounded by its weakest branch;
* a union that removes duplicates uses the bound that is tight for sets.
"""

from __future__ import annotations

from typing import Sequence

AccuracyType = tuple[float, float] | None

EXACT: AccuracyType = (1.0, 1.0)


def select(inp: AccuracyType, op: AccuracyType = EXACT) -> AccuracyType:
    """T-Sel and T-Extract: the input's bounds times the operator's own.

    With ``op`` left exact this is also T-Proj and every other row-local operator.
    """
    if inp is None or op is None:
        return None
    return inp[0] * op[0], inp[1] * op[1]


def product(left: AccuracyType, right: AccuracyType) -> AccuracyType:
    """T-Prod: pairs are correct exactly when both sides are, so the bounds multiply."""
    return select(left, right)


def union(branches: Sequence[AccuracyType], drop_duplicates: bool = False) -> AccuracyType:
    """T-Union.

    Keeping duplicates, the correct rows of the union are at least the sum of the branches'
    correct rows and sizes add, so each bound is at least the weakest branch's.

    Removing duplicates, correct rows of different branches may coincide while wrong rows do
    not, which gives ``1 / (sum(1 / b_i) - (k - 1))``. It assumes duplicate-free branches.
    """
    if not branches or any(b is None for b in branches):
        return None
    known = [b for b in branches if b is not None]
    if not drop_duplicates:
        return min(b[0] for b in known), min(b[1] for b in known)
    if any(b[0] <= 0.0 or b[1] <= 0.0 for b in known):
        return 0.0, 0.0
    spare = len(known) - 1
    return 1.0 / (sum(1.0 / b[0] for b in known) - spare), 1.0 / (sum(1.0 / b[1] for b in known) - spare)


def exact_inputs_only(inputs: Sequence[AccuracyType]) -> AccuracyType:
    """T-Minus, generalised to every operator that can amplify errors in its input.

    Exact inputs give an exact result; anything else gives no bound.
    """
    return EXACT if all(i == EXACT for i in inputs) else None


def sim_join(left: AccuracyType, right: AccuracyType) -> AccuracyType:
    """Each left row gets its K nearest right rows: the left bounds pass through unchanged,
    provided the right input is exact (otherwise the neighbours themselves change)."""
    return left if right == EXACT else None


def meets(result: AccuracyType, precision_target: float, recall_target: float) -> bool:
    tolerance = 1e-9
    return result is not None and result[0] >= precision_target - tolerance and result[1] >= recall_target - tolerance
