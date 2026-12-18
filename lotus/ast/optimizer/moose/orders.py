"""Legal-order helpers for operator reordering."""

from __future__ import annotations

from typing import Sequence


def predecessors_from_legal_orders(
    operator_ids: Sequence[str], legal_orders: Sequence[Sequence[str]]
) -> list[set[int]]:
    """Predecessor sets over ``operator_ids``: j precedes i in every legal order."""
    ids = list(operator_ids)
    orders = [list(o) for o in legal_orders if set(o) >= set(ids)]
    if not orders:
        return [set() if i == 0 else {i - 1} for i in range(len(ids))]
    preds: list[set[int]] = []
    for i, op in enumerate(ids):
        before = set(range(len(ids))) - {i}
        for order in orders:
            pos = {o: k for k, o in enumerate(order)}
            before &= {j for j in before if pos[ids[j]] < pos[op]}
        preds.append(before)
    return preds


def is_legal(order: Sequence[str], legal_orders: Sequence[Sequence[str]]) -> bool:
    if not legal_orders:
        return True
    return list(order) in [list(o) for o in legal_orders]


def legalize_order(candidate: Sequence[str], legal_orders: Sequence[Sequence[str]]) -> list[str]:
    """Return ``candidate`` if legal, else the legal order closest in pairwise disagreements."""
    candidate = list(candidate)
    if is_legal(candidate, legal_orders):
        return candidate
    pos = {o: k for k, o in enumerate(candidate)}

    def disagreements(order: Sequence[str]) -> int:
        order = [o for o in order if o in pos]
        return sum(1 for a in range(len(order)) for b in range(a + 1, len(order)) if pos[order[a]] > pos[order[b]])

    closest = min(legal_orders, key=disagreements)
    return list(closest)


def place_fixed_operators(
    ordered_filters: Sequence[str], all_ids: Sequence[str], legal_orders: Sequence[Sequence[str]]
) -> list[str]:
    """Insert non-filter operators after the filters, then make the order legal."""
    rest = [o for o in all_ids if o not in ordered_filters]
    return legalize_order(list(ordered_filters) + rest, legal_orders)
