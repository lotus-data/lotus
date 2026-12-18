"""Learns exit heads on a sample: the routine shared by eager ``sem_filter`` and ``MooseOptimizer``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Sequence

import lotus

if TYPE_CHECKING:
    from lotus.models.early_exit_lm import EarlyExitProxy

Chat = list[dict[str, Any]]

#: Lotus's filter prompt asks for "Answer: <answer>", so the answer follows this prefix.
ANSWER_PREFIX = "Answer:"


@dataclass
class ExitLayer:
    """A candidate exit: the layer, its trained head and the head's score for each sample row."""

    layer: int
    head_path: str
    val_auc: float
    scores: list[float]
    #: False for a row the scoring head trained on; such a row must not certify a threshold.
    held_out: list[bool]
    #: Seconds per row to reach the layer, and per continued row to finish the forward.
    prefix_seconds: float
    continuation_seconds: float


@dataclass
class EarlyExitCalibration:
    #: The full model's answer for each sample row.
    labels: list[bool]
    #: Seconds per row of a full forward.
    oracle_seconds: float
    num_layers: int
    #: The layers whose head passed the AUC gate.
    layers: list[ExitLayer]


def with_answer_prefix(messages: Sequence[Chat], system_prompt: str | None) -> list[Chat]:
    """Add the start of the answer, so the next token is the decision.

    With a custom system prompt the answer format is the user's, and nothing is added.
    """
    if system_prompt:
        return [list(chat) for chat in messages]
    return [list(chat) + [{"role": "assistant", "content": ANSWER_PREFIX}] for chat in messages]


def calibrate_early_exit(
    proxy: "EarlyExitProxy",
    messages: Sequence[Chat],
    answer_tokens: Sequence[str],
    groups: Sequence[Sequence[int]] | None = None,
) -> EarlyExitCalibration:
    """One full forward over the sample, then one head per candidate layer.

    The forward gives the model's own answer, which is the label, and the hidden states the
    heads train on. Each row is scored by a head that did not train on it.

    ``groups`` holds one list of ids per grouping, an id per row. A row is then scored by a head
    that trained on no row sharing one of its ids. A join's pairs need this when the join will
    run on rows other than the sample's: a head that has seen a row in other pairs scores its
    pairs better than those of a new row.
    """
    lm = proxy.lm
    layers = proxy.candidate_layers()
    capture = lm.capture(messages, layers, answer_tokens)
    heads = lm.train_heads(capture["capture_id"], layers, proxy.head, groups)
    status = lm.status(refresh=True)
    depth, batch_size = int(status["num_layers"]), int(status["batch_size"])
    continuation = status["continuation_cost"] or {"a": 0.0, "b": capture["full_seconds"] / depth}

    kept = []
    for head, seconds in zip(heads, capture["layer_seconds"]):
        if not head["passed"]:
            lotus.logger.info(f"Early exit: layer {head['layer']} dropped (validation AUC {head['val_auc']:.3f})")
            continue
        kept.append(
            ExitLayer(
                layer=head["layer"],
                head_path=proxy.save_head(head["head_id"], head["head_bytes"]),
                val_auc=head["val_auc"],
                scores=head["scores"],
                held_out=head["held_out"],
                prefix_seconds=seconds,
                continuation_seconds=continuation["a"] / batch_size + continuation["b"] * (depth - head["layer"]),
            )
        )
    labels = [value > 0 for value in capture["log_odds"]]
    return EarlyExitCalibration(labels, capture["full_seconds"], depth, kept)
