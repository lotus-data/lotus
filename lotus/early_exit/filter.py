"""``sem_filter`` with ``ProxyModel.EARLY_EXIT``: learn what is missing on a sample, then filter."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

import lotus
from lotus.early_exit.calibrate import Chat, calibrate_early_exit, with_answer_prefix
from lotus.sem_ops.cascade_utils import learn_cascade_thresholds
from lotus.types import CascadeArgs, ProxyModel, ReasoningStrategy


def check_early_exit_settings(strategy: ReasoningStrategy | None = None) -> Any:
    """The configured ``EarlyExitProxy``, after checking it exits from ``lotus.settings.lm``."""
    from lotus.models.early_exit_lm import EarlyExitLM, EarlyExitProxy

    lm, proxy = lotus.settings.lm, lotus.settings.helper_lm
    if not isinstance(lm, EarlyExitLM):
        raise ValueError(
            "ProxyModel.EARLY_EXIT needs lotus.settings.lm to be an EarlyExitLM, "
            "a model served by `python -m lotus.early_exit.server`."
        )
    if not isinstance(proxy, EarlyExitProxy) or proxy.lm is not lm:
        raise ValueError(
            "ProxyModel.EARLY_EXIT needs lotus.settings.helper_lm to be EarlyExitProxy(lotus.settings.lm)."
        )
    if strategy in (ReasoningStrategy.COT, ReasoningStrategy.ZS_COT):
        raise ValueError("Early exit decides on the answer token, so it does not support chain-of-thought.")
    return proxy


def _learn_thresholds(
    scores: Sequence[float], labels: Sequence[bool], held_out: Sequence[bool], cascade_args: CascadeArgs
) -> tuple[float, float]:
    rows = [i for i, usable in enumerate(held_out) if usable]
    (pos, neg), _ = learn_cascade_thresholds(
        proxy_scores=[scores[i] for i in rows],
        oracle_outputs=[labels[i] for i in rows],
        sample_correction_factors=np.ones(len(rows)),
        cascade_args=cascade_args,
    )
    return float(pos), float(neg)


def early_exit_filter(
    messages: Sequence[Chat],
    cascade_args: CascadeArgs,
    output_tokens: tuple[str, str],
    system_prompt: str | None = None,
    strategy: ReasoningStrategy | None = None,
) -> tuple[list[bool], dict[str, Any]]:
    """Decide every row with an early-exit cascade.

    Without thresholds in ``cascade_args``, they are learned on a uniform sample of the rows,
    after the exit layer and its head if those are missing too. Sample rows keep the full
    model's answer. With thresholds but no layer, the full model decides every row.

    Returns the decisions and the stats, whose ``cascade_args`` holds everything learned.
    """
    proxy = check_early_exit_settings(strategy)
    lm = proxy.lm
    messages = with_answer_prefix(messages, system_prompt)
    total = len(messages)
    layer, head_path = cascade_args.early_exit_layer, cascade_args.early_exit_head
    pos, neg = cascade_args.filter_pos_cascade_threshold, cascade_args.filter_neg_cascade_threshold
    if (layer is None) != (head_path is None):
        raise ValueError("early_exit_layer and early_exit_head must be set together.")

    decisions: list[bool | None] = [None] * total
    exited = 0
    if pos is None or neg is None:
        rng = np.random.default_rng(cascade_args.cascade_IS_random_seed)
        size = min(total, max(1, math.ceil(cascade_args.sampling_percentage * total)))
        sample = sorted(rng.choice(total, size=size, replace=False).tolist())
        sample_messages = [messages[i] for i in sample]

        if layer is not None and head_path is not None:
            # The head is given: score the sample with it, every row continuing to the full model.
            out = lm.exit_filter(
                sample_messages, layer, head_path, math.inf, -math.inf, output_tokens, progress_bar_desc="Sampling"
            )
            labels = out["decisions"]
            pos, neg = _learn_thresholds(out["scores"], labels, [True] * size, cascade_args)
        else:
            calibration = calibrate_early_exit(proxy, sample_messages, output_tokens)
            labels = calibration.labels
            # Each layer is a separate attempt at the same guarantee.
            per_layer = cascade_args.model_copy(
                update={"failure_probability": cascade_args.failure_probability / max(len(calibration.layers), 1)}
            )
            best_cost = calibration.oracle_seconds
            for candidate in calibration.layers:
                thresholds = _learn_thresholds(candidate.scores, labels, candidate.held_out, per_layer)
                uncertain = float(np.mean([thresholds[1] < score < thresholds[0] for score in candidate.scores]))
                cost = candidate.prefix_seconds + uncertain * candidate.continuation_seconds
                if cost < best_cost:
                    best_cost, layer, head_path, (pos, neg) = cost, candidate.layer, candidate.head_path, thresholds
            if layer is None:
                lotus.logger.info("Early exit: no layer is cheaper than the full model; every row runs the full model.")
        for i, label in zip(sample, labels):
            decisions[i] = bool(label)

    remaining = [i for i, decision in enumerate(decisions) if decision is None]
    rest = [messages[i] for i in remaining]
    answers: list[bool] = []
    if rest and layer is not None and head_path is not None and pos is not None and neg is not None:
        out = lm.exit_filter(rest, layer, head_path, pos, neg, output_tokens)
        answers, exited = out["decisions"], sum(out["exited"])
    elif rest:
        # No exit layer: the full model decides, read at the same position as on the sample.
        answers = [value > 0 for value in lm.capture(rest, [], output_tokens)["log_odds"]]
    for i, answer in zip(remaining, answers):
        decisions[i] = bool(answer)

    learned = cascade_args.model_copy(deep=True)
    learned.proxy_model = ProxyModel.EARLY_EXIT
    learned.early_exit_layer, learned.early_exit_head = layer, head_path
    # Without a layer nothing can exit: the thresholds are recorded as never firing.
    learned.filter_pos_cascade_threshold = pos if layer is not None else math.inf
    learned.filter_neg_cascade_threshold = neg if layer is not None else -math.inf
    stats = {
        "cascade_args": learned,
        "early_exit_layer": layer,
        "num_routed_to_helper_model": exited,
        "filters_resolved_by_helper_model": exited,
        "filters_resolved_by_large_model": total - exited,
    }
    return [bool(decision) for decision in decisions], stats
