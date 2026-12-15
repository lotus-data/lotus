"""Tests for cascades with batch-independent scores and for MooseOptimizer.

Model calls are mocked through ``lotus.models.lm.batch_completion``: the oracle answers from a
truth function of the prompt and the helper returns a chosen positive probability.
"""

import math
from typing import Any, Callable
from unittest.mock import patch

import pandas as pd
import pytest
from litellm import ModelResponse

import lotus
from lotus.models import LM
from lotus.types import CascadeArgs, ProxyModel

ORACLE, HELPER = "gpt-4o", "gpt-4o-mini"


def _prompt_text(messages: list[dict[str, Any]]) -> str:
    content = messages[-1]["content"]
    return content if isinstance(content, str) else " ".join(str(part.get("text", "")) for part in content)


def fake_completion(truth: Callable[[str], bool], helper_prob: Callable[[str], float]):
    """A ``batch_completion`` stand-in. The helper says True when its probability is above 0.5."""

    def run(model: str, batch: list[list[dict[str, Any]]], **kwargs: Any) -> list[ModelResponse]:
        responses = []
        for messages in batch:
            text = _prompt_text(messages)
            prob = min(max(helper_prob(text), 1e-6), 1 - 1e-6) if model == HELPER else float(truth(text))
            answer = "True" if prob > 0.5 else "False"
            top = [
                {"token": "True", "logprob": math.log(max(prob, 1e-9)), "bytes": None},
                {"token": "False", "logprob": math.log(max(1 - prob, 1e-9)), "bytes": None},
            ]
            token = {"token": answer, "logprob": max(t["logprob"] for t in top), "bytes": None, "top_logprobs": top}
            responses.append(
                ModelResponse(
                    model=model,
                    choices=[
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": answer},
                            "logprobs": {"content": [token]},
                        }
                    ],
                    usage={"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
                )
            )
        return responses

    return run


@pytest.fixture
def models():
    lotus.settings.configure(lm=LM(model=ORACLE), helper_lm=LM(model=HELPER), enable_cache=False)
    yield
    lotus.settings.configure(helper_lm=None)


def test_filter_cascade_compares_raw_scores_when_calibration_is_off(models):
    probs = {"a": 0.75, "b": 0.8, "c": 0.85, "d": 0.9, "e": 0.95, "f": 0.99}
    df = pd.DataFrame({"text": [f"item-{k}" for k in probs]})

    def helper_prob(prompt: str) -> float:
        return next(p for k, p in probs.items() if f"item-{k}" in prompt)

    args = CascadeArgs(
        proxy_model=ProxyModel.HELPER_LM,
        filter_pos_cascade_threshold=0.7,
        filter_neg_cascade_threshold=0.3,
        calibrate_proxy_scores=False,
    )
    with patch("lotus.models.lm.batch_completion", side_effect=fake_completion(lambda _: False, helper_prob)):
        out, stats = df.sem_filter("{text} is good", cascade_args=args, return_stats=True)

    # Every raw probability is above 0.7, so the helper accepts all rows. Quantile calibration
    # would spread the same scores over [0, 1] and send the middle ones to the oracle.
    assert stats["filters_resolved_by_helper_model"] == len(df)
    assert stats["filters_resolved_by_large_model"] == 0
    assert len(out) == len(df)
