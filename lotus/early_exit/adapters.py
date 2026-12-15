"""Model adapters: the model-specific facts the early-exit engine needs from a served model."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

import torch


class ModelAdapter(ABC):
    """A causal LM, its tokenizer, its decoder layers and its prompt format."""

    def __init__(self, model_id: str, revision: str | None = None) -> None:
        self.model_id = model_id
        self.revision = revision
        self.model: Any = None
        self.tokenizer: Any = None

    @abstractmethod
    def load(self, device: str | torch.device, dtype: torch.dtype | None = None) -> None:
        """Set ``self.model`` (eval mode, on ``device``) and ``self.tokenizer`` (with a pad token)."""

    @property
    @abstractmethod
    def decoder(self) -> Any:
        """The module whose ``layers`` attribute is the ``nn.ModuleList`` of decoder layers.

        Its forward must run ``layers`` in order on the input embeddings, unchanged.
        """

    @property
    def hidden_size(self) -> int:
        return int(self.model.config.hidden_size)

    @abstractmethod
    def apply_chat_template(self, messages: list[dict[str, Any]]) -> str:
        """Prompt text of one row's chat messages, ending where the model's answer starts.

        A trailing assistant message is the start of the answer: its content follows the
        generation prompt and the model continues from there.
        """

    def answer_token_ids(self, answer_tokens: Sequence[str]) -> tuple[list[int], list[int]]:
        """Ids of the (positive, negative) answers.

        An answer counts with and without a leading space, whichever of the two is one token:
        after a prefix such as ``Answer:`` the model writes `` True``, at the start of a turn ``True``.
        """
        if isinstance(answer_tokens, str) or len(answer_tokens) != 2:
            raise ValueError("answer_tokens must be a (positive, negative) pair of strings")
        ids: list[list[int]] = []
        for token in answer_tokens:
            encoded = [self.tokenizer.encode(variant, add_special_tokens=False) for variant in (token, " " + token)]
            single = [int(variant[0]) for variant in encoded if len(variant) == 1]
            if not single:
                raise ValueError(f"answer token {token!r} is not a single token for {self.model_id}")
            ids.append(single)
        if set(ids[0]) & set(ids[1]):
            raise ValueError("the two answer tokens must differ")
        return ids[0], ids[1]


class Qwen3TextAdapter(ModelAdapter):
    """Qwen3 text models loaded with ``transformers``; thinking is disabled in the prompt."""

    def load(self, device: str | torch.device, dtype: torch.dtype | None = None) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = torch.device(device)
        if dtype is None:
            dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, revision=self.revision, torch_dtype=dtype)
        self.model.to(device).eval()

    @property
    def decoder(self) -> Any:
        return self.model.model

    def apply_chat_template(self, messages: list[dict[str, Any]]) -> str:
        if not isinstance(messages, list) or not messages:
            raise ValueError("each row must be a non-empty list of {'role', 'content'} messages")
        for message in messages:
            if not isinstance(message, dict) or not isinstance(message.get("role"), str):
                raise ValueError("each message must be a dict with a 'role' and a 'content'")
            if not isinstance(message.get("content"), str):
                raise ValueError("message content must be a string: this server serves text only, not images")
        prefix = ""
        if messages[-1]["role"] == "assistant":
            prefix, messages = messages[-1]["content"], messages[:-1]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return prompt + prefix
