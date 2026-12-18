"""Model adapters: the model-specific facts the early-exit engine needs from a served model."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Sequence

import torch


@dataclass
class Prompt:
    """One row's prompt: its token ids and, if it has images, what the model's processor made of them."""

    ids: list[int]
    vision: dict[str, torch.Tensor] | None = None

    def __len__(self) -> int:
        return len(self.ids)


class _Embedded(Exception):
    """Raised to end a forward once the decoder's input embeddings are known."""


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

    def encode(self, messages: list[dict[str, Any]]) -> Prompt:
        """The prompt of one row's chat messages."""
        return Prompt(self.tokenizer.encode(self.apply_chat_template(messages), add_special_tokens=False))

    @torch.no_grad()
    def embed(self, prompt: Prompt) -> torch.Tensor:
        """The decoder's input embeddings ``[tokens, H]`` for a prompt, image features in place."""
        device = next(self.model.parameters()).device
        ids = torch.tensor([prompt.ids], device=device)
        if prompt.vision is None:
            return self.model.get_input_embeddings()(ids)[0]
        vision = {
            name: value.to(device, dtype=self.model.dtype) if value.is_floating_point() else value.to(device)
            for name, value in prompt.vision.items()
        }
        grabbed: list[torch.Tensor] = []

        def grab(_module: Any, _args: Any, kwargs: dict[str, Any]) -> None:
            grabbed.append(kwargs["inputs_embeds"])
            raise _Embedded

        # The model's own forward places the image features; it is stopped before the decoder runs.
        handle = self.decoder.register_forward_pre_hook(grab, with_kwargs=True)
        try:
            self.model(input_ids=ids, attention_mask=torch.ones_like(ids), **vision)
        except _Embedded:
            pass
        finally:
            handle.remove()
        return grabbed[0][0]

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
                raise ValueError("message content must be a string: this model reads text only, not images")
        prefix = ""
        if messages[-1]["role"] == "assistant":
            prefix, messages = messages[-1]["content"], messages[:-1]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return prompt + prefix


class VisionTextAdapter(ModelAdapter):
    """An image-text model loaded with ``transformers`` and prompted through its processor.

    A row's images go through the vision tower once. The early exit is in the text decoder,
    which reads the image features as part of its input.
    """

    processor: Any = None

    def load(self, device: str | torch.device, dtype: torch.dtype | None = None) -> None:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        device = torch.device(device)
        if dtype is None:
            dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        try:
            self.processor = AutoProcessor.from_pretrained(self.model_id, revision=self.revision)
        except ImportError as error:
            raise ImportError(
                f"the processor of {self.model_id} needs a package that is not installed ({error}). "
                "Image models usually need torchvision, and SmolVLM also num2words."
            ) from error
        self.tokenizer = self.processor.tokenizer
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_id, revision=self.revision, torch_dtype=dtype
        )
        self.model.to(device).eval()

    @property
    def hidden_size(self) -> int:
        return int(self.model.config.text_config.hidden_size)

    def _render(self, messages: list[dict[str, Any]]) -> tuple[str, list[Any]]:
        """The prompt text, with the template's placeholder for each image, and the images."""
        from lotus.utils import fetch_image

        if not isinstance(messages, list) or not messages:
            raise ValueError("each row must be a non-empty list of {'role', 'content'} messages")
        prefix = ""
        if messages[-1].get("role") == "assistant" and isinstance(messages[-1].get("content"), str):
            prefix, messages = messages[-1]["content"], messages[:-1]
        chat, images = [], []
        for message in messages:
            if not isinstance(message, dict) or not isinstance(message.get("role"), str):
                raise ValueError("each message must be a dict with a 'role' and a 'content'")
            content = message.get("content")
            parts: Any = [{"type": "text", "text": content}] if isinstance(content, str) else content
            if not isinstance(parts, list):
                raise ValueError("message content must be a string or a list of text and image_url parts")
            rendered = []
            for part in parts:
                if part.get("type") == "text":
                    rendered.append({"type": "text", "text": part["text"]})
                elif part.get("type") == "image_url":
                    image = fetch_image(part["image_url"]["url"], "Image")
                    images.append(image.convert("RGB"))  # type: ignore[union-attr]
                    rendered.append({"type": "image"})
                else:
                    raise ValueError(f"unsupported content part {part.get('type')!r}: use text or image_url")
            chat.append({"role": message["role"], "content": rendered})
        return self.processor.apply_chat_template(chat, add_generation_prompt=True) + prefix, images

    def apply_chat_template(self, messages: list[dict[str, Any]]) -> str:
        return self._render(messages)[0]

    def encode(self, messages: list[dict[str, Any]]) -> Prompt:
        text, images = self._render(messages)
        batch = self.processor(text=[text], images=images or None, return_tensors="pt")
        ids = batch["input_ids"][0].tolist()
        if not images:
            return Prompt(ids)
        return Prompt(
            ids, {name: value for name, value in batch.items() if name not in ("input_ids", "attention_mask")}
        )


class LlavaNextAdapter(VisionTextAdapter):
    """LLaVA-NeXT models, such as ``llava-hf/llama3-llava-next-8b-hf``."""

    @property
    def decoder(self) -> Any:
        return self.model.model.language_model


class SmolVLMAdapter(VisionTextAdapter):
    """SmolVLM models, such as ``HuggingFaceTB/SmolVLM2-2.2B-Instruct``."""

    @property
    def decoder(self) -> Any:
        return self.model.model.text_model
