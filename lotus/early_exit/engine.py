"""Early-exit serving engine: generation, capture, head training and exit-then-continue.

A layer number ``L`` is the count of decoder layers run before the exit, ``1 <= L < N`` for a
model of ``N`` layers. The head reads the last-token output of the ``L``-th layer
(``hidden_states[L]`` in ``transformers``' numbering) and a continued row runs the other ``N - L``.
"""

from __future__ import annotations

import functools
import hashlib
import math
import threading
import time
import uuid
from typing import Any, Callable, Sequence, TypeVar, cast

import torch
from torch import nn

from lotus.early_exit.adapters import ModelAdapter, Prompt
from lotus.early_exit.head import EarlyExitHead, HeadConfig, head_from_bytes, train_head

Chat = list[dict[str, Any]]
Method = TypeVar("Method", bound=Callable[..., Any])


class UnknownIdError(LookupError):
    """A capture id or head id this engine does not hold."""


class _StopForward(Exception):
    """Raised by the exit hook to end a forward at the exit layer."""


def _hidden(output: Any) -> torch.Tensor:
    """A decoder layer's hidden states: its output, or the first item when it returns a tuple."""
    return output[0] if isinstance(output, tuple) else output


def _log_odds(logits: torch.Tensor, answer_ids: tuple[list[int], list[int]]) -> list[float]:
    """Log of the positive answer's probability over the negative's, per row."""
    positive, negative = (torch.logsumexp(logits[:, ids], dim=-1) for ids in answer_ids)
    return (positive - negative).tolist()


def _serialized(method: Method) -> Method:
    """Run an engine method under the engine's lock: requests share one model, its hooks and its layer list."""

    @functools.wraps(method)
    def wrapper(self: EarlyExitEngine, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return method(self, *args, **kwargs)

    return cast(Method, wrapper)


class EarlyExitEngine:
    """Serves one loaded model. Methods return JSON-ready values, except head files, which are bytes."""

    def __init__(self, adapter: ModelAdapter, batch_size: int = 32) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.adapter = adapter
        self.model = adapter.model
        self.tokenizer = adapter.tokenizer
        self.batch_size = batch_size
        self.device: torch.device = next(self.model.parameters()).device
        self.num_layers = len(adapter.decoder.layers)
        self.hidden_size = adapter.hidden_size
        self._lock = threading.Lock()
        self._captures: dict[str, tuple[dict[int, torch.Tensor], torch.Tensor]] = {}
        self._heads: dict[str, tuple[int, EarlyExitHead]] = {}
        self._continuation: dict[str, float] | None = None

    def status(self) -> dict[str, Any]:
        memory = None
        if self.device.type == "cuda":
            memory = {
                "allocated": torch.cuda.memory_allocated(self.device),
                "peak": torch.cuda.max_memory_allocated(self.device),
                "total": torch.cuda.get_device_properties(self.device).total_memory,
            }
        return {
            "model": self.adapter.model_id,
            "revision": self.adapter.revision,
            "num_layers": self.num_layers,
            "hidden_size": self.hidden_size,
            "batch_size": self.batch_size,
            "device": str(self.device),
            "device_memory": memory,
            "continuation_cost": self._continuation,
        }

    @_serialized
    def tokenize(self, text: str) -> list[int]:
        """Token ids of ``text``, without special tokens."""
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        return [int(token) for token in self.tokenizer.encode(text, add_special_tokens=False)]

    @_serialized
    def generate(self, messages: Sequence[Chat], max_new_tokens: int = 512, top_logprobs: int = 0) -> dict[str, Any]:
        """Greedy generation: every step emits the model's most likely token, until an end-of-sequence token.

        Each generated token comes with its log-probability and the ``top_logprobs`` most likely tokens.
        """
        if not isinstance(max_new_tokens, int) or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        if not isinstance(top_logprobs, int) or top_logprobs < 0:
            raise ValueError("top_logprobs must be a non-negative integer")
        eos = self.model.generation_config.eos_token_id
        eos_ids = set() if eos is None else set(eos) if isinstance(eos, (list, tuple)) else {eos}
        decode = self.tokenizer.decode
        rows = []
        for batch in self._batches(self._encode(messages)):
            start = self._clock()
            inputs = self._pad(batch)
            mask, position = inputs["attention_mask"], inputs["position_ids"][:, -1:]
            finished = [False] * len(batch)
            steps = []
            with torch.no_grad():
                output = self.model(**inputs, use_cache=True, logits_to_keep=1)
                while True:
                    logprobs = torch.log_softmax(output.logits[:, -1, :].float(), dim=-1)
                    # Entry 0 of a step is the emitted token: the most likely one.
                    steps.append(logprobs.topk(min(max(top_logprobs, 1), logprobs.shape[-1])))
                    token = steps[-1].indices[:, :1]
                    finished = [done or emitted in eos_ids for done, emitted in zip(finished, token[:, 0].tolist())]
                    if len(steps) == max_new_tokens or all(finished):
                        break
                    mask = torch.cat([mask, torch.ones_like(token)], dim=1)
                    position = position + 1
                    output = self.model(
                        input_ids=token,
                        attention_mask=mask,
                        position_ids=position,
                        past_key_values=output.past_key_values,
                        use_cache=True,
                        logits_to_keep=1,
                    )
            seconds = (self._clock() - start) / len(batch)
            step_tokens = torch.stack([step.indices for step in steps], dim=1).tolist()
            step_logprobs = torch.stack([step.values for step in steps], dim=1).tolist()
            for k, prompt in enumerate(batch):
                generated = [tokens[0] for tokens in step_tokens[k]]
                end = next((j for j, token in enumerate(generated) if token in eos_ids), None)
                content = generated if end is None else generated[:end]
                rows.append(
                    {
                        "text": decode(content, skip_special_tokens=True),
                        "prompt_tokens": len(prompt),
                        "completion_tokens": len(content) if end is None else end + 1,
                        "seconds": seconds,
                        "logprobs": [
                            {
                                "token": decode([token]),
                                "logprob": step_logprobs[k][j][0],
                                "top_logprobs": [
                                    {"token": decode([alternative]), "logprob": logprob}
                                    for alternative, logprob in zip(step_tokens[k][j], step_logprobs[k][j])
                                ][:top_logprobs],
                            }
                            for j, token in enumerate(content)
                        ],
                    }
                )
        return {"rows": rows}

    @_serialized
    def capture(
        self, messages: Sequence[Chat], layers: Sequence[int], answer_tokens: Sequence[str] = ("True", "False")
    ) -> dict[str, Any]:
        """One full forward per batch: oracle log-odds per row and seconds per row to reach each layer.

        The last-token hidden states at ``layers`` stay here, in the model's dtype on the CPU,
        under the returned capture id until ``train_heads`` uses them. With no layers nothing is
        kept and the capture id is ``None``.
        """
        if not isinstance(layers, (list, tuple)):
            raise ValueError("layers must be a list of layer numbers")
        layers = [self._check_layer(layer) for layer in layers]
        if len(set(layers)) != len(layers):
            raise ValueError("layers must not repeat a layer")
        answer_ids = self.adapter.answer_token_ids(answer_tokens)
        prompts = self._encode(messages)
        features: dict[int, list[torch.Tensor]] = {layer: [] for layer in layers}
        reached = dict.fromkeys(layers, 0.0)
        full_seconds = 0.0
        log_odds: list[float] = []
        for batch in self._batches(prompts):
            # The clock starts before the inputs are built: with images, that runs the vision tower.
            start = self._clock()
            inputs = self._pad(batch)
            grabbed: dict[int, tuple[float, torch.Tensor]] = {}

            def grab(layer: int) -> Callable[..., None]:
                def hook(_module: nn.Module, _args: Any, output: Any) -> None:
                    grabbed[layer] = (self._clock(), _hidden(output)[:, -1, :].clone())

                return hook

            handles = [self._layers[layer - 1].register_forward_hook(grab(layer)) for layer in layers]
            try:
                logits = self._logits(**inputs)
                full_seconds += self._clock() - start
            finally:
                for handle in handles:
                    handle.remove()
            for layer in layers:
                reached[layer] += grabbed[layer][0] - start
                features[layer].append(grabbed[layer][1].cpu())
            log_odds.extend(_log_odds(logits, answer_ids))
        if self._continuation is None:
            self._continuation = self._probe(prompts[: self.batch_size])
        capture_id = None
        if layers:
            capture_id = uuid.uuid4().hex
            self._captures[capture_id] = (
                {layer: torch.cat(parts) for layer, parts in features.items()},
                torch.tensor(log_odds),
            )
        return {
            "capture_id": capture_id,
            "log_odds": log_odds,
            "layers": layers,
            "layer_seconds": [reached[layer] / len(prompts) for layer in layers],
            "full_seconds": full_seconds / len(prompts),
        }

    @_serialized
    def train_heads(
        self,
        capture_id: str,
        layers: Sequence[int],
        head_config: dict[str, Any] | None = None,
        groups: Sequence[Sequence[int]] | None = None,
    ) -> dict[str, Any]:
        """Train one head per layer on a capture, with label ``log-odds > 0``; the capture is freed afterwards.

        ``groups`` holds one list of ids per grouping, an id per captured row: rows that share an
        id are held out together (see ``train_head``). Every head is registered as if uploaded
        with ``load_head``.
        """
        try:
            config = HeadConfig(**(head_config or {}))
        except TypeError as error:
            raise ValueError(f"invalid head_config: {error}") from None
        if capture_id not in self._captures:
            raise UnknownIdError(f"unknown capture_id {capture_id!r}")
        features, log_odds = self._captures[capture_id]
        if not isinstance(layers, (list, tuple)) or not layers or any(layer not in features for layer in layers):
            raise ValueError(f"layers must be a non-empty subset of the captured layers {sorted(features)}")
        labels = (log_odds > 0).float()
        if groups is not None and any(len(ids) != len(labels) for ids in groups):
            raise ValueError("each grouping in groups must have one id per captured row")
        heads = []
        for layer in layers:
            trained = train_head(features[layer].to(self.device), labels, config, groups)
            head_bytes = trained.to_bytes()
            heads.append(
                {
                    "layer": layer,
                    "val_auc": trained.val_auc,
                    "passed": trained.passed,
                    "scores": trained.scores.tolist(),
                    "held_out": trained.held_out.tolist(),
                    "head_bytes": head_bytes,
                    "head_id": self._register(layer, head_bytes),
                }
            )
        del self._captures[capture_id]
        return {"heads": heads}

    @_serialized
    def load_head(self, layer: int, head_bytes: bytes) -> str:
        """Register a head file for ``layer``; the id is the SHA-256 of ``b"<layer>:"`` followed by the file."""
        return self._register(self._check_layer(layer), head_bytes)

    @_serialized
    def exit(
        self,
        messages: Sequence[Chat],
        layer: int,
        head_id: str,
        pos_threshold: float | None,
        neg_threshold: float | None,
        answer_tokens: Sequence[str] = ("True", "False"),
    ) -> dict[str, Any]:
        """Run ``layer`` layers, stop the rows the head is confident about and continue the rest.

        A row is accepted when its head score is ``>= pos_threshold``, else rejected when it is
        ``<= neg_threshold``, else it runs the remaining layers from its stored state and is decided
        by its log-odds. A threshold of ``None`` never fires: JSON cannot carry an infinity.
        """
        layer = self._check_layer(layer)
        pos_threshold = math.inf if pos_threshold is None else float(pos_threshold)
        neg_threshold = -math.inf if neg_threshold is None else float(neg_threshold)
        answer_ids = self.adapter.answer_token_ids(answer_tokens)
        if head_id not in self._heads:
            raise UnknownIdError(f"unknown head_id {head_id!r}; upload the head with load_head")
        head_layer, head = self._heads[head_id]
        if head_layer != layer:
            raise ValueError(f"head {head_id!r} was loaded for layer {head_layer}, not layer {layer}")
        prompts = self._encode(messages)
        n = len(prompts)
        decisions = [False] * n
        exited = [True] * n
        scores = [0.0] * n
        log_odds: list[float | None] = [None] * n
        pending: list[tuple[int, torch.Tensor]] = []

        def finish(rows: list[tuple[int, torch.Tensor]]) -> None:
            logits = self._continue(layer, [state for _, state in rows])
            for (i, _), value in zip(rows, _log_odds(logits, answer_ids)):
                log_odds[i], decisions[i] = value, value > 0

        start = self._clock()
        for first in range(0, n, self.batch_size):
            batch = prompts[first : first + self.batch_size]
            hidden = self._run_to(layer, self._pad(batch))
            with torch.no_grad():
                # Python floats hold the float32 scores exactly, so a score equal to a threshold compares equal.
                batch_scores = head.predict_proba(hidden[:, -1, :].float()).tolist()
            for k, score in enumerate(batch_scores):
                i = first + k
                scores[i] = score
                if score >= pos_threshold:
                    decisions[i] = True
                elif score <= neg_threshold:
                    decisions[i] = False
                else:
                    exited[i] = False
                    pending.append((i, hidden[k, hidden.shape[1] - len(batch[k]) :].clone()))
            del hidden  # only the continuing rows' states are kept
            while len(pending) >= self.batch_size:
                finish(pending[: self.batch_size])
                del pending[: self.batch_size]
        if pending:
            finish(pending)
        return {
            "decisions": decisions,
            "exited": exited,
            "scores": scores,
            "log_odds": log_odds,
            "seconds": self._clock() - start,
            "num_exited": sum(exited),
            "num_continued": n - sum(exited),
        }

    @property
    def _layers(self) -> Any:
        return self.adapter.decoder.layers

    def _check_layer(self, layer: Any) -> int:
        if isinstance(layer, bool) or not isinstance(layer, int) or not 1 <= layer < self.num_layers:
            raise ValueError(
                f"a layer is the number of decoder layers run before the exit, an integer in "
                f"[1, {self.num_layers - 1}] for this model; got {layer!r}"
            )
        return layer

    def _register(self, layer: int, head_bytes: bytes) -> str:
        head = head_from_bytes(head_bytes).head
        if head.input_dim != self.hidden_size:
            raise ValueError(
                f"the head reads {head.input_dim} features but the model's hidden size is {self.hidden_size}"
            )
        head_id = hashlib.sha256(b"%d:" % layer + head_bytes).hexdigest()
        self._heads[head_id] = (layer, head.to(self.device).eval())
        return head_id

    def _clock(self) -> float:
        """Host time once the device has finished its queued work."""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def _encode(self, messages: Sequence[Chat]) -> list[Prompt]:
        """Every row's prompt."""
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list holding one list of chat messages per row")
        return [self.adapter.encode(chat) for chat in messages]

    def _batches(self, prompts: list[Prompt]) -> list[list[Prompt]]:
        return [prompts[i : i + self.batch_size] for i in range(0, len(prompts), self.batch_size)]

    def _mask(self, lengths: Sequence[int]) -> dict[str, torch.Tensor]:
        """Attention mask and position ids of left-padded rows.

        Real tokens are numbered from 0 in every row, as ``generate`` numbers them, so a row's
        result does not depend on how much padding its batch gives it.
        """
        width = max(lengths)
        mask = torch.tensor([[0] * (width - length) + [1] * length for length in lengths], device=self.device)
        return {"attention_mask": mask, "position_ids": (mask.cumsum(-1) - 1).masked_fill(mask == 0, 1)}

    def _pad(self, batch: Sequence[Prompt]) -> dict[str, torch.Tensor]:
        """Left-padded model inputs of one batch of prompts: token ids, or embeddings if a row has images."""
        width = max(len(row) for row in batch)
        mask = self._mask([len(row) for row in batch])
        if any(row.vision is not None for row in batch):
            embeds = [self.adapter.embed(row) for row in batch]
            padded = [nn.functional.pad(row, (0, 0, width - len(row), 0)) for row in embeds]
            return {"inputs_embeds": torch.stack(padded), **mask}
        pad = self.tokenizer.pad_token_id
        ids = torch.tensor([[pad] * (width - len(row)) + row.ids for row in batch], device=self.device)
        return {"input_ids": ids, **mask}

    @torch.no_grad()
    def _logits(self, **inputs: torch.Tensor) -> torch.Tensor:
        """Last-position logits of one forward, in float32."""
        return self.model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()

    @torch.no_grad()
    def _run_to(self, layer: int, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Hidden states ``[rows, tokens, H]`` after ``layer`` decoder layers; the forward stops there."""
        grabbed = []

        def stop(_module: nn.Module, _args: Any, output: Any) -> None:
            grabbed.append(_hidden(output))
            raise _StopForward

        handle = self._layers[layer - 1].register_forward_hook(stop)
        try:
            self.model(**inputs, use_cache=False)
        except _StopForward:
            return grabbed[0]
        finally:
            handle.remove()
        raise RuntimeError("the forward finished without reaching the exit layer")

    def _continue(self, layer: int, states: Sequence[torch.Tensor]) -> torch.Tensor:
        """Last-position logits of rows resumed from their layer-``layer`` states ``[tokens, H]``.

        The states go in as the input embeddings of a decoder that holds only the remaining layers,
        so the first ``layer`` layers are not run again.
        """
        width = max(len(state) for state in states)
        embeds = torch.stack([nn.functional.pad(state, (0, 0, width - len(state), 0)) for state in states])
        decoder = self.adapter.decoder
        layers = decoder.layers
        decoder.layers = layers[layer:]
        try:
            return self._logits(inputs_embeds=embeds, **self._mask([len(state) for state in states]))
        finally:
            decoder.layers = layers

    def _probe(self, prompts: list[Prompt]) -> dict[str, float]:
        """Measure ``a`` and ``b`` of the continuation cost ``a + B * b * (N - L)`` seconds.

        Two timed continuations from the middle layer: the whole batch, then its longest row alone
        (the same padded length, so the two differ only in batch size).
        """
        layer = self.num_layers // 2
        remaining = self.num_layers - layer
        hidden = self._run_to(layer, self._pad(prompts))
        states = [hidden[k, hidden.shape[1] - len(row) :] for k, row in enumerate(prompts)]

        def seconds(batch: list[torch.Tensor]) -> float:
            start = self._clock()
            self._continue(layer, batch)
            return self._clock() - start

        batch_seconds, row_seconds = seconds(states), seconds([max(states, key=len)])
        if len(states) == 1:
            return {"a": 0.0, "b": row_seconds / remaining}
        b = max(batch_seconds - row_seconds, 0.0) / ((len(states) - 1) * remaining)
        return {"a": max(row_seconds - b * remaining, 0.0), "b": b}
