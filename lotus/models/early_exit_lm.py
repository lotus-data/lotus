"""Client of the early-exit server, and the proxy that exits from the model it serves.

Start the server with ``python -m lotus.early_exit.server --model <model>``.
"""

from __future__ import annotations

import base64
import math
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import httpx
from litellm.types.utils import ModelResponse
from tqdm import tqdm

from lotus.early_exit.head import HeadConfig
from lotus.models.lm import LM

Chat = list[dict[str, Any]]


class EarlyExitServerError(RuntimeError):
    """An error reported by the early-exit server."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"early-exit server ({status_code}): {message}")
        self.status_code = status_code


class EarlyExitLM(LM):
    """A model served by ``lotus.early_exit.server``.

    It answers every Lotus operator like any other ``LM``, by greedy generation. Used together
    with ``EarlyExitProxy`` as ``helper_lm``, a ``sem_filter`` cascade can stop a row at an
    intermediate layer, and a row that is not stopped continues from that layer.

    Args:
        model: The served model's name.
        api_base: Address of the server.
        timeout: Seconds to wait for one request. ``None`` waits as long as it takes.
        request_rows: Rows sent per request; the server batches them for the GPU itself.
        client: An ``httpx.Client`` to use in place of a new one.
        **kwargs: As for ``LM``. Generation is greedy, so ``temperature`` has no effect.
    """

    def __init__(
        self,
        model: str,
        api_base: str = "http://127.0.0.1:8000",
        timeout: float | None = None,
        request_rows: int = 1024,
        client: httpx.Client | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model=model, **kwargs)
        self.api_base = api_base.rstrip("/")
        self.request_rows = request_rows
        self._client = client or httpx.Client(base_url=self.api_base, timeout=timeout)
        self._status: dict[str, Any] | None = None

    # ------------------------------------------------------------------
    # The LM interface
    # ------------------------------------------------------------------

    def _process_uncached_messages(
        self,
        uncached_data: list[tuple[list[dict[str, str]], str]],
        all_kwargs: dict[str, Any],
        show_progress_bar: bool,
        progress_bar_desc: str,
    ) -> list[ModelResponse]:
        max_new_tokens = int(all_kwargs.get("max_completion_tokens") or self.max_tokens)
        top_logprobs = int(all_kwargs.get("top_logprobs") or 0) if all_kwargs.get("logprobs") else 0
        messages = [chat for chat, _ in uncached_data]
        responses: list[ModelResponse] = []
        with tqdm(total=len(messages), desc=progress_bar_desc, disable=not show_progress_bar) as progress:
            for chunk in self._chunks(messages):
                body = {"messages": chunk, "max_new_tokens": max_new_tokens, "top_logprobs": top_logprobs}
                for row in self._post("/generate", body)["rows"]:
                    responses.append(self._response(row, max_new_tokens))
                progress.update(len(chunk))
        return responses

    def is_reasoning_model(self) -> bool:
        """The server writes the answer directly: thinking is disabled in its prompt."""
        return False

    def _update_stats(self, response: ModelResponse, is_cached: bool = False) -> None:
        """Count the tokens of a response. A model served here has no price, so none is looked up."""
        if not hasattr(response, "usage"):
            return
        self._update_usage_stats(self.stats.virtual_usage, response, 0.0)
        self._check_usage_limit(self.stats.virtual_usage, self.virtual_usage_limit, "virtual")
        if not is_cached:
            self._update_usage_stats(self.stats.physical_usage, response, 0.0)
            self._check_usage_limit(self.stats.physical_usage, self.physical_usage_limit, "physical")

    def _response(self, row: dict[str, Any], max_new_tokens: int) -> ModelResponse:
        """One server row in the shape LiteLLM returns, so stats and log-probabilities work unchanged."""
        tokens = [
            {**token, "bytes": None, "top_logprobs": [{**top, "bytes": None} for top in token["top_logprobs"]]}
            for token in row["logprobs"]
        ]
        choice = {
            "index": 0,
            "finish_reason": "length" if len(tokens) >= max_new_tokens else "stop",
            "message": {"role": "assistant", "content": row["text"]},
            "logprobs": {"content": tokens},
        }
        usage = {
            "prompt_tokens": row["prompt_tokens"],
            "completion_tokens": row["completion_tokens"],
            "total_tokens": row["prompt_tokens"] + row["completion_tokens"],
        }
        return ModelResponse(model=self.model, choices=[choice], usage=usage)

    def encode_text(self, text: str) -> list[int]:
        return self._post("/tokenize", {"text": text})["tokens"]

    # ------------------------------------------------------------------
    # Early exit
    # ------------------------------------------------------------------

    def status(self, refresh: bool = False) -> dict[str, Any]:
        """The served model's name, depth, hidden size and batch size, and its continuation cost."""
        if self._status is None or refresh:
            self._status = self._request("GET", "/status")
        return self._status

    def capture(self, messages: Sequence[Chat], layers: Sequence[int], answer_tokens: Sequence[str]) -> dict[str, Any]:
        """One full forward per row: the model's log-odds for the answer, and the time to reach each layer.

        The hidden states at ``layers`` stay on the server under the returned ``capture_id``.
        """
        body = {"messages": list(messages), "layers": list(layers), "answer_tokens": list(answer_tokens)}
        return self._post("/capture", body)

    def train_heads(
        self,
        capture_id: str,
        layers: Sequence[int],
        config: HeadConfig,
        groups: Sequence[Sequence[int]] | None = None,
    ) -> list[dict[str, Any]]:
        """Train one exit head per layer on a capture. Each result carries its head file as bytes.

        ``groups`` holds one list of ids per grouping, an id per captured row: rows that share an
        id are held out together.
        """
        body: dict[str, Any] = {"capture_id": capture_id, "layers": list(layers), "head_config": asdict(config)}
        if groups is not None:
            body["groups"] = [[int(i) for i in ids] for ids in groups]
        heads = self._post("/train_heads", body)["heads"]
        for head in heads:
            head["head_bytes"] = base64.b64decode(head["head_bytes"])
        return heads

    def load_head(self, layer: int, head_bytes: bytes) -> str:
        """Upload a head file for ``layer`` and return the id the server gives it."""
        body = {"layer": layer, "head_bytes": base64.b64encode(head_bytes).decode("ascii")}
        return self._post("/load_head", body)["head_id"]

    def exit_filter(
        self,
        messages: Sequence[Chat],
        layer: int,
        head_path: str | Path,
        pos_threshold: float,
        neg_threshold: float,
        answer_tokens: Sequence[str],
        show_progress_bar: bool = True,
        progress_bar_desc: str = "Filtering with early exit",
    ) -> dict[str, list[Any]]:
        """Decide every row: stop at ``layer`` where the head is confident, otherwise run the whole model.

        Returns ``decisions``, ``exited`` and ``scores``, one entry per row.
        """
        head_id = self.load_head(layer, Path(head_path).read_bytes())
        result: dict[str, list[Any]] = {"decisions": [], "exited": [], "scores": []}
        with tqdm(total=len(messages), desc=progress_bar_desc, disable=not show_progress_bar) as progress:
            for chunk in self._chunks(list(messages)):
                body = {
                    "messages": chunk,
                    "layer": layer,
                    "head_id": head_id,
                    # JSON has no infinity: a threshold that never fires is sent as null.
                    "pos_threshold": pos_threshold if math.isfinite(pos_threshold) else None,
                    "neg_threshold": neg_threshold if math.isfinite(neg_threshold) else None,
                    "answer_tokens": list(answer_tokens),
                }
                out = self._post("/exit", body)
                for key in result:
                    result[key].extend(out[key])
                progress.update(len(chunk))
        return result

    # ------------------------------------------------------------------
    # Transport
    # ------------------------------------------------------------------

    def _chunks(self, rows: list[Any]) -> list[list[Any]]:
        return [rows[i : i + self.request_rows] for i in range(0, len(rows), self.request_rows)]

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", path, body)

    def _request(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        try:
            response = self._client.request(method, path, json=body)
        except httpx.TransportError as error:
            raise ConnectionError(
                f"Cannot reach the early-exit server at {self.api_base} ({error}). "
                f"Start it with: python -m lotus.early_exit.server --model {self.model}"
            ) from error
        if response.status_code >= 400:
            try:
                message = response.json()["error"]
            except Exception:
                message = response.text
            raise EarlyExitServerError(response.status_code, message)
        return response.json()


@dataclass
class EarlyExitProxy:
    """Use the first layers of ``lm`` as the proxy of a cascade: pass it as ``helper_lm``.

    A small head reads the hidden state of an intermediate layer and decides the rows it is sure
    about. The head and the layer are learned on a sample, like cascade thresholds.

    Args:
        lm: The model to exit from. It must also be ``lotus.settings.lm``.
        exit_layers: Candidate layers, each the number of layers run before the exit.
        exit_layer_stride: Without ``exit_layers``, every multiple of the stride below the depth.
        head: Search and training settings of the head.
        head_dir: Where trained heads are saved. A temporary directory by default.
    """

    lm: EarlyExitLM
    exit_layers: Sequence[int] | None = None
    exit_layer_stride: int = 4
    head: HeadConfig = field(default_factory=HeadConfig)
    head_dir: str | Path | None = None

    def candidate_layers(self) -> list[int]:
        depth = int(self.lm.status()["num_layers"])
        layers = list(self.exit_layers or range(self.exit_layer_stride, depth, self.exit_layer_stride))
        invalid = [layer for layer in layers if not 1 <= layer < depth]
        if invalid or not layers:
            raise ValueError(f"exit layers must lie in [1, {depth - 1}] for {self.lm.model}; got {layers}")
        return layers

    def save_head(self, head_id: str, head_bytes: bytes) -> str:
        """Write a head file and return its path."""
        if self.head_dir is None:
            self.head_dir = tempfile.mkdtemp(prefix="lotus_early_exit_")
        directory = Path(self.head_dir)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{head_id[:16]}.pt"
        path.write_bytes(head_bytes)
        return str(path)
