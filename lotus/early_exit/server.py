"""HTTP server for the early-exit engine.

    python -m lotus.early_exit.server --model Qwen/Qwen3-8B --port 8000 --device cuda:0

Every POST endpoint takes a JSON object whose fields are the arguments of the engine method of the
same name and returns that method's result as JSON. Head files travel base64-encoded.
"""

from __future__ import annotations

import argparse
import base64
import inspect
from typing import Any, Callable

import torch
from flask import Flask, jsonify, request
from flask.typing import ResponseReturnValue
from werkzeug.exceptions import HTTPException

from lotus.early_exit.adapters import LlavaNextAdapter, ModelAdapter, Qwen3TextAdapter, SmolVLMAdapter
from lotus.early_exit.engine import EarlyExitEngine, UnknownIdError


def _arguments(method: Callable[..., Any]) -> dict[str, Any]:
    """The request's JSON object, checked against the engine method's parameters."""
    body = request.get_json()
    if not isinstance(body, dict):
        raise ValueError("the request body must be a JSON object")
    try:
        inspect.signature(method).bind(**body)
    except TypeError as error:
        raise ValueError(f"{request.path}: {error}") from None
    return body


def create_app(engine: EarlyExitEngine) -> Flask:
    app = Flask(__name__)

    @app.errorhandler(Exception)
    def error(exc: Exception) -> ResponseReturnValue:
        if isinstance(exc, HTTPException):
            return jsonify(error=exc.description), exc.code or 500
        if isinstance(exc, UnknownIdError):
            return jsonify(error=str(exc)), 404
        if isinstance(exc, ValueError):
            return jsonify(error=str(exc)), 400
        app.logger.exception("request failed")
        return jsonify(error=f"{type(exc).__name__}: {exc}"), 500

    @app.get("/status")
    def status() -> ResponseReturnValue:
        return jsonify(engine.status())

    @app.post("/tokenize")
    def tokenize() -> ResponseReturnValue:
        return jsonify(tokens=engine.tokenize(**_arguments(engine.tokenize)))

    @app.post("/generate")
    def generate() -> ResponseReturnValue:
        return jsonify(engine.generate(**_arguments(engine.generate)))

    @app.post("/capture")
    def capture() -> ResponseReturnValue:
        return jsonify(engine.capture(**_arguments(engine.capture)))

    @app.post("/train_heads")
    def train_heads() -> ResponseReturnValue:
        result = engine.train_heads(**_arguments(engine.train_heads))
        for head in result["heads"]:
            head["head_bytes"] = base64.b64encode(head["head_bytes"]).decode("ascii")
        return jsonify(result)

    @app.post("/load_head")
    def load_head() -> ResponseReturnValue:
        body = _arguments(engine.load_head)
        if not isinstance(body["head_bytes"], str):
            raise ValueError("head_bytes must be the base64 text of a head file")
        body["head_bytes"] = base64.b64decode(body["head_bytes"], validate=True)
        return jsonify(head_id=engine.load_head(**body))

    @app.post("/exit")
    def exit_rows() -> ResponseReturnValue:
        return jsonify(engine.exit(**_arguments(engine.exit)))

    return app


#: The model families the server can load.
ADAPTERS: dict[str, type[ModelAdapter]] = {
    "qwen3": Qwen3TextAdapter,
    "llava-next": LlavaNextAdapter,
    "smolvlm": SmolVLMAdapter,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve a model for early-exit semantic filters.")
    parser.add_argument("--model", required=True, help="Hugging Face model id or local path")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--dtype",
        choices=["bfloat16", "float16", "float32"],
        default=None,
        help="default: bfloat16 on CUDA, float32 elsewhere",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--adapter",
        choices=sorted(ADAPTERS),
        default=None,
        help="default: llava-next or smolvlm if the model id names one, else qwen3",
    )
    args = parser.parse_args()

    name = args.adapter or next((name for name in ("llava-next", "smolvlm") if name in args.model.lower()), "qwen3")
    adapter = ADAPTERS[name](args.model, args.revision)
    adapter.load(args.device, None if args.dtype is None else getattr(torch, args.dtype))
    create_app(EarlyExitEngine(adapter, args.batch_size)).run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
