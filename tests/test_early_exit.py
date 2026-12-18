"""Early-exit engine and server on a toy model: a random 4-layer Qwen3 with a byte-level tokenizer, on the CPU."""

import math
import os
from pathlib import Path
from unittest.mock import patch

import httpx
import pandas as pd
import pytest
import torch

import lotus
from lotus.early_exit.adapters import LlavaNextAdapter, Prompt, Qwen3TextAdapter, SmolVLMAdapter
from lotus.early_exit.engine import EarlyExitEngine, UnknownIdError
from lotus.early_exit.head import (
    EarlyExitHead,
    HeadConfig,
    SavedHead,
    head_from_bytes,
    load_head,
    roc_auc,
    train_head,
)
from lotus.models import LM, EarlyExitLM, EarlyExitProxy
from lotus.types import CascadeArgs, ProxyModel

# The toy model needs one thread, and on macOS a threaded PyTorch crashes after FAISS has run.
torch.set_num_threads(1)

pytest.importorskip("flask")

ENABLE_LOCAL_TESTS = os.getenv("ENABLE_LOCAL_TESTS", "false").lower() == "true"

BYTE_OFFSET = 8
HIDDEN_SIZE = 32
NUM_LAYERS = 4
# One-byte answers are single tokens for the toy tokenizer; the random model answers "A" on half of TEXTS.
ANSWER_TOKENS = ["A", "C"]
TEXTS = [f"row {i} " + "word " * (i % 7) for i in range(40)]
FAST_HEAD = {"layer1": [16], "layer2": [32], "epochs": 20}


class ToyTokenizer:
    """Byte-level tokenizer with a Qwen-shaped chat template; the token id of byte ``b`` is ``b + 8``."""

    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        assert not tokenize and add_generation_prompt and not enable_thinking
        turns = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return turns + "<|im_start|>assistant\n"

    def encode(self, text, add_special_tokens=False):
        return [byte + BYTE_OFFSET for byte in text.encode("utf-8")]

    def decode(self, ids, skip_special_tokens=False):
        return bytes(i - BYTE_OFFSET for i in ids if i >= BYTE_OFFSET).decode("utf-8", errors="replace")


class ToyAdapter(Qwen3TextAdapter):
    def load(self, device="cpu", dtype=None):
        from transformers import Qwen3Config, Qwen3ForCausalLM

        torch.manual_seed(0)
        config = Qwen3Config(
            vocab_size=256 + BYTE_OFFSET,
            hidden_size=HIDDEN_SIZE,
            intermediate_size=64,
            num_hidden_layers=NUM_LAYERS,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=512,
            pad_token_id=0,
            initializer_range=0.5,  # large enough that every layer changes the answer
        )
        self.model = Qwen3ForCausalLM(config).to(device).eval()
        self.tokenizer = ToyTokenizer()


@pytest.fixture(scope="module")
def adapter():
    adapter = ToyAdapter("toy/qwen3")
    adapter.load()
    return adapter


def chats(texts):
    return [[{"role": "system", "content": "Decide."}, {"role": "user", "content": text}] for text in texts]


def first_feature_head(hidden_size=HIDDEN_SIZE):
    """A hand-made head whose logit is the first feature: ``relu(x0) - relu(-x0)``."""
    head = EarlyExitHead(hidden_size, (2, 2))
    with torch.no_grad():
        for parameter in head.parameters():
            parameter.zero_()
        head.net[0].weight[0, 0], head.net[0].weight[1, 0] = 1.0, -1.0
        head.net[2].weight[0, 0], head.net[2].weight[1, 1] = 1.0, 1.0
        head.net[4].weight[0, 0], head.net[4].weight[0, 1] = 1.0, -1.0
    return SavedHead(head, HeadConfig(), val_auc=1.0, passed=True)


def test_exit_then_continue_matches_full_forward(adapter):
    messages = chats(TEXTS[:10])  # seven different prompt lengths
    # A trailing assistant message is the start of the answer, such as the "Answer:" of a Lotus filter.
    answer_start = {"role": "assistant", "content": "Answer:"}
    assert (
        adapter.apply_chat_template(messages[0] + [answer_start])
        == adapter.apply_chat_template(messages[0]) + "Answer:"
    )
    full = EarlyExitEngine(adapter, batch_size=16).capture(messages, [2], ANSWER_TOKENS)
    engine = EarlyExitEngine(adapter, batch_size=3)  # other batches, so other padding, than the full forward

    for layer in range(1, NUM_LAYERS):
        head_id = engine.load_head(layer, first_feature_head().to_bytes())
        out = engine.exit(messages, layer, head_id, pos_threshold=2.0, neg_threshold=-1.0, answer_tokens=ANSWER_TOKENS)

        assert out["exited"] == [False] * 10
        assert out["log_odds"] == pytest.approx(full["log_odds"], abs=1e-4)
        assert out["decisions"] == [value > 0 for value in full["log_odds"]]


class ToyImageAdapter(ToyAdapter):
    """The toy model with images: an image is three embeddings put in front of the text."""

    def encode(self, messages):
        image = next((part["image"] for part in messages[-1]["content"] if "image" in part), None)
        text = "".join(part.get("text", "") for part in messages[-1]["content"])
        ids = self.tokenizer.encode(self.apply_chat_template(messages[:-1] + [{"role": "user", "content": text}]))
        return (
            Prompt(ids) if image is None else Prompt([0, 0, 0] + ids, {"pixels": torch.full((3, HIDDEN_SIZE), image)})
        )

    def embed(self, prompt):
        embeds = self.model.get_input_embeddings()(torch.tensor(prompt.ids)).detach()
        if prompt.vision is not None:
            embeds[:3] = prompt.vision["pixels"]
        return embeds


def test_rows_with_images_exit_and_continue(adapter):
    image_adapter = ToyImageAdapter("toy/image")
    image_adapter.model, image_adapter.tokenizer = adapter.model, adapter.tokenizer

    def chat(text, image=None):
        parts = [{"text": text}] + ([] if image is None else [{"image": image}])
        return [{"role": "system", "content": "Decide."}, {"role": "user", "content": parts}]

    # Rows with and without an image share batches; the same text with another image is another row.
    messages = [chat(text, None if i % 3 == 0 else 0.5 * i) for i, text in enumerate(TEXTS[:9])]
    messages.append(chat(TEXTS[8], -3.0))
    full = EarlyExitEngine(image_adapter, batch_size=16).capture(messages, [2], ANSWER_TOKENS)
    assert full["log_odds"][8] != pytest.approx(full["log_odds"][9], abs=1e-3)

    engine = EarlyExitEngine(image_adapter, batch_size=3)
    head_id = engine.load_head(2, first_feature_head().to_bytes())
    out = engine.exit(messages, 2, head_id, pos_threshold=2.0, neg_threshold=-1.0, answer_tokens=ANSWER_TOKENS)
    assert out["log_odds"] == pytest.approx(full["log_odds"], abs=1e-4)
    # A row without an image is the row the text-only adapter sees.
    text_only = EarlyExitEngine(adapter).capture(chats([TEXTS[0]]), [], ANSWER_TOKENS)
    assert full["log_odds"][0] == pytest.approx(text_only["log_odds"][0], abs=1e-4)


def test_confident_rows_stop_at_exit_layer(adapter):
    messages, layer = chats(TEXTS[:10]), 2
    engine = EarlyExitEngine(adapter, batch_size=3)
    full = engine.capture(messages, [layer], ANSWER_TOKENS)
    head_id = engine.load_head(layer, first_feature_head().to_bytes())

    # The head's score is sigmoid(x0) of the last token after `layer` layers; compute it without the engine.
    expected = []
    for chat in messages:
        ids = torch.tensor([adapter.tokenizer.encode(adapter.apply_chat_template(chat))])
        with torch.no_grad():
            hidden_states = adapter.model(input_ids=ids, output_hidden_states=True).hidden_states
        expected.append(torch.sigmoid(hidden_states[layer][0, -1, 0]).item())
    scores = engine.exit(messages, layer, head_id, 2.0, -1.0, ANSWER_TOKENS)["scores"]
    assert scores == pytest.approx(expected, abs=1e-5)
    assert len(set(scores)) == 10

    # Thresholds equal to two of the scores: three rows at or above, three at or below, four between.
    ranked = sorted(scores)
    pos_threshold, neg_threshold = ranked[-3], ranked[2]
    batches = {0: [], NUM_LAYERS - 1: []}  # rows in every call of the first and the last layer
    handles = [
        adapter.decoder.layers[index].register_forward_hook(
            lambda _module, args, _output, index=index: batches[index].append(len(args[0]))
        )
        for index in batches
    ]
    out = engine.exit(messages, layer, head_id, pos_threshold, neg_threshold, ANSWER_TOKENS)
    for handle in handles:
        handle.remove()

    assert out["scores"] == scores
    at_pos, at_neg = scores.index(pos_threshold), scores.index(neg_threshold)
    assert (out["exited"][at_pos], out["decisions"][at_pos]) == (True, True)
    assert (out["exited"][at_neg], out["decisions"][at_neg]) == (True, False)
    for i, score in enumerate(scores):
        if score >= pos_threshold or score <= neg_threshold:
            assert out["exited"][i] and out["log_odds"][i] is None
            assert out["decisions"][i] is (score >= pos_threshold)
        else:
            assert not out["exited"][i]
            assert out["log_odds"][i] == pytest.approx(full["log_odds"][i], abs=1e-4)
            assert out["decisions"][i] is (full["log_odds"][i] > 0)
    assert (out["num_exited"], out["num_continued"]) == (6, 4)
    # Only the four continued rows reach the last layer, re-batched to the batch size.
    assert batches == {0: [3, 3, 3, 1], NUM_LAYERS - 1: [3, 1]}


def test_train_heads_passes_gate_and_survives_save_load(adapter, tmp_path):
    features = torch.randn(200, 16, generator=torch.Generator().manual_seed(0))
    labels = (features[:, 0] > 0).float()

    trained = train_head(features, labels)
    assert trained.passed and trained.val_auc > 0.85
    assert trained.scores.shape == (200,) and 0.0 <= trained.scores.min() and trained.scores.max() <= 1.0
    assert trained.held_out.all()

    trained.save(tmp_path / "head.pt")
    loaded = load_head(tmp_path / "head.pt")
    assert (loaded.config, loaded.val_auc, loaded.passed) == (trained.config, trained.val_auc, True)
    with torch.no_grad():
        assert torch.equal(loaded.head.predict_proba(features), trained.head.predict_proba(features))

    final = train_head(features, labels, HeadConfig(layer1=(16,), layer2=(32,), head_scores="final"))
    assert final.passed and int(final.held_out.sum()) == 40  # the 20% validation split

    # End to end through the engine. With head_scores="final" the scores come from the returned head itself,
    # so exit must reproduce them: the captured features are the ones the head sees at exit.
    engine = EarlyExitEngine(adapter, batch_size=8)
    messages = chats(TEXTS)
    capture = engine.capture(messages, [1, 2], ANSWER_TOKENS)
    assert len({value > 0 for value in capture["log_odds"]}) == 2  # the toy model gives both answers
    config = {**FAST_HEAD, "head_scores": "final", "min_val_auc": 0.0}
    heads = engine.train_heads(capture["capture_id"], [1, 2], config)["heads"]
    assert [head["layer"] for head in heads] == [1, 2]
    for head in heads:
        assert isinstance(head["val_auc"], float) and head["passed"] is True
        assert len(head["scores"]) == len(head["held_out"]) == len(TEXTS)
        assert all(0.0 <= score <= 1.0 for score in head["scores"])
        assert 0 < sum(head["held_out"]) < len(TEXTS)
        assert head_from_bytes(head["head_bytes"]).head.input_dim == HIDDEN_SIZE
        assert engine.load_head(head["layer"], head["head_bytes"]) == head["head_id"]
        out = engine.exit(messages, head["layer"], head["head_id"], 2.0, -1.0, ANSWER_TOKENS)
        assert out["scores"] == pytest.approx(head["scores"], abs=1e-5)
        # A high score means the oracle answers positive.
        assert roc_auc([value > 0 for value in capture["log_odds"]], head["scores"]) > 0.7
    with pytest.raises(UnknownIdError):
        engine.train_heads(capture["capture_id"], [1])  # the capture was freed


def test_grouped_rows_are_held_out_together():
    # Each group has its own feature vector and a random label, so a head can only learn the groups.
    generator = torch.Generator().manual_seed(0)
    groups = torch.arange(40).repeat_interleave(5)
    features = torch.randn(40, 64, generator=generator)[groups] + 0.05 * torch.randn(200, 64, generator=generator)
    labels = (torch.arange(40) % 2)[torch.randperm(40, generator=generator)][groups].float()
    config = HeadConfig(layer1=(32,), layer2=(32,))

    assert train_head(features, labels, config).val_auc > 0.9  # other rows of a row's group are in its fit
    assert train_head(features, labels, config, groups=[groups.tolist()]).val_auc < 0.75

    # Two groupings, as for a join's pairs: a row is scored without its left row and without its right row.
    pairs = train_head(features, labels, config, groups=[groups.tolist(), (torch.arange(200) % 7).tolist()])
    assert pairs.scores.shape == (200,) and pairs.held_out.all() and pairs.val_auc < 0.75
    with pytest.raises(ValueError, match="one id per row"):
        train_head(features, labels, config, groups=[[0, 1]])


def test_http_round_trip(adapter):
    from lotus.early_exit.server import create_app

    client = create_app(EarlyExitEngine(adapter, batch_size=4)).test_client()
    messages = chats(TEXTS[:12])

    status = client.get("/status").get_json()
    assert (status["model"], status["num_layers"], status["hidden_size"]) == ("toy/qwen3", NUM_LAYERS, HIDDEN_SIZE)
    assert (status["batch_size"], status["device"], status["continuation_cost"]) == (4, "cpu", None)

    answer_ids = [client.post("/tokenize", json={"text": token}).get_json()["tokens"] for token in ANSWER_TOKENS]
    assert answer_ids == [[ord("A") + BYTE_OFFSET], [ord("C") + BYTE_OFFSET]]

    capture = client.post("/capture", json={"messages": messages, "layers": [2], "answer_tokens": ANSWER_TOKENS})
    capture = capture.get_json()
    assert len(capture["log_odds"]) == 12 and capture["layers"] == [2]
    assert 0.0 < capture["layer_seconds"][0] < capture["full_seconds"]
    assert set(client.get("/status").get_json()["continuation_cost"]) == {"a", "b"}

    # Asking for the whole vocabulary lets the first token's log-odds be rebuilt as a client would.
    request = {"messages": messages, "max_new_tokens": 3, "top_logprobs": 256 + BYTE_OFFSET}
    rows = client.post("/generate", json=request).get_json()["rows"]
    assert len(rows) == 12
    for chat, row, log_odds in zip(messages, rows, capture["log_odds"]):
        ids = torch.tensor([adapter.tokenizer.encode(adapter.apply_chat_template(chat))])
        greedy = adapter.model.generate(ids, max_new_tokens=3, do_sample=False, pad_token_id=0)
        assert row["text"] == adapter.tokenizer.decode(greedy[0, ids.shape[1] :].tolist())
        assert row["prompt_tokens"] == ids.shape[1] and row["completion_tokens"] == len(row["logprobs"]) == 3
        assert row["seconds"] > 0.0
        first = row["logprobs"][0]
        assert (first["token"], first["logprob"]) == (
            first["top_logprobs"][0]["token"],
            first["top_logprobs"][0]["logprob"],
        )
        top = {entry["token"]: entry["logprob"] for entry in first["top_logprobs"]}
        assert top["A"] - top["C"] == pytest.approx(log_odds, abs=1e-4)

    request = {"capture_id": capture["capture_id"], "layers": [2], "head_config": FAST_HEAD}
    (head,) = client.post("/train_heads", json=request).get_json()["heads"]
    assert head["layer"] == 2 and len(head["scores"]) == 12
    upload = client.post("/load_head", json={"layer": 2, "head_bytes": head["head_bytes"]})
    assert upload.get_json() == {"head_id": head["head_id"]}

    request = {"messages": messages, "layer": 2, "head_id": head["head_id"], "answer_tokens": ANSWER_TOKENS}
    out = client.post("/exit", json={**request, "pos_threshold": None, "neg_threshold": None}).get_json()
    assert out["num_continued"] == 12 and out["log_odds"] == pytest.approx(capture["log_odds"], abs=1e-4)
    out = client.post("/exit", json={**request, "pos_threshold": 0.0, "neg_threshold": -1.0}).get_json()
    assert out["num_exited"] == 12 and out["decisions"] == [True] * 12 and out["log_odds"] == [None] * 12

    unknown = client.post("/exit", json={**request, "head_id": "0", "pos_threshold": 1.0, "neg_threshold": 0.0})
    assert unknown.status_code == 404 and "head_id" in unknown.get_json()["error"]
    image = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,"}}]}]
    rejected = client.post("/capture", json={"messages": [image], "layers": [2], "answer_tokens": ANSWER_TOKENS})
    assert rejected.status_code == 400 and "images" in rejected.get_json()["error"]


################################################################################
# sem_filter with ProxyModel.EARLY_EXIT
################################################################################


@pytest.fixture
def served(adapter):
    """Lotus configured with the toy model behind the HTTP client."""
    from lotus.early_exit.server import create_app

    app = create_app(EarlyExitEngine(adapter, batch_size=16))
    client = httpx.Client(transport=httpx.WSGITransport(app=app), base_url="http://toy")
    lm = EarlyExitLM("toy/qwen3", client=client)
    head = HeadConfig(layer1=(16,), layer2=(32,), epochs=30)
    lotus.settings.configure(lm=lm, helper_lm=EarlyExitProxy(lm, exit_layers=[2, 3], head=head), enable_cache=False)
    yield lm
    lotus.settings.configure(helper_lm=None)


def test_sem_filter_learns_an_exit_head_and_reuses_it(served):
    words = ["alpha", "beta", "gamma", "delta", "kappa", "omega", "sigma"]
    df = pd.DataFrame({"text": [f"{words[i % 7]} {i} " + words[(i * 3) % 7] * (i % 4) for i in range(200)]})
    # A random model only varies its answer with the end of the prompt, so the "Answer:" prefix that
    # follows Lotus's default prompt is left out here by giving a system prompt.
    call = {"return_stats": True, "output_tokens": ("A", "C"), "system_prompt": "Decide."}
    args = CascadeArgs(
        proxy_model=ProxyModel.EARLY_EXIT,
        recall_target=0.7,
        precision_target=0.7,
        sampling_percentage=0.5,
        cascade_IS_random_seed=0,
    )

    out, stats = df.sem_filter("{text} is nice", cascade_args=args, **call)
    learned = stats["cascade_args"]
    assert learned.early_exit_layer in (2, 3) and Path(learned.early_exit_head).exists()
    assert learned.filter_neg_cascade_threshold <= learned.filter_pos_cascade_threshold
    # Half of the rows are the sample, answered by the full model; some of the others stop early.
    assert 0 < stats["filters_resolved_by_helper_model"] <= 100

    # With the layer, head and thresholds given, nothing is learned again.
    with patch.object(served, "capture", side_effect=AssertionError("a second capture")):
        again, stats = df.sem_filter("{text} is nice", cascade_args=learned, **call)
    assert stats["filters_resolved_by_helper_model"] > 100

    # Thresholds that never fire send every row through the whole model: the reference answer.
    never = {"filter_pos_cascade_threshold": math.inf, "filter_neg_cascade_threshold": -math.inf}
    reference, stats = df.sem_filter("{text} is nice", cascade_args=learned.model_copy(update=never), **call)
    assert stats["filters_resolved_by_helper_model"] == 0
    correct = len(out.index.intersection(reference.index))
    assert correct / len(out) > 0.7 and correct / len(reference) > 0.7

    # The same model answers any other operator by ordinary generation.
    answer = served([[{"role": "user", "content": "hi"}]], logprobs=True, max_completion_tokens=3)
    assert len(answer.outputs) == 1 and [len(token.top_logprobs) for token in answer.logprobs[0]] == [10, 10, 10]


def test_moose_picks_exit_layers_and_the_plan_executes(served):
    from lotus.ast import LazyFrame
    from lotus.ast.optimizer import MooseOptimizer

    words = ["alpha", "beta", "gamma", "delta", "kappa", "omega", "sigma"]
    df = pd.DataFrame({"text": [f"{words[i % 7]} {i} " + words[(i * 3) % 7] * (i % 4) for i in range(300)]})
    prompt = {"output_tokens": ("A", "C"), "system_prompt": "Decide."}
    lf = LazyFrame().sem_filter("{text} is nice", **prompt).sem_filter("{text} is new", **prompt)

    # A declared cost: a row that stops after L of the 4 layers costs L / 4 of a call.
    optimizer = MooseOptimizer(precision_target=0.6, recall_target=0.6, cost_metric={"lm": 1.0})
    optimized = lf.optimize([optimizer], train_data=df)

    cascades = [node.cascade_args for node in optimized._nodes[1:]]
    assert all(args.proxy_model == ProxyModel.EARLY_EXIT for args in cascades)
    assert any(args.early_exit_layer in (2, 3) and Path(args.early_exit_head).exists() for args in cascades)
    assert optimizer.report.execution_cost < optimizer.report.oracle_plan_cost

    # The reference is the same plan with every row decided by the full model.
    result = optimized.execute(df)
    never = {"early_exit_layer": None, "early_exit_head": None}
    never.update(filter_pos_cascade_threshold=math.inf, filter_neg_cascade_threshold=-math.inf)
    reference = optimized.copy()
    reference._nodes[1:] = [
        node.model_copy(update={"cascade_args": node.cascade_args.model_copy(update=never)})
        for node in optimized._nodes[1:]
    ]
    reference = reference.execute(df)
    correct = len(result.index.intersection(reference.index))
    assert correct / len(result) >= 0.6 and correct / len(reference) >= 0.6


def test_early_exit_decides_join_pairs_and_moose_cascades_the_join(served, monkeypatch):
    import lotus.ast.optimizer.moose.calibration as calibration
    import lotus.early_exit.filter as early_exit_filter
    import lotus.sem_ops.sem_join as sem_join
    from lotus.ast import LazyFrame
    from lotus.ast.optimizer import MooseOptimizer

    # A join has Lotus's default prompt. A random model only varies its answer with the end of
    # the prompt, so the "Answer:" prefix is left out, and the answers are two of its own tokens
    # that it picks about equally often.
    monkeypatch.setattr(sem_join, "JOIN_ANSWER_TOKENS", ("1", "0"))
    for module in (early_exit_filter, calibration):
        monkeypatch.setattr(module, "with_answer_prefix", lambda messages, system_prompt: list(messages))

    words = ["alpha", "beta", "gamma", "delta", "kappa", "omega", "sigma"]
    left = pd.DataFrame({"text": [f"{words[i % 7]} {i}" for i in range(20)]})
    right = pd.DataFrame({"name": [f"{i} " + words[(i * 3) % 7] * (i % 4) for i in range(15)]})
    never = {"early_exit_layer": None, "early_exit_head": None}
    never.update(filter_pos_cascade_threshold=math.inf, filter_neg_cascade_threshold=-math.inf)

    def agreement(result, reference):
        pairs, expected = (set(zip(df["text"], df["name"])) for df in (result, reference))
        return len(pairs & expected) / max(len(pairs), 1), len(pairs & expected) / max(len(expected), 1)

    # Eager: the exit layer, its head and the thresholds are learned on a sample of the pairs.
    args = CascadeArgs(
        proxy_model=ProxyModel.EARLY_EXIT,
        recall_target=0.7,
        precision_target=0.7,
        sampling_percentage=0.5,
        cascade_IS_random_seed=0,
    )
    out, stats = left.sem_join(right, "{text} is about {name}", cascade_args=args, return_stats=True)
    learned = stats["cascade_args"]
    reference = left.sem_join(right, "{text} is about {name}", cascade_args=learned.model_copy(update=never))
    assert 0 < len(reference) < 300 and min(agreement(out, reference)) > 0.7

    # Lazy: the optimizer picks the exit layer for the join.
    lf = LazyFrame().sem_join(right, "{text} is about {name}")
    optimizer = MooseOptimizer(precision_target=0.6, recall_target=0.6, cost_metric={"lm": 1.0})
    optimized = lf.optimize([optimizer], train_data=left)
    join = optimized._nodes[-1]
    assert join.cascade_args.early_exit_layer in (2, 3) and Path(join.cascade_args.early_exit_head).exists()
    assert optimizer.report.execution_cost < optimizer.report.oracle_plan_cost

    reference = optimized.copy()
    reference._nodes[-1] = join.model_copy(update={"cascade_args": join.cascade_args.model_copy(update=never)})
    assert min(agreement(optimized.execute(left), reference.execute(left))) >= 0.6


@pytest.mark.skipif(
    not (ENABLE_LOCAL_TESTS and torch.cuda.is_available()),
    reason="Skipping test because local tests are not enabled or there is no GPU",
)
def test_early_exit_filter_on_qwen3():
    from lotus.early_exit.server import create_app

    adapter = Qwen3TextAdapter(os.getenv("EARLY_EXIT_TEST_MODEL", "Qwen/Qwen3-8B"))
    adapter.load("cuda")
    app = create_app(EarlyExitEngine(adapter, batch_size=16))
    lm = EarlyExitLM(
        adapter.model_id, client=httpx.Client(transport=httpx.WSGITransport(app=app), base_url="http://qwen")
    )
    lotus.settings.configure(lm=lm, helper_lm=EarlyExitProxy(lm), enable_cache=False)

    moods = {
        "I loved": True,
        "I really enjoyed": True,
        "I was delighted by": True,
        "I hated": False,
        "I was disappointed by": False,
        "I regret paying for": False,
    }
    things = ["the soup", "the hotel room", "the concert", "the new phone", "the train ride", "the museum tour"]
    places = ["in Lisbon", "last winter", "on my birthday", "with my family"]
    rows = [(f"{mood} {thing} {place}.", good) for mood, good in moods.items() for thing in things for place in places]
    df = pd.DataFrame({"Text": [text for text, _ in rows]})
    positive = {text for text, good in rows if good}
    instruction = "{Text} is a positive sentiment"

    args = CascadeArgs(
        proxy_model=ProxyModel.EARLY_EXIT,
        recall_target=0.9,
        precision_target=0.9,
        sampling_percentage=0.5,
        cascade_IS_random_seed=0,
    )
    out, stats = df.sem_filter(instruction, cascade_args=args, return_stats=True)
    kept = set(out["Text"])
    assert len(kept & positive) / len(kept) >= 0.9 and len(kept & positive) / len(positive) >= 0.9
    assert stats["filters_resolved_by_helper_model"] > 0, stats

    # The answer read at the answer token is the one the model writes when it generates.
    never = {"early_exit_layer": None, "early_exit_head": None}
    never.update(filter_pos_cascade_threshold=math.inf, filter_neg_cascade_threshold=-math.inf)
    read = set(df.sem_filter(instruction, cascade_args=args.model_copy(update=never))["Text"])
    written = set(df.sem_filter(instruction)["Text"])
    assert len(read ^ written) <= len(df) // 20
    lotus.settings.configure(helper_lm=None)


@pytest.mark.skipif(
    not (ENABLE_LOCAL_TESTS and torch.cuda.is_available()),
    reason="Skipping test because local tests are not enabled or there is no GPU",
)
@pytest.mark.parametrize(
    "adapter_class, model",
    [(SmolVLMAdapter, "HuggingFaceTB/SmolVLM2-2.2B-Instruct"), (LlavaNextAdapter, "llava-hf/llama3-llava-next-8b-hf")],
)
def test_early_exit_filter_on_images(adapter_class, model, tmp_path):
    from PIL import Image

    from lotus.dtype_extensions import ImageArray
    from lotus.early_exit.server import create_app
    from lotus.templates import task_instructions

    adapter = adapter_class(model)
    adapter.load("cuda", torch.float32)
    engine = EarlyExitEngine(adapter, batch_size=4)
    client = httpx.Client(transport=httpx.WSGITransport(app=create_app(engine)), base_url="http://images")
    lm = EarlyExitLM(model, client=client)
    lotus.settings.configure(lm=lm, helper_lm=EarlyExitProxy(lm), enable_cache=False)

    colours = {"red": (215, 30, 35), "blue": (30, 60, 200), "green": (30, 150, 60), "black": (10, 10, 10)}
    names = [f"{colour}-{size}" for colour in colours for size in (224, 336, 448)]
    for name in names:
        colour, width = name.split("-")
        Image.new("RGB", (int(width), 224), colours[colour]).save(tmp_path / f"{name}.png")
    df = pd.DataFrame({"image": ImageArray([str(tmp_path / f"{name}.png") for name in names]), "name": names})

    # The full model reads the image: it keeps the red ones.
    never = CascadeArgs(
        proxy_model=ProxyModel.EARLY_EXIT,
        filter_pos_cascade_threshold=math.inf,
        filter_neg_cascade_threshold=-math.inf,
    )
    kept = df.sem_filter("The {image} is mostly red", cascade_args=never)
    assert sorted(kept["name"]) == sorted(name for name in names if name.startswith("red"))

    # Rows that stop at the exit layer and continue give the full forward's answer.
    docs = task_instructions.df2multimodal_info(df, ["image"])
    prompts = [task_instructions.filter_formatter(lm, doc, "The {image} is mostly red") for doc in docs]
    prompts = [chat + [{"role": "assistant", "content": "Answer:"}] for chat in prompts]
    layer = engine.num_layers // 2
    full = engine.capture(prompts, [layer], ("True", "False"))
    head_id = engine.load_head(layer, first_feature_head(engine.hidden_size).to_bytes())
    out = engine.exit(prompts, layer, head_id, pos_threshold=2.0, neg_threshold=-1.0)
    assert out["exited"] == [False] * len(names)
    assert out["log_odds"] == pytest.approx(full["log_odds"], abs=1e-2)
    lotus.settings.configure(helper_lm=None)


def test_early_exit_needs_the_served_model():
    lotus.settings.configure(lm=LM(model="gpt-4o-mini"), helper_lm=None)
    df = pd.DataFrame({"text": ["a", "b"]})
    with pytest.raises(ValueError, match="EarlyExitLM"):
        df.sem_filter("{text} is nice", cascade_args=CascadeArgs(proxy_model=ProxyModel.EARLY_EXIT))
