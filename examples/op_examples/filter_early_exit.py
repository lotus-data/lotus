"""sem_filter with an early-exit cascade.

The proxy is the main model's own first layers: a small head reads an intermediate layer and
decides the rows it is sure about; the other rows continue through the rest of the model. The
head, the exit layer and the thresholds are learned on a sample of the table.

Usage:
    pip install 'lotus-ai[early_exit]'
    python -m lotus.early_exit.server --model Qwen/Qwen3-8B --port 8000   # on the GPU machine
    python examples/op_examples/filter_early_exit.py
"""

import itertools
import math
import time

import pandas as pd

import lotus
from lotus.models import EarlyExitLM, EarlyExitProxy
from lotus.types import CascadeArgs, ProxyModel

lm = EarlyExitLM(model="Qwen/Qwen3-8B", api_base="http://127.0.0.1:8000")
lotus.settings.configure(lm=lm, helper_lm=EarlyExitProxy(lm))

# A table of support tickets, built from templates so the example needs no download.
openings = ["After the last update,", "Since this morning,", "For one of our customers,", "On the mobile app,"]
subjects = ["the invoice total", "the login page", "the export to CSV", "the monthly billing statement", "search"]
problems = [
    "is wrong and we were charged twice.",
    "crashes as soon as it opens.",
    "would be nicer with a dark theme.",
    "is slow but still usable.",
    "should let us add a purchase order number.",
    "shows data from another account.",
]
closings = ["Please advise.", "This blocks our team.", "No rush on this.", "Can you confirm?", "Thanks!"]
tickets = pd.DataFrame(
    {"ticket": [" ".join(parts) for parts in itertools.product(openings, subjects, problems, closings)]}
).sample(frac=1.0, random_state=0, ignore_index=True)
instruction = "The {ticket} reports a defect, not a feature request"

cascade_args = CascadeArgs(
    proxy_model=ProxyModel.EARLY_EXIT,
    recall_target=0.9,
    precision_target=0.9,
    sampling_percentage=0.5,
    failure_probability=0.1,
)

start = time.perf_counter()
result, stats = tickets.sem_filter(instruction, cascade_args=cascade_args, return_stats=True)
learned = stats["cascade_args"]
print(f"Learned in {time.perf_counter() - start:.1f}s: exit after layer {learned.early_exit_layer}, ")
print(
    f"reject at <= {learned.filter_neg_cascade_threshold:.3f}, accept at >= {learned.filter_pos_cascade_threshold:.3f}"
)

# The learned arguments can be passed back: nothing is learned again.
start = time.perf_counter()
result, stats = tickets.sem_filter(instruction, cascade_args=learned, return_stats=True)
cascade_seconds = time.perf_counter() - start
print(f"\nEarly exit: {stats['filters_resolved_by_helper_model']} rows stopped at the exit layer, ")
print(f"{stats['filters_resolved_by_large_model']} continued, {cascade_seconds:.1f}s")

# Thresholds that never fire send every row through the whole model: the reference answer.
never = learned.model_copy(update={"filter_pos_cascade_threshold": math.inf, "filter_neg_cascade_threshold": -math.inf})
start = time.perf_counter()
reference = tickets.sem_filter(instruction, cascade_args=never)
print(f"Whole model on every row: {time.perf_counter() - start:.1f}s")

correct = len(result.index.intersection(reference.index))
print(f"\nPrecision {correct / max(len(result), 1):.3f}, recall {correct / max(len(reference), 1):.3f}")
