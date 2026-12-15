"""Optimizer example: MOOSE with early exit as the proxy of every filter.

One served model is both the oracle and, through its first layers, the proxy. MooseOptimizer
trains an exit head per candidate layer on the sample, then picks the operator order and, for
each filter, the exit layer and the thresholds.

Usage:
    pip install 'lotus-ai[early_exit]'
    python -m lotus.early_exit.server --model Qwen/Qwen3-8B --port 8000   # on the GPU machine
    python examples/lazy_frames/optimizer_examples/06_moose_early_exit.py
"""

import itertools
import math
import time

import pandas as pd

import lotus
from lotus.ast import LazyFrame
from lotus.ast.optimizer import MooseOptimizer
from lotus.models import EarlyExitLM, EarlyExitProxy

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

pipeline = (
    LazyFrame()
    .sem_filter("The {ticket} reports a defect, not a feature request")
    .sem_filter("The {ticket} concerns billing or payments")
)

sample = tickets.sample(n=300, random_state=0)
optimizer = MooseOptimizer(precision_target=0.9, recall_target=0.9, failure_probability=0.1)
optimized = pipeline.optimize([optimizer], train_data=sample)

print("Optimized plan")
optimized.print_tree()
print()
print(optimizer.report)

start = time.perf_counter()
result = optimized.execute(tickets)
optimized_seconds = time.perf_counter() - start

# The reference: the same operators with every row decided by the whole model.
never = {"early_exit_layer": None, "early_exit_head": None}
never.update(filter_pos_cascade_threshold=math.inf, filter_neg_cascade_threshold=-math.inf)
reference_plan = optimized.copy()
reference_plan._nodes[1:] = [
    node.model_copy(update={"cascade_args": node.cascade_args.model_copy(update=never)})
    for node in optimized._nodes[1:]
]
start = time.perf_counter()
reference = reference_plan.execute(tickets)
reference_seconds = time.perf_counter() - start

correct = len(result.index.intersection(reference.index))
print(
    f"\nOptimized: {len(result)} rows in {optimized_seconds:.1f}s; whole model: {len(reference)} rows in {reference_seconds:.1f}s"
)
print(f"Precision {correct / max(len(result), 1):.3f}, recall {correct / max(len(reference), 1):.3f}")
