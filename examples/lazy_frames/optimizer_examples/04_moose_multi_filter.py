"""Optimizer example: MOOSE picks the operator order and a cascade for every filter.

The pipeline has two semantic filters and a map. MooseOptimizer calibrates them on a sample, then
chooses the cheapest plan whose result has at least 90% precision and 90% recall relative to
running everything with the main LM.

Usage:
    export OPENAI_API_KEY="..."
    python examples/lazy_frames/optimizer_examples/04_moose_multi_filter.py
"""

import itertools

import pandas as pd

import lotus
from lotus.ast import LazyFrame
from lotus.ast.optimizer import MooseOptimizer
from lotus.models import LM

# The main LM is the oracle the targets are measured against; the helper LM is the cheap proxy.
lotus.settings.configure(
    lm=LM(model="gpt-4o"),
    helper_lm=LM(model="gpt-4o-mini"),
)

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
    .sem_map("Summarize the {ticket} in at most five words", suffix="summary")
    .sem_filter("The {ticket} reports a defect, not a feature request")
    .sem_filter("The {ticket} concerns billing or payments")
)

# The guarantee holds for data the sample was drawn from uniformly.
sample = tickets.sample(n=300, random_state=0)

optimizer = MooseOptimizer(precision_target=0.9, recall_target=0.9, failure_probability=0.1)
optimized = pipeline.optimize([optimizer], train_data=sample)

print("Original plan")
pipeline.print_tree()
print("\nOptimized plan")
optimized.print_tree()
print()
print(optimizer.report)

# Compare the optimized plan with the plan that sends every row to the main LM.
result = optimized.execute(tickets)
reference = pipeline.execute(tickets)
correct = len(result.index.intersection(reference.index))
print(f"\nRows returned: {len(result)} (main LM only: {len(reference)})")
print(f"Precision {correct / max(len(result), 1):.3f}, recall {correct / max(len(reference), 1):.3f}")
