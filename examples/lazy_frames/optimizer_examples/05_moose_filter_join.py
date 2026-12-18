"""Optimizer example: MOOSE moves filters across a semantic join and picks a cascade for the join.

The pipeline joins support tickets with the teams that could handle them, then filters on each
side. MooseOptimizer runs each filter on its own table before the join, and lets the join accept
or reject the pairs whose embeddings are clearly similar or dissimilar before asking the main LM.

Usage:
    export OPENAI_API_KEY="..."
    python examples/lazy_frames/optimizer_examples/05_moose_filter_join.py
"""

import itertools

import pandas as pd

import lotus
from lotus.ast import LazyFrame
from lotus.ast.optimizer import MooseOptimizer
from lotus.models import LM, SentenceTransformersRM
from lotus.vector_store import FaissVS

# The main LM is the oracle. The helper LM is the proxy of the filters, and the similarity of
# the embeddings is the proxy of the join.
lotus.settings.configure(
    lm=LM(model="gpt-4o"),
    helper_lm=LM(model="gpt-4o-mini"),
    rm=SentenceTransformersRM(model="intfloat/e5-base-v2"),
    vs=FaissVS(),
)

openings = ["After the last update,", "Since this morning,", "For one of our customers,"]
subjects = ["the invoice total", "the login page", "the export to CSV", "the monthly billing statement", "search"]
problems = [
    "is wrong and we were charged twice.",
    "crashes as soon as it opens.",
    "would be nicer with a dark theme.",
    "is slow but still usable.",
    "shows data from another account.",
]
closings = ["Please advise.", "This blocks our team.", "No rush on this.", "Thanks!"]
tickets = pd.DataFrame(
    {"ticket": [" ".join(parts) for parts in itertools.product(openings, subjects, problems, closings)]}
).sample(frac=1.0, random_state=0, ignore_index=True)

teams = pd.DataFrame(
    {
        "team": [
            "Billing: invoices, charges, refunds and statements. Staffed around the clock.",
            "Identity: login, passwords and single sign-on. Staffed around the clock.",
            "Data platform: imports, exports and reports. Office hours only.",
            "Search: indexing and search results. Office hours only.",
            "Security: data exposure and access control incidents. Staffed around the clock.",
            "Design: look and feel, themes and accessibility. Office hours only.",
            "Performance: slow pages and timeouts. Office hours only.",
            "Mobile: the iOS and Android apps. Office hours only.",
        ]
    }
)

pipeline = (
    LazyFrame()
    .sem_join(teams, "The {ticket} should be handled by the team described as: {team}")
    .sem_filter("The {ticket} reports a defect, not a feature request")
    .sem_filter("The {team} is staffed around the clock")
)

# The guarantee holds for data the sample was drawn from uniformly. The teams table is given to
# the join as a DataFrame, so it is its own calibration data.
sample = tickets.sample(n=150, random_state=0)

optimizer = MooseOptimizer(precision_target=0.9, recall_target=0.9, failure_probability=0.1, join_sample_ratio=0.5)
optimized = pipeline.optimize([optimizer], train_data=sample)

print("Original plan")
pipeline.print_tree()
print("\nOptimized plan")
optimized.print_tree()
print()
print(optimizer.report)

# Compare the optimized plan with the plan that sends every row and every pair to the main LM.
result = optimized.execute(tickets)
reference = pipeline.execute(tickets)
found = set(map(tuple, result[["ticket", "team"]].values.tolist()))
wanted = set(map(tuple, reference[["ticket", "team"]].values.tolist()))
print(f"\nPairs returned: {len(found)} (main LM only: {len(wanted)})")
print(
    f"Precision {len(found & wanted) / max(len(found), 1):.3f}, recall {len(found & wanted) / max(len(wanted), 1):.3f}"
)
