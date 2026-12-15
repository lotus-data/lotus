"""Benchmark MooseOptimizer on the single-table query sets of the MOOSE paper.

Each query is a chain of semantic filters and extractions over one table. For every query the
script profiles the pipeline once on a uniform sample of the table, then tunes and runs three
plans on the whole table:

- ``reference``: the pipeline as written, every row decided by the main model;
- ``equal_split``: every tuned operator gets the same share of the target, ``t ** (1 / k)``,
  and takes its cheapest certified cascade on its own;
- ``moose``: the order and the cascades chosen jointly for the target.

It reports the time of each plan and the precision and recall of the last two against the
reference. The queries and tables are not part of LOTUS: pass the paper's ``queries.json`` and
the table's CSV file.

Usage:
    python -m lotus.early_exit.server --model Qwen/Qwen3-8B --port 8000
    python benchmarks/moose/run_paper_queries.py --queries queries.json --dataset movie_random \\
        --table reviews_1000.csv --max-queries 5 --out movie.jsonl

With ``--helper-model`` and ``--helper-api-base`` the proxy is that second, smaller served model
instead of an early exit from the main one.
"""

import argparse
import json
import re
import time
from dataclasses import replace
from typing import Any

import httpx
import pandas as pd

import lotus
from lotus.ast import LazyFrame
from lotus.ast.optimizer import MooseOptimizer
from lotus.models import EarlyExitLM, EarlyExitProxy


class EqualSplitOptimizer(MooseOptimizer):
    """The baseline: no joint allocation. The order is still searched, for the points it is given."""

    def _solve_ops(self, plan: Any, precision: float, recall: float) -> Any:
        tuned = max(len(plan.candidates), 1)
        # A hair above the exact share, so that the product of the shares is not below the target.
        share = (precision ** (1 / tuned) + 1e-12, recall ** (1 / tuned) + 1e-12)
        menus = []
        for position, menu in enumerate(plan.menus):
            certified = [point for point in menu if point.pi >= share[0] and point.rho >= share[1]]
            menus.append([min(certified, key=lambda point: point.r + plan.side_cost(position, point))])
        # The chosen points meet the target by construction, so only the order is left to search.
        return super()._solve_ops(replace(plan, menus=menus), 1e-9, 1e-9)


def pipeline_of(steps: list[dict[str, Any]]) -> LazyFrame:
    """The LazyFrame of a paper query: ``{table.column}`` becomes ``{column}``, ``[name]`` an output column."""
    lf = LazyFrame()
    for step in steps:
        expression = re.sub(r"\{\w+\.(\w+)\}", r"{\1}", step["expression"])
        if step["type"] == "LogicalFilter":
            lf = lf.sem_filter(expression)
        elif step["type"] == "LogicalExtract":
            name = re.search(r"\[(\w+)\]", expression)
            if name is None:
                raise ValueError(f"no [output] in {expression!r}")
            lf = lf.sem_map(expression.replace(name.group(0), name.group(1)), suffix=name.group(1))
        else:
            raise ValueError(f"{step['type']} is not supported: this script runs single-table queries")
    return lf


def timed(lf: LazyFrame, table: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    start = time.perf_counter()
    result = lf.execute(table)
    return result, time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--queries", required=True, help="the paper's queries.json")
    parser.add_argument("--dataset", required=True, help="a key of its 'datasets', such as movie_random")
    parser.add_argument("--table", required=True, help="CSV file of the dataset's table")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--api-base", default="http://127.0.0.1:8000")
    parser.add_argument("--helper-model", default=None, help="a smaller served model to use as the proxy")
    parser.add_argument("--helper-api-base", default=None)
    parser.add_argument("--target", type=float, default=0.9, help="precision and recall target")
    parser.add_argument("--failure-probability", type=float, default=0.1)
    parser.add_argument("--train-fraction", type=float, default=0.3)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--min-filters", type=int, default=0, help="skip queries with fewer filters")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True, help="JSON lines file, one line per query")
    args = parser.parse_args()

    lm = EarlyExitLM(model=args.model, api_base=args.api_base)
    if args.helper_model:
        helper: Any = EarlyExitLM(model=args.helper_model, api_base=args.helper_api_base or args.api_base)
    else:
        helper = EarlyExitProxy(lm)
    lotus.settings.configure(lm=lm, helper_lm=helper, enable_cache=False)

    table = pd.read_csv(args.table)
    if args.max_rows:
        table = table.sample(n=min(args.max_rows, len(table)), random_state=args.seed)
    table = table.reset_index(drop=True)
    sample = table.sample(frac=args.train_fraction, random_state=args.seed)
    with open(args.queries) as file:
        queries = json.load(file)["datasets"][args.dataset]["ordered_queries"]
    plans = [query["payload"]["_ground_truth_logical_plan"] for query in queries]
    chosen = [
        (number, steps)
        for number, steps in enumerate(plans)
        if sum(step["type"] == "LogicalFilter" for step in steps) >= args.min_filters
    ][: args.max_queries]
    settings = {"failure_probability": args.failure_probability, "sample_seed": args.seed}

    with open(args.out, "a") as out:
        for number, steps in chosen:
            lf = pipeline_of(steps)
            start = time.perf_counter()
            profile = MooseOptimizer(args.target, args.target, **settings).profile(lf._nodes, sample)
            record: dict[str, Any] = {
                "dataset": args.dataset,
                "query": number,
                "operators": [step["type"].replace("Logical", "") for step in steps],
                "proxy": args.helper_model or "early_exit",
                "target": args.target,
                "profile_seconds": time.perf_counter() - start,
            }
            arms = {
                "reference": MooseOptimizer(1.0, 1.0, reorder=False, **settings),
                "equal_split": EqualSplitOptimizer(args.target, args.target, **settings),
                "moose": MooseOptimizer(args.target, args.target, **settings),
            }
            rows: dict[str, set[Any]] = {}
            for arm, optimizer in arms.items():
                result, seconds = timed(LazyFrame(_nodes=optimizer.tune(lf._nodes, profile)), table)
                rows[arm] = set(result.index)
                correct = len(rows[arm] & rows["reference"])
                record[arm] = {
                    "seconds": seconds,
                    "rows": len(result),
                    "precision": correct / len(result) if len(result) else 1.0,
                    "recall": correct / len(rows["reference"]) if rows["reference"] else 1.0,
                    "expected_cost": optimizer.report.expected_cost,
                    "plan": [
                        f"{op.operator[:40]} {op.proxy or 'oracle'}@{op.layer}" for op in optimizer.report.operators
                    ],
                }
            memory = httpx.get(f"{args.api_base}/status").json()["device_memory"]
            record["peak_memory_gb"] = memory["peak"] / 2**30 if memory else None
            out.write(json.dumps(record) + "\n")
            out.flush()
            ratio = {arm: record["reference"]["seconds"] / record[arm]["seconds"] for arm in ("equal_split", "moose")}
            print(
                f"query {number} {record['operators']}: reference {record['reference']['seconds']:.1f}s, "
                f"equal split {ratio['equal_split']:.2f}x, moose {ratio['moose']:.2f}x "
                f"(precision {record['moose']['precision']:.3f}, recall {record['moose']['recall']:.3f})"
            )


if __name__ == "__main__":
    main()
