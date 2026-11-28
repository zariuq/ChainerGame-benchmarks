"""Engines compared at the same time per query.

A budget in steps means different work to different engines: a PeTTaChainer
step, a PLN derivation step and a step of an interval engine are not the
same amount of computation, and an exact engine has no budget at all. So
engines are compared by what they reach within a time per query instead.

The input is the run summaries that ``probes.cli run`` prints, one engine at
one budget per run. Runs are grouped by family, size and seed. For a time
budget, an engine's result is its run at the largest step budget whose time
per query is within the budget: what spending that much time per query
buys. A run without a step budget (an exact engine, or a control) is one
point at its own time per query. Over seeds, the report gives the mean, and
only when every seed has a run within the budget.

    python -m probes.timematched RUN.out ... [--budgets-ms 10,100,1000,10000]

Times are wall-clock times on one machine, so they compare engines measured
together, not machines.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict

DEFAULT_BUDGETS_MS = (10, 100, 1000, 10000)


def summaries(lines) -> list[dict]:
    """The run summaries among the JSON lines of run outputs."""
    out = []
    for line in lines:
        line = line.strip()
        if line.startswith("{"):
            record = json.loads(line)
            if record.get("type") == "run-summary":
                out.append(record)
    return out


def _steps(summary: dict) -> float:
    steps = summary.get("steps_per_query")
    return float("inf") if steps is None else float(steps)


def within(runs: list[dict], budget_ms: float) -> dict | None:
    """The run at the largest step budget whose time per query is within ``budget_ms``."""
    fitting = [run for run in runs if run["ms_per_query"] <= budget_ms]
    return max(fitting, key=lambda run: (_steps(run), -run["ms_per_query"])) if fitting else None


def time_matched(records: list[dict], budgets_ms=DEFAULT_BUDGETS_MS) -> dict:
    """{(family, size): {backend: {budget: (mean error, mean coverage, seeds)}}}: per family and size,
    each engine's error within each time budget, averaged over the seeds where every seed has a run."""
    runs = defaultdict(list)  # (family, size, seed, backend) -> runs at its budgets
    for record in records:
        runs[record["family"], record["size"], record["seed"], record["backend"]].append(record)
    seeds = defaultdict(set)
    for family, size, seed, backend in runs:
        seeds[family, size, backend].add(seed)
    table: dict = defaultdict(dict)
    for (family, size, backend), seed_set in sorted(seeds.items()):
        cells = {}
        for budget in budgets_ms:
            chosen = [within(runs[family, size, seed, backend], budget) for seed in sorted(seed_set)]
            if all(run is not None for run in chosen):
                cells[budget] = (sum(run["posterior_error"] for run in chosen) / len(chosen),
                                 sum(run.get("coverage", 1.0) for run in chosen) / len(chosen), len(chosen))
            else:
                cells[budget] = None
        table[family, size][backend] = cells
    return dict(table)


def report(records: list[dict], budgets_ms=DEFAULT_BUDGETS_MS) -> str:
    lines = []
    for (family, size), engines in sorted(time_matched(records, budgets_ms).items()):
        lines += [f"{family}, size {size}: error to the exact posterior within a time per query (coverage)", "",
                  "| engine | " + " | ".join(f"≤ {budget:g} ms" for budget in budgets_ms) + " |",
                  "|---" * (len(budgets_ms) + 1) + "|"]
        for backend, cells in sorted(engines.items()):
            shown = ["—" if cell is None else f"{cell[0]:.3f} ({cell[1]:.2f})" for cell in (cells[b] for b in budgets_ms)]
            lines.append(f"| {backend} | " + " | ".join(shown) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="+", help="run outputs (JSON lines printed by probes.cli run)")
    parser.add_argument("--budgets-ms", default=",".join(f"{b:g}" for b in DEFAULT_BUDGETS_MS))
    args = parser.parse_args(argv)
    records = []
    for path in args.runs:
        with open(path) as handle:
            records += summaries(handle)
    print(report(records, tuple(float(b) for b in args.budgets_ms.split(","))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
