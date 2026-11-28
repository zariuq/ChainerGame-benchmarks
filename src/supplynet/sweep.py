"""The stage "scale" grid: error against the exact posterior versus steps per
query, one curve per network size, with the exact, local and base-rate
reasoners as baselines.

    python -m supplynet.sweep run --pettachainer-path BUILD --out grid.json
    python -m supplynet.sweep report grid.json

Each run is a ``supplynet.cli run --stage scale`` subprocess under a 16 GB
address-space limit, started only while the machine has ``--reserve-gb`` of
memory available (PeTTaChainer's memory grows with the budget: about 11 GB
for size xl at 16 steps per query). The JSON is rewritten as runs finish, so
a partial grid can be reported.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .scale import SIZES

BASELINES = ("reference", "local", "prior")
SRC = str(Path(__file__).resolve().parents[1])


def _limit(kilobytes: int):
    def apply():
        resource.setrlimit(resource.RLIMIT_AS, (kilobytes * 1024, kilobytes * 1024))

    return apply


def _available_gb() -> float:
    with open("/proc/meminfo") as meminfo:
        return next(int(line.split()[1]) for line in meminfo if line.startswith("MemAvailable")) / 2**20


def _run(job: dict, args) -> dict:
    if job.get("backend_class"):
        chosen = ["--backend-class", job["backend_class"]]
        chosen += [part for path in args.backend_path for part in ("--backend-path", path)]
        chosen += [part for item in args.backend_arg for part in ("--backend-arg", item)]
    else:
        chosen = ["--backend", job["backend"]]
    command = [
        sys.executable, "-m", "supplynet.cli", "run", "--stage", "scale", *chosen,
        "--size", job["size"], "--seed", str(job["seed"]), "--window", str(args.window),
        "--history", str(args.history), "--rounds", str(args.rounds),
    ]
    if job["steps_per_query"] is not None:
        command += ["--steps-per-query", str(job["steps_per_query"])]
    if job["backend"] == "pettachainer":
        command += ["--pettachainer-path", args.pettachainer_path, "--evidence-k", str(args.evidence_k)]
    while _available_gb() < args.reserve_gb:
        time.sleep(5)
    env = {key: value for key, value in os.environ.items() if key != "DISPLAY"} | {"PYTHONPATH": SRC}
    started = time.perf_counter()
    try:
        done = subprocess.run(
            command, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=args.timeout, preexec_fn=_limit(args.memory_kb)
        )
        lines = [line for line in done.stdout.splitlines() if line.startswith("{")]
        result = json.loads(lines[-1]) if done.returncode == 0 and lines else {"failed": done.returncode, "stderr": done.stderr[-2000:]}
    except subprocess.TimeoutExpired:
        result = {"failed": "timeout"}
    return {**result, **job, "wall_seconds": round(time.perf_counter() - started, 1)}


def run(args) -> None:
    seeds = {size: [int(seed) for seed in args.seeds.split(",")] for size in args.sizes.split(",")}
    for spec in args.seeds_for:
        size, values = spec.split("=")
        if size in seeds:
            seeds[size] = [int(seed) for seed in values.split(",")]
    steps = [float(value) for value in args.steps_per_query.split(",")]
    jobs = [{"backend": b, "size": s, "seed": n, "steps_per_query": None} for s, ns in seeds.items() for n in ns for b in (() if args.no_baselines else BASELINES)]
    if args.backend_class:
        # A reasoner from outside the harness, run at every budget.
        label = args.backend_label or args.backend_class.partition(":")[2]
        jobs += [{"backend": label, "backend_class": args.backend_class, "size": s, "seed": n, "steps_per_query": q} for s, ns in seeds.items() for n in ns for q in steps]
    else:
        jobs += [{"backend": args.backend, "size": s, "seed": n, "steps_per_query": q} for s, ns in seeds.items() for n in ns for q in ([None] if args.backend == "core" else steps)]
    # Largest first, so the longest runs do not start last.
    jobs.sort(key=lambda job: (list(SIZES).index(job["size"]), job["steps_per_query"] or 0), reverse=True)
    out = Path(args.out)
    records = []
    started = time.perf_counter()
    with ThreadPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(_run, job, args) for job in jobs]
        for future in as_completed(futures):
            record = future.result()
            records.append(record)
            status = "FAILED " + str(record["failed"]) if "failed" in record else f"error {record['posterior_error']:.3f} coverage {record['coverage']:.2f}"
            print(f"[{len(records)}/{len(jobs)} {time.perf_counter() - started:.0f}s] {record['backend']} {record['size']} seed {record['seed']} "
                  f"spq {record['steps_per_query']}: {status} ({record['wall_seconds']}s)", flush=True)
            out.write_text(json.dumps({"pettachainer_path": args.pettachainer_path, "records": records}, indent=1))
    print(report(records))


def _mean(records: list[dict], field: str) -> float:
    return sum(r[field] for r in records) / len(records)


def _number(value: float) -> str:
    return f"{value:g}"


ANYTIME_TOLERANCE = 0.002


def _variant(record: dict) -> str:
    """A record's world variant; records without one are the stage as published."""
    return record.get("variant") or "base"


def report(records: list[dict], anytime: bool = False) -> str:
    """Markdown tables, mean over seeds: error and coverage per size and steps
    per query with the baselines, cost per run, and an ASCII plot of error
    against log2 steps per query. These cover the published stage only; with
    ``anytime``, an anytime table per variant, size and budgeted backend
    follows, and a table of interval answers when there are any."""
    every = [r for r in records if "failed" not in r]
    ok = [r for r in every if _variant(r) == "base"]
    sizes = [size for size in SIZES if any(r["size"] == size for r in ok)]
    sizes += sorted({r["size"] for r in ok} - set(sizes))
    steps = sorted({r["steps_per_query"] for r in ok if r["backend"] == "pettachainer"})

    def group(size, backend, spq=None):
        return [r for r in ok if r["size"] == size and r["backend"] == backend and (backend != "pettachainer" or r["steps_per_query"] == spq)]

    lines = ["Error to the exact posterior (coverage in brackets), mean over seeds:", ""]
    lines += ["| steps/query | " + " | ".join(sizes) + " |", "|---" * (len(sizes) + 1) + "|"]
    for spq in steps:
        cells = []
        for size in sizes:
            runs = group(size, "pettachainer", spq)
            cells.append(f"{_mean(runs, 'posterior_error'):.3f} ({_mean(runs, 'coverage'):.2f})" if runs else "")
        lines.append(f"| {_number(spq)} | " + " | ".join(cells) + " |")
    for backend in ("core", "local", "prior"):
        cells = [f"{_mean(runs, 'posterior_error'):.3f}" if (runs := group(size, backend)) else "" for size in sizes]
        lines.append(f"| {backend} | " + " | ".join(cells) + " |")
    lines += ["", "Per size: every run, mean over seeds; Brier against the exact posterior's.", ""]
    lines += ["| size | steps/query | error | coverage | Brier | exact Brier | ms/query | setup s | peak MB |", "|---" * 9 + "|"]
    for size in sizes:
        for label, runs in [(_number(spq), group(size, "pettachainer", spq)) for spq in steps] + [(b, group(size, b)) for b in ("core", "local", "prior")]:
            if runs:
                lines.append(
                    f"| {size} | {label} | {_mean(runs, 'posterior_error'):.3f} | {_mean(runs, 'coverage'):.2f} | {_mean(runs, 'brier'):.3f} | "
                    f"{_mean(runs, 'posterior_brier'):.3f} | {_mean(runs, 'ms_per_query'):.1f} | {_mean(runs, 'setup_seconds'):.1f} | "
                    f"{_mean(runs, 'peak_rss_mb'):.0f} |"
                )
    lines += ["", "Sizes:", ""]
    for size in sizes:
        sample = next(r for r in ok if r["size"] == size)
        knobs = ", ".join(f"{knob} {sample[knob]}" for knob in ("zones", "regions", "routes", "tiers", "fanout", "sensors"))
        lines.append(
            f"- {size}: {knobs}; {sample['hidden_per_period']} hidden and {sample['observed_per_period']} observed nodes per period, "
            f"{sample['queries_per_round']:.0f} queries per round, {sample['setup_statements']} statements at setup, {sample['statements']} at the end"
        )
    failed = [r for r in records if "failed" in r]
    if failed:
        lines += ["", "Failed: " + ", ".join(
            f"{r['backend']} {r['size']}{' ' + r['variant'] if r.get('variant') else ''} seed {r['seed']} spq {r['steps_per_query']} ({r['failed']})"
            for r in failed
        )]
    if steps:
        lines += ["", "```", *_plot(sizes, steps, group), "```"]
    if anytime:
        lines += _anytime(every) + _intervals(every)
    return "\n".join(lines)


def _anytime(records: list[dict]) -> list[str]:
    """Per variant, size and backend run at two or more budgets: error by steps
    per query, the steps to the next budget that make it worse (rises) or leave
    it within the tolerance (flats), the mean over budgets, and the cost per
    step at the smallest and largest budget. A reasoner that improves at every
    step at constant cost has no rises, no flats and a flat cost."""
    curves: dict = {}
    for r in records:
        if r.get("steps_per_query") is not None:
            curves.setdefault((_variant(r), r["size"], r["backend"]), {}).setdefault(r["steps_per_query"], []).append(r)
    curves = {key: runs for key, runs in curves.items() if len(runs) >= 2}
    if not curves:
        return []
    steps = sorted({spq for runs in curves.values() for spq in runs})
    order = list(SIZES)
    lines = [
        "", f"Anytime: error to the exact posterior (coverage in brackets) by steps per query, mean over seeds. A rise (flat) is a step "
        f"to the next budget that raises the error by more than {ANYTIME_TOLERANCE} (changes it by at most that). Cost per step is "
        "ms per query over steps per query, at the smallest and the largest budget.", "",
        "| variant | size | backend | " + " | ".join(_number(spq) for spq in steps) + " | rises | flats | mean error | cost per step |",
        "|---" * (len(steps) + 7) + "|",
    ]
    for (variant, size, backend), runs in sorted(
        curves.items(), key=lambda item: (item[0][0] != "base", item[0][0], order.index(item[0][1]) if item[0][1] in order else len(order), item[0][2])
    ):
        budgets = sorted(runs)
        errors = [_mean(runs[spq], "posterior_error") for spq in budgets]
        changes = [after - before for before, after in zip(errors, errors[1:])]
        rises = sum(1 for change in changes if change > ANYTIME_TOLERANCE)
        flats = sum(1 for change in changes if abs(change) <= ANYTIME_TOLERANCE)
        cells = [f"{_mean(runs[spq], 'posterior_error'):.3f} ({_mean(runs[spq], 'coverage'):.2f})" if spq in runs else "" for spq in steps]
        cost = [_mean(runs[spq], "ms_per_query") / spq for spq in (budgets[0], budgets[-1])]
        lines.append(
            f"| {variant} | {size} | {backend} | " + " | ".join(cells)
            + f" | {rises}/{len(changes)} | {flats}/{len(changes)} | {sum(errors) / len(errors):.3f} | {cost[0]:.2f} → {cost[1]:.2f} |"
        )
    return lines


def _intervals(records: list[dict]) -> list[str]:
    """Per variant, size, backend and budget with interval answers: the share of
    queries answered with an interval, the share of those that contain the
    exact posterior, and their mean width."""
    groups: dict = {}
    for r in records:
        if r.get("interval_keys"):
            groups.setdefault((_variant(r), r["size"], r["backend"], r.get("steps_per_query")), []).append(r)
    if not groups:
        return []
    lines = [
        "", "Interval answers, mean over seeds: the share of queries answered with an interval, the share of those intervals "
        "containing the exact posterior, and their mean width.", "",
        "| variant | size | backend | steps/query | intervals | sound | width |", "|---" * 7 + "|",
    ]
    for (variant, size, backend, spq), runs in sorted(groups.items(), key=lambda item: tuple(str(part) for part in item[0])):
        share = sum(r["interval_keys"] / r["keys"] for r in runs) / len(runs)
        lines.append(
            f"| {variant} | {size} | {backend} | {'' if spq is None else _number(spq)} | {share:.2f} | "
            f"{_mean(runs, 'interval_sound'):.3f} | {_mean(runs, 'interval_width'):.3f} |"
        )
    return lines


def _plot(sizes, steps, group, height=12) -> list[str]:
    """Error (rows, 0 at the bottom) against log2 steps per query (columns);
    each size draws with its initial, local as 'l' and prior as 'p' at the
    right edge."""
    top = max(
        [_mean(runs, "posterior_error") for size in sizes for spq in steps if (runs := group(size, "pettachainer", spq))]
        + [_mean(runs, "posterior_error") for size in sizes for b in ("local", "prior") if (runs := group(size, b))]
    ) or 1.0
    width = 6
    columns = len(steps) * width + 2 + 2 * len(sizes)
    grid = [[" "] * columns for _ in range(height + 1)]

    def put(value, column, mark):
        row = height - round(value / top * height)
        grid[row][column] = mark if grid[row][column] == " " else "*"

    for size in sizes:
        mark = size[0] if len(size) == 1 else size[-1].upper()
        for index, spq in enumerate(steps):
            if runs := group(size, "pettachainer", spq):
                put(_mean(runs, "posterior_error"), index * width + width // 2, mark)
    for offset, size in enumerate(sizes):
        for backend in ("local", "prior"):
            if runs := group(size, backend):
                put(_mean(runs, "posterior_error"), len(steps) * width + 1 + 2 * offset, backend[0])
    rows = [f"{top * (height - i) / height:5.3f} |" + "".join(row) for i, row in enumerate(grid)]
    axis = "      +" + "-" * columns
    labels = "       " + "".join(f"{_number(spq):^{width}}" for spq in steps) + " " + " ".join(s[:1] for s in sizes)
    legend = "       steps per query (log scale); marks: " + ", ".join(f"{s}={s[0] if len(s) == 1 else s[-1].upper()}" for s in sizes)
    return rows + [axis, labels, legend, "       right edge: local (l) and prior (p) per size, in size order; * = overlap"]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="supplynet.sweep")
    sub = parser.add_subparsers(dest="command", required=True)
    grid = sub.add_parser("run", help="run the grid in parallel and write JSON")
    grid.add_argument("--backend", choices=("pettachainer", "core"), default="pettachainer")
    grid.add_argument("--backend-class", metavar="MODULE:CLASS", help="a reasoner from outside the harness, run at every budget; it replaces --backend")
    grid.add_argument("--backend-path", action="append", default=[], metavar="DIR", help="a directory to import --backend-class from (repeatable)")
    grid.add_argument("--backend-arg", action="append", default=[], metavar="KEY=VALUE", help="a keyword argument of --backend-class (repeatable)")
    grid.add_argument("--backend-label", help="the grid's name for --backend-class (default: the class name)")
    grid.add_argument("--no-baselines", action="store_true")
    grid.add_argument("--pettachainer-path")
    grid.add_argument("--out", required=True)
    grid.add_argument("--sizes", default="s,m,l,xl")
    grid.add_argument("--seeds", default="1,2")
    grid.add_argument("--seeds-for", action="append", default=["xl=1"], metavar="SIZE=SEEDS", help="seeds of one size (default xl=1)")
    grid.add_argument("--steps-per-query", default="0.25,0.5,1,2,4,8,16")
    grid.add_argument("--window", type=int, default=8)
    grid.add_argument("--history", type=int, default=20)
    grid.add_argument("--rounds", type=int, default=10)
    grid.add_argument("--evidence-k", type=float, default=5)
    grid.add_argument("--jobs", type=int, default=16)
    grid.add_argument("--reserve-gb", type=float, default=8, help="start a run only while this much memory is available")
    grid.add_argument("--memory-kb", type=int, default=16_000_000, help="address-space limit per run (ulimit -v)")
    grid.add_argument("--timeout", type=float, default=1200, help="seconds per run")
    show = sub.add_parser("report", help="markdown tables and an ASCII plot from a grid's JSON")
    show.add_argument("path")
    show.add_argument("--anytime", action="store_true", help="add the anytime table per variant, size and budgeted backend, and interval answers")
    args = parser.parse_args(argv)
    if args.command == "run":
        if args.backend == "pettachainer" and not args.backend_class and not args.pettachainer_path:
            parser.error("--pettachainer-path is required for pettachainer")
        run(args)
    else:
        print(report(json.loads(Path(args.path).read_text())["records"], anytime=args.anytime))


if __name__ == "__main__":
    main()
