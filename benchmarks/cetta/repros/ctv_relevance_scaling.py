"""The exact CTV library's time for one query as irrelevant, independent copies of a small network are added.

Each copy i is a v-structure, A_i and B_i true with rates 0.3 and 0.4, and D_i caused by both together:
P(D_i | A_i and B_i) = 0.9, otherwise 0.1. Every D_i is observed true; the one query is A_0. The copies share
nothing, so the answer is the same for any number of copies, P(A_0 | D_0) = 0.126 / 0.196 = 9/14, and an engine that
reads only what the query depends on takes the same time for every count. Each copy has a node with two parents,
so the library's walk records a join; the control uses chains (A_i -> D_i), which are trees, and has none.

    python3 ctv_relevance_scaling.py [/path/to/cetta]

prints, per count, the seconds of one ctv-round, its answer, the graph's size and its three slowest phases.
"""
from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "backends"))
if len(sys.argv) > 1:
    os.environ["CETTA"] = sys.argv[1]

import ctv_round_phases  # noqa: E402
from session import CettaSession, exact_library  # noqa: E402

COUNTS = {"v-structure": (1, 16, 64, 256, 1024, 2048), "chain": (1, 16, 64, 256, 1024)}
ANSWER = re.compile(r"\(\(A c0 t1\) ([-+0-9.eE]+)\)")
EXPECTED = {"v-structure": 0.126 / 0.196, "chain": 0.3 * 0.9 / (0.3 * 0.9 + 0.7 * 0.1)}


def copy(shape: str, i: int) -> tuple[list[str], list[str]]:
    rules = [f"(: ra{i} (Implication (Period t1) (A c{i} t1)) (CTV (STV 0.3 1) (STV 0 1)))"]
    if shape == "v-structure":
        rules += [f"(: rb{i} (Implication (Period t1) (B c{i} t1)) (CTV (STV 0.4 1) (STV 0 1)))",
                  f"(: rd{i} (Implication (And (A c{i} t1) (B c{i} t1)) (D c{i} t1)) (CTV (STV 0.9 1) (STV 0.1 1)))"]
    else:
        rules += [f"(: rd{i} (Implication (A c{i} t1) (D c{i} t1)) (CTV (STV 0.9 1) (STV 0.1 1)))"]
    return rules, [f"(: od{i} (D c{i} t1) (STV 1 1))"]


def one(shape: str, count: int):
    session = CettaSession(*exact_library())
    try:
        rules, observed = [], ["(: period (Period t1) (STV 1 1))"]
        for i in range(count):
            r, o = copy(shape, i)
            rules += r
            observed += o
        for start in range(0, len(rules), 300):
            session.call(f"(kb-add-all kb-rule ({' '.join(rules[start:start + 300])}))")
        for start in range(0, len(observed), 300):
            session.call(f"(kb-add-all kb-observe ({' '.join(observed[start:start + 300])}))")
        ctv_round_phases.install(session)
        started = time.perf_counter()
        reply, phases, sizes = ctv_round_phases.run(session, "((A c0 t1))")
        seconds = time.perf_counter() - started
        found = ANSWER.search(reply)
        return seconds, float(found.group(1)) if found else float("nan"), phases, sizes
    finally:
        session.process.kill()


def main() -> None:
    print("shape          copies   seconds   answer      expected   nodes  parts  largest  slowest phases")
    for shape in ("v-structure", "chain"):
        for count in COUNTS[shape]:
            seconds, answer, phases, sizes = one(shape, count)
            top = ", ".join(f"{k} {v:.3f}" for k, v in sorted(phases.items(), key=lambda kv: -kv[1])[:3])
            print(f"{shape:13} {count:7}  {seconds:8.3f}   {answer:.6f}   {EXPECTED[shape]:.6f}   {sizes['nodes']:5}  "
                  f"{sizes['parts']:5}  {sizes['largest_part']:7}  {top}", flush=True)


if __name__ == "__main__":
    main()
