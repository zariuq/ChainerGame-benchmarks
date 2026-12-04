"""How lib_pln's queue operations scale with the queue's length.

PLN.Derive keeps its task and belief queues as plain lists. Each step merges the step's derivations into both with
ConcatUnique, which pushes one item at a time with PushUnique: a membership scan, then an append that copies the
list. A full queue is trimmed by LimitSize, which finds the lowest-priority item with a scan, removes it with another
scan, and measures the list's length again, once per item removed. So merging m new items into n costs about m * n,
and trimming d items from n costs about d * n. With queues large enough not to evict, each step merges about as
many derivations as there are beliefs, so a step costs about B^2.

Each case runs in its own CeTTa process and is timed against the same program without the operation:
- concat: ConcatUnique of n distinct sentences with n new ones;
- limit: LimitSize of 2n sentences down to n.

    python3 pln_queue_scaling.py [/path/to/cetta [/path/to/lib_pln]]     (default: $CETTA or cetta, $PLN_DIR/lib_pln)
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backends"))
from session import cetta, lib_pln  # noqa: E402

SIZES = (125, 250, 500, 1000)


def sentences(start: int, count: int) -> str:
    return " ".join(f"(Sentence ((Implication (P a{i}) (Q a{i})) (stv 0.9 {0.5 + (i % 400) / 1000:.3f})) (s{i}))"
                    for i in range(start, start + count))


def program(library: str, op: str, n: int, run_op: bool) -> str:
    head = f"!(import! &self {library})\n"
    if op == "concat":
        body = f"(length (ConcatUnique ({sentences(0, n)}) ({sentences(n, n)})))" if run_op else f"(length ({sentences(0, n)} {sentences(n, n)}))"
    else:
        body = f"(length (LimitSize ({sentences(0, 2 * n)}) {n}))" if run_op else f"(length ({sentences(0, 2 * n)}))"
    return head + f"!{body}\n"


def run(binary: str, source: str) -> float:
    with tempfile.NamedTemporaryFile("w", suffix=".metta", delete=False, dir=os.environ.get("REPRO_TMP")) as handle:
        handle.write(source)
        path = handle.name
    try:
        started = time.perf_counter()
        subprocess.run([binary, "--lang", "petta", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=3600)
        return time.perf_counter() - started
    finally:
        os.unlink(path)


def main(argv: list[str]) -> None:
    binary = argv[0] if argv else cetta()
    library = argv[1] if len(argv) > 1 else lib_pln()
    print("op      n      seconds   ratio to previous n")
    for op in ("concat", "limit"):
        previous = None
        for n in SIZES:
            base = min(run(binary, program(library, op, n, False)) for _ in range(2))
            full = min(run(binary, program(library, op, n, True)) for _ in range(2))
            cost = full - base
            ratio = f"{cost / previous:.2f}" if previous else "-"
            print(f"{op:7} {n:5}  {cost:8.3f}   {ratio}", flush=True)
            previous = cost


if __name__ == "__main__":
    main(sys.argv[1:])
