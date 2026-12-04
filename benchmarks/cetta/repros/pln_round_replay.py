"""Replay a recorded PLN session (recording_pln.py) and time its first round at several step counts.

Every recorded call before the first (pln-round ...) is sent to a fresh session; then that round runs with each
step count in turn, each in its own fresh session, and the script prints its seconds. Each Derive step pairs the
selected sentence with every belief, so the time shows how the cost of a step grows as the beliefs grow.

    python3 pln_round_replay.py RECORDING [/path/to/cetta] [steps ...]
"""
from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "backends"))
if len(sys.argv) > 2:
    os.environ["CETTA"] = sys.argv[2]

from session import CettaSession  # noqa: E402

ROUND = re.compile(r"^\(pln-round (\S+) (.*) (\d+)\)$")


def main() -> None:
    calls = open(sys.argv[1]).read().splitlines()
    first = next(i for i, call in enumerate(calls) if call.startswith("(pln-round "))
    case, queries, recorded = ROUND.match(calls[first]).groups()
    setup = [c for c in calls[:first] if not c.startswith("(import! ")]
    imports = [c[len("(import! &self "):-1] for c in calls[:first] if c.startswith("(import! ")]
    steps_list = [int(s) for s in sys.argv[3:]] or [4, 8, 16, 32, int(recorded)]
    print(f"round {case}, {queries.count('(') - 1} queries, recorded with {recorded} steps")
    print("steps  seconds  per step")
    for steps in steps_list:
        session = CettaSession(*imports)
        try:
            for call in setup:
                session.call(call)
            started = time.perf_counter()
            session.call(f"(pln-round {case} {queries} {steps})")
            seconds = time.perf_counter() - started
            print(f"{steps:5}  {seconds:7.2f}  {seconds / steps:8.3f}", flush=True)
        finally:
            session.process.kill()


if __name__ == "__main__":
    main()
