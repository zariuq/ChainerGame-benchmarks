"""The answer step of the CTV library on the v-structure copies of ctv_relevance_scaling, split into its parts, with
the CeTTa process's peak memory.

    python3 ctv_answer_detail.py [/path/to/cetta] [count ...]
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "backends"))
if len(sys.argv) > 1:
    os.environ["CETTA"] = sys.argv[1]

import ctv_round_phases  # noqa: E402
from ctv_relevance_scaling import copy  # noqa: E402
from session import CettaSession, exact_library  # noqa: E402


def peak_mib(pid: int) -> int:
    for line in open(f"/proc/{pid}/status"):
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) // 1024
    return -1


def main() -> None:
    counts = [int(c) for c in sys.argv[2:]] or [256, 512, 768, 1024]
    for count in counts:
        session = CettaSession(*exact_library())
        try:
            rules, observed = [], ["(: period (Period t1) (STV 1 1))"]
            for i in range(count):
                r, o = copy("v-structure", i)
                rules += r
                observed += o
            for start in range(0, len(rules), 300):
                session.call(f"(kb-add-all kb-rule ({' '.join(rules[start:start + 300])}))")
            for start in range(0, len(observed), 300):
                session.call(f"(kb-add-all kb-observe ({' '.join(observed[start:start + 300])}))")
            ctv_round_phases.install(session)
            _reply, phases, sizes = ctv_round_phases.run(session, "((A c0 t1))", answer=False)  # build and install
            detail = ctv_round_phases.answer_detail(session, "(A c0 t1)")
            print(count, {"nodes": sizes["nodes"], **detail, "peak_MiB": peak_mib(session.process.pid)}, flush=True)
        finally:
            session.process.kill()


if __name__ == "__main__":
    main()
