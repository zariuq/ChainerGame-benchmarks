"""How lib_pln's PLN.Derive scales with the number of rules sharing an antecedent.

The knowledge is one fact, (Period t), and K rules (Implication (Period t) (R_i t)), as a world's root rates are
stated per case. Modus ponens gives each R_i in one step from the fact. But Derive pairs the step's selected sentence
with every belief, and with each term's prior stated (as the probes state them), the induction rule fires on any
two implications with the same antecedent, so every step also
derives links (Implication (R_i t) (R_j t)) that nothing asked for; those join both queues and are paired in later
steps. Each case is one CeTTa process, timed against importing the library alone, and reports Derive's seconds and
the belief queue's final length: first over K at 16 steps, then over the number of steps at K = 16.

    python3 pln_derive_scaling.py [/path/to/cetta [/path/to/lib_pln]]     (default: $CETTA or cetta, $PLN_DIR/lib_pln)
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backends"))
from session import cetta, lib_pln  # noqa: E402

COUNTS = (2, 4, 8, 16, 32)
STEPS = 16


def program(library: str, k: int, steps: int, run: bool) -> str:
    kb = ["(Sentence ((Period t) (stv 1.0 0.9)) (p))"]
    kb += [f"(Sentence ((Implication (Period t) (R{i} t)) (stv 0.{3 + i % 6} 0.9)) (r{i}))" for i in range(k)]
    # every term's prior, as the probes' glue states one per predicate (the truth functions of induction and
    # abduction read them)
    priors = "(= (STV (Period t)) (stv 1.0 0.9))\n" + "".join(f"(= (STV (R{i} t)) (stv 0.5 0.9))\n" for i in range(k))
    head = f"!(import! &self {library})\n" + priors
    if not run:
        return head + "!(println! (beliefs 0))\n"
    kbs = "(" + " ".join(kb) + ")"
    return head + f"!(let ($tasks $beliefs) (PLN.Derive {kbs} {kbs} {steps} 2000 2000) (println! (beliefs (length $beliefs))))\n"


def run(binary: str, source: str) -> tuple[float, int]:
    with tempfile.NamedTemporaryFile("w", suffix=".metta", delete=False, dir=os.environ.get("REPRO_TMP")) as handle:
        handle.write(source)
        path = handle.name
    try:
        started = time.perf_counter()
        out = subprocess.run([binary, "--lang", "petta", path], capture_output=True, text=True, check=True, timeout=3600).stdout
        found = re.findall(r"\(beliefs (\d+)\)", out)
        return time.perf_counter() - started, int(found[-1]) if found else -1
    finally:
        os.unlink(path)


def main(argv: list[str]) -> None:
    binary = argv[0] if argv else cetta()
    library = argv[1] if len(argv) > 1 else lib_pln()
    base = min(run(binary, program(library, 0, 0, False))[0] for _ in range(2))
    print(f"rules  steps  seconds  beliefs at the end  (library import {base:.2f} s, subtracted)")
    cases = [(k, STEPS) for k in COUNTS] + [(16, steps) for steps in (32, 64, 128, 256)]
    for k, steps in cases:
        seconds, beliefs = min(run(binary, program(library, k, steps, True)) for _ in range(2))
        print(f"{k:5}  {steps:5}  {seconds - base:7.2f}  {beliefs:7}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
