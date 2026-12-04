"""The exact CTV library's round, one phase at a time, timed: where its cost grows with the knowledge base.

A reasoner for the probe harness (``--backend-class ctv_phases:CtvPhases --backend-path ../backends --backend-path <this directory>``) that
answers exactly as ``CtvExactProbes`` does, but runs the steps of ``ctv-round`` as separate calls and writes one JSON
line per round to stderr: each phase's seconds, and the graph's size (nodes, edges, parts, joins, the largest part).
With PHASE_DETAIL set and one BDD part, also the inversions of the part's visit order and the answer step split
into its parts (each step then runs twice, so the round's total is not ctv-round's time).
"""
from __future__ import annotations

import json
import os
import sys
import time

import ctv_round_phases
from ctv_probes_backend import PAIR, CtvExactProbes


class CtvPhases(CtvExactProbes):
    name = "ctv-exact-phases"

    def __init__(self):
        super().__init__()
        ctv_round_phases.install(self.session)

    def beliefs(self, observation, keys, budget) -> dict:
        t = observation.period
        roots = [f"(: root-{p.lower()}-{s}-{t} (Implication (Period {t}) ({p} {s} {t})) (CTV (STV {self._rate((p, s))!r} 1) (STV 0 1)))"
                 for p, s in self.roots]
        phases: dict = {}
        loading = time.perf_counter()
        self._add("kb-rule", roots)
        self._add("kb-observe", [f"(: period-{t} (Period {t}) (STV 1 1))", *self.statements.observation_facts(observation)])
        queries = " ".join(f'({" ".join(key)})' for key in keys)
        phases["load"] = round(time.perf_counter() - loading, 4)
        started = time.perf_counter()
        _, more, sizes = ctv_round_phases.run(self.session, f"({queries})", answer=False)
        phases.update(more)
        if sizes["bdd_parts"] == 1 and os.environ.get("PHASE_DETAIL"):
            sizes["visits"], sizes["inversions"] = ctv_round_phases.order_inversions(self.session)
            sizes["detail"] = ctv_round_phases.answer_detail(self.session, f'({" ".join(keys[0])})')
            self.session.call("(remove-all &g)")  # the detail stored its own atoms; rebuild the round as ctv-round does
            ctv_round_phases.run(self.session, f"({queries})", answer=False)
        reply, phases["answer"] = ctv_round_phases.answer(self.session, f"({queries})")
        total = time.perf_counter() - started
        self.round_seconds.append(total)
        self.session.call(f"(kb-resolve {t})")
        print(json.dumps({"round": t, "seconds": round(total, 3), "phases": phases, **sizes}), file=sys.stderr, flush=True)
        found = {m.group(1): float(m.group(2)) for m in PAIR.finditer(reply)}
        return {key: found[q] for key, q in zip((tuple(k) for k in keys), (f'({" ".join(key)})' for key in keys)) if q in found and found[q] == found[q]}
