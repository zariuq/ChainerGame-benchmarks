"""Patrick Hammer's PLN (trueagi-io/PLN lib_pln, as published) on the capability probes, run by the CeTTa CLI.

An outside reasoner for the probe families (``--backend-class pln_probes_backend:PatrickPLN``).
The MeTTa glue is ../pln/pln_probes.metta. Term priors are each variable's base rate in the labelled cases before
the first round (Laplace), which lib_pln's inversion and deduction read. A round derives over the case's rule
instances and observed facts for the round's budget times ``steps_per_budget`` steps, and answers each query with
its most confident belief when that confidence is above 0.
"""
from __future__ import annotations

import re
import time
from collections import Counter

from probes import statements as case_statements

LEARNED = re.compile(r'^\(: (\S+) \(Implication \((\w+) (\w+) \$t\) \((\w+) (\w+) \$t\)\) \(CTV \(STV \S+ ([0-9.eE-]+)\)')

from session import WORKSPACE, CettaSession, lib_pln

GLUE = str(WORKSPACE / "pln" / "pln_probes")
ANSWER = re.compile(r"\((\([^()]*\)) ([-+0-9.eE]+) ([-+0-9.eE]+)\)")
CHUNK = 300


class PatrickPLN:
    name = "pln-published"

    def __init__(self, library: str | None = None, steps_per_budget: float = 1.0, name: str | None = None,
                 queues: int | None = None):
        # queues: a floor for both of PLN.Derive's queue sizes (the glue's default is twice the round's knowledge,
        # at least the library's defaults), to run PLN without evicting its own conclusions.
        if name:
            self.name = name
        self.steps_per_budget, self.library, self.queues = steps_per_budget, library or lib_pln(), queues
        self._start()

    def _start(self) -> None:
        self.session = CettaSession(self.library, GLUE)
        if self.queues:
            self.session.call(f"(pln-set-queue-floor {int(self.queues)})")
        self.statements = case_statements  # a family's game may bind its own
        self.round_seconds: list[float] = []
        self.confidences: list[float] = []

    def _add(self, function: str, items: list[str]) -> None:
        items = [item.replace("(STV ", "(TV ") for item in items]
        for start in range(0, len(items), CHUNK):
            self.session.call(f"(pln-add-all {function} ({' '.join(items[start:start + CHUNK])}))")

    def begin(self, world, rates, history) -> None:
        self.started = (world, rates, list(history))  # the ledger: what it was told, to rebuild from
        rules = list(self.statements.rules(world))
        if not rules and getattr(world, "layers", ()):
            # No rule names how the later layer follows the earlier one: the adapter proposes one candidate rule
            # from each variable of a lower layer to each of a higher, with a weak prior, for PLN to learn.
            layer = dict(world.layers)
            for cause in [v.var for v in world.variables if layer.get(v.predicate, -1) == 0]:
                for target in [v.var for v in world.variables if layer.get(v.predicate, -1) > 0]:
                    rules.append(f"(: hyp-{cause[1]}-{target[1]} (Implication ({cause[0]} {cause[1]} $t) ({target[0]} {target[1]} $t)) "
                                 f"(CTV (STV 0.5 0.02) (STV 0.5 0.02)))")
        # A rule stated with a confidence below 1 is learned from the labelled instances of its antecedent.
        self.learned = [(m.group(1), (m.group(2), m.group(3)), (m.group(4), m.group(5)))
                        for m in map(LEARNED.match, rules) if m and float(m.group(6)) < 1]
        self._add("pln-rule", rules)
        for period, _ in history:
            self._learn(period)
        if not hasattr(world, "vars"):  # no labelled cases: no base rates to state
            return
        true, cases = Counter(), Counter()
        for period, _ in history:
            for var, value in period.labels().items():
                cases[var] += 1
                true[var] += value
        for (predicate, subject) in world.vars:
            rate = (true[(predicate, subject)] + 1) / (cases[(predicate, subject)] + 2)
            self.session.call(f"(pln-prior {predicate} {subject} {rate:.6g})")

    def beliefs(self, observation, keys, budget) -> dict:
        self._add("pln-fact", self.statements.observation_facts(observation))
        queries = [f"({' '.join(key)})" for key in keys]
        steps = max(1, round(budget * self.steps_per_budget))
        started = time.perf_counter()
        reply = self.session.call(f"(pln-round {observation.period} ({' '.join(queries)}) {steps})")
        self.round_seconds.append(time.perf_counter() - started)
        best = {m.group(1): (float(m.group(2)), float(m.group(3))) for m in ANSWER.finditer(reply)}
        answers = {}
        for key, query in zip(keys, queries):
            if query in best and best[query][1] > 0:
                answers[key] = min(1.0, max(0.0, best[query][0]))
                self.confidences.append(best[query][1])
        return answers

    def _learn(self, period) -> None:
        labels = period.labels()
        for name, antecedent, consequent in self.learned:
            if labels.get(antecedent) is True and consequent in labels:
                self.session.call(f"(pln-learn {name} {int(labels[consequent])})")

    def resolve(self, period, observation) -> None:
        self.started[2].append((period, observation))
        self._learn(period)

    def withdraw(self, names) -> None:
        """Forget the labelled cases named. PLN's revised truth values cannot be un-revised, so the adapter keeps
        what it was told (a ledger) and rebuilds PLN's state from the rest."""
        names = set(names)
        world, rates, told = self.started
        self.session.process.kill()
        self._start()
        self.begin(world, rates, [(period, observation) for period, observation in told if period.name not in names])

    def summary(self) -> dict:
        n = len(self.confidences)
        return {"answers": n, "mean_confidence": round(sum(self.confidences) / n, 4) if n else None}

    def close(self) -> None:
        self.session.process.kill()
