"""The exact CTV library (../metta/ctv_exact.metta, all MeTTa, run by CeTTa) as a reasoner for the probe families.

An outside reasoner (``--backend-class ctv_probes_backend:CtvExactProbes``). It reads only
what any reasoner reads: the statements of the public view, each case's observed facts, and the labels of resolved
cases. A root has no rule; as the probe worlds define it, a root is true with its base rate, stated as a rule from
the case's ``Period`` fact. The adapter counts each root's base rate from the labels (Laplace) and states, for each
asked case, one ground root rule per root with the current rate, and the case's ``Period`` fact. The library then
answers exactly: trees by messages, other parts by bucket elimination. A case is resolved once answered, so live
cases never pile up.
"""
from __future__ import annotations

import re
import time
from collections import Counter

from probes import statements as case_statements

from session import CettaSession, exact_library

PAIR = re.compile(r'\((\([^()]*\)) ([-+0-9.eE]+|nan|NaN)\)')
CHUNK = 400


class CtvExactProbes:
    name = 'ctv-exact'

    def __init__(self):
        self.session = CettaSession(*exact_library())
        self.statements = case_statements  # a family's game binds its own
        self.round_seconds: list[float] = []

    def _add(self, function: str, items: list[str]) -> None:
        for start in range(0, len(items), CHUNK):
            self.session.call(f'(kb-add-all {function} ({" ".join(items[start:start + CHUNK])}))')

    def begin(self, world, rates, history) -> None:
        # The library infers exactly from stated rates and learns none: a link whose rates the statements leave to
        # learning (masked in the public view, stated with the weak prior) is not something it can interpret.
        if not hasattr(world, 'variables'):  # unknown dependence: premises by their marginals alone
            raise ValueError('the statements give premises by their marginals and leave their dependence unknown, '
                             'and this library needs a joint model with every rate stated')
        learned = getattr(world, 'learned', frozenset())
        unstated = [v.var for v in world.variables if v.kind == 'link' and (v.given is None or v.without is None)]
        if unstated:
            why = ('to learning, which this library does not do' if any(var in learned for var in unstated)
                   else 'unknown, and this library needs every rate')
            raise ValueError(f'the statements leave {len(unstated)} link rates {why}, e.g. {unstated[0]}')
        self.roots = [v.var for v in world.variables if v.kind == 'root']
        self.root_set = set(self.roots)
        self.true, self.cases = Counter(), Counter()
        self._add('kb-rule', self.statements.rules(world))
        for period, observation in history:
            self.resolve(period, observation)

    def _rate(self, var) -> float:
        return (self.true[var] + 1) / (self.cases[var] + 2)

    def beliefs(self, observation, keys, budget) -> dict:
        t = observation.period
        roots = [f'(: root-{p.lower()}-{s}-{t} (Implication (Period {t}) ({p} {s} {t})) (CTV (STV {self._rate((p, s))!r} 1) (STV 0 1)))'
                 for p, s in self.roots]
        self._add('kb-rule', roots)
        self._add('kb-observe', [f'(: period-{t} (Period {t}) (STV 1 1))', *self.statements.observation_facts(observation)])
        queries = [f'({" ".join(key)})' for key in keys]
        started = time.perf_counter()
        reply = self.session.call(f'(ctv-round ({" ".join(queries)}))')
        self.round_seconds.append(time.perf_counter() - started)
        self.session.call(f'(kb-resolve {t})')  # answered: no longer live (a planner's hypothetical cases are never resolved)
        found = {m.group(1): float(m.group(2)) for m in PAIR.finditer(reply)}
        return {key: found[q] for key, q in zip(keys, queries) if q in found and found[q] == found[q]}

    def resolve(self, period, observation) -> None:
        self.told = getattr(self, 'told', {})
        self.told[period.name] = {var: value for var, value in period.labels().items() if var in self.root_set}
        for var, value in self.told[period.name].items():
            self.cases[var] += 1
            self.true[var] += value
        self.session.call(f'(kb-resolve {period.name})')

    def withdraw(self, names) -> None:
        """Forget the labelled cases named: their root labels leave the counts (the library holds no resolved case)."""
        for name in names:
            for var, value in self.told.pop(name, {}).items():
                self.cases[var] -= 1
                self.true[var] -= value

    def summary(self) -> dict:
        n = len(self.round_seconds)
        return {'ctv_exact_mean_round_seconds': round(sum(self.round_seconds) / n, 3) if n else None}

    def close(self) -> None:
        self.session.process.kill()
