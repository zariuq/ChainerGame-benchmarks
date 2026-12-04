"""SupplyNet backend whose reasoning is all MeTTa (../metta/ctv_exact.metta), run by the CeTTa CLI.

Python passes the harness's MeTTa statements to a CeTTa session and reads the answers back. Translation,
the dependency graph, the variable order, the split into parts and the conditioning are in the MeTTa library.
"""
from __future__ import annotations

import json
import os
import re
import time

from supplynet import scale

from session import CettaSession, exact_library

PAIR = re.compile(r'\((\([^()]*\)) ([-+0-9.eE]+|nan|NaN)\)')
CHUNK = 400  # statements per call


class CtvExactBackend:
    name = 'ctv-exact'

    def __init__(self):
        self.session = CettaSession(*exact_library(), record=os.environ.get('CTV_RECORD'))
        if os.environ.get('CTV_IGNORE_EVIDENCE') == '1':  # diagnostic: prior marginals
            self.name += '-priors'
            self.session.call('(add-atom &kb ignore-evidence)')
        self._answers = open(os.environ['CTV_ANSWERS'], 'w') if os.environ.get('CTV_ANSWERS') else None
        self.round_seconds: list[float] = []

    def _add(self, function: str, statements: list[str]) -> None:
        for start in range(0, len(statements), CHUNK):
            self.session.call(f'(kb-add-all {function} ({" ".join(statements[start:start + CHUNK])}))')

    def begin(self, network, rates, history) -> None:
        self._add('kb-rule', scale.rules(network, rates))
        for period, observation in history:
            self._add('kb-observe', scale.observation_facts(observation))
            self.resolve(period, observation)

    def resolve(self, period, observation) -> None:
        self._add('kb-label', scale.resolution_facts(period, observation))
        self.session.call(f'(kb-resolve {period.name})')

    def beliefs(self, observation, keys, budget) -> dict:
        self._add('kb-observe', scale.observation_facts(observation))
        queries = [f'({" ".join(key)})' for key in keys]
        started = time.perf_counter()
        reply = self.session.call(f'(ctv-round ({" ".join(queries)}))')
        self.round_seconds.append(time.perf_counter() - started)
        found = {m.group(1): float(m.group(2)) for m in PAIR.finditer(reply)}
        if self._answers:
            self._answers.write(json.dumps(sorted(found.items())) + '\n')
            self._answers.flush()
        return {key: found[q] for key, q in zip(keys, queries) if q in found}

    def summary(self) -> dict:
        return {'ctv_exact_round_seconds': [round(s, 3) for s in self.round_seconds]}
