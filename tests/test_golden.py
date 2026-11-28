"""Golden outputs of the existing games, pinned at upstream aa1a07d.

Additive work (new stages, interval answers, outside reasoners) must leave
every existing default unchanged. These tests pin summaries, per-round records,
statements, sampled timelines and the sweep report for configurations taken
from the existing tests.

Time and memory fields are dropped. Floats are compared at 12 significant digits, so a
pin holds on platforms whose math libraries differ in the last place. After a
deliberate change, print the current values with

    PYTHONPATH=src python3 tests/test_golden.py --print
"""

import hashlib
import json
import random
import sys
import unittest

from combinet import game as combinet_game
from combinet.backends import ExactBackend
from conflict import game as conflict_game
from conflict.backends import ReferenceBackend as ConflictReference
from supplynet import game as supplynet_game
from supplynet import scale, sweep
from supplynet.backends import PriorBackend, ReferenceBackend


def _measured(key) -> bool:
    """A field that measures the machine (time or memory), not the game."""
    return isinstance(key, str) and (key.startswith("ms_") or "seconds" in key or "rss" in key)


def canonical(value):
    """Drop time and memory fields, keep key order, and write floats at 12 significant digits."""
    if isinstance(value, dict):
        return {key: canonical(item) for key, item in value.items() if not _measured(key)}
    if isinstance(value, (list, tuple)):
        return [canonical(item) for item in value]
    if isinstance(value, float):
        return format(value, ".12g")
    return value


def digest(value) -> str:
    text = value if isinstance(value, str) else json.dumps(canonical(value))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _game(run_game, config, backend) -> dict:
    rounds = []
    summary = run_game(config, backend, on_round=rounds.append)
    return {"summary": summary, "rounds": rounds}


def _scale_config(**changes):
    return scale.GameConfig(**{"seed": 3, "size": scale.Size(1, 3, 2, 2, 2, 2), "history": 10, "rounds": 10, **changes})


def _scale_backends():
    return (
        ("reference", lambda: ReferenceBackend(scale.Knowledge)),
        ("local", lambda: ReferenceBackend(lambda network, rates: scale.Knowledge(network, rates, local=True), "local")),
        ("prior", lambda: PriorBackend()),
    )


def _sweep_records():
    def record(backend, size, spq, error, coverage=1.0):
        return {
            "backend": backend, "size": size, "seed": 1, "steps_per_query": spq, "posterior_error": error,
            "coverage": coverage, "brier": 0.2, "posterior_brier": 0.1, "ms_per_query": 10.0, "setup_seconds": 1.0,
            "peak_rss_mb": 100.0, "queries_per_round": 10.0, "setup_statements": 800, "statements": 1000,
            "hidden_per_period": 22, "observed_per_period": 30, **vars(scale.SIZES[size]),
        }

    return [
        record("pettachainer", "s", 0.5, 0.2, 0.1),
        record("pettachainer", "s", 1.0, 0.1),
        record("pettachainer", "m", 1.0, 0.05),
        record("pettachainer", "m", 4.0, 0.04),
        record("local", "s", None, 0.15),
        record("prior", "s", None, 0.3),
        record("local", "m", None, 0.12),
        record("prior", "m", None, 0.25),
        record("reference", "s", None, 0.0),
        {"backend": "pettachainer", "size": "m", "seed": 1, "steps_per_query": 2.0, "failed": "timeout"},
    ]


def current_values() -> dict:
    values = {}
    for name, make in _scale_backends():
        values[f"scale-small-{name}"] = digest(_game(scale.run_game, _scale_config(), make()))
        values[f"scale-m3-{name}"] = digest(_game(scale.run_game, scale.GameConfig(seed=1, size=scale.SIZES["m"], rounds=3), make()))
    values["scale-small-budget"] = digest(_game(scale.run_game, _scale_config(steps_per_query=0.5, rounds=4), PriorBackend()))

    rates = scale.Rates()
    rng = random.Random(1)
    network = scale.generate_network(rng, scale.SIZES["m"], rates)
    values["scale-m-rules"] = digest("\n".join(scale.rules(network, rates)))
    variables = [*network.fronts, *network.nodes]
    timeline, previous = [], None
    for index in range(25):
        previous = scale.sample_period(network, rates, rng, f"p{index}", previous)
        timeline.append("".join("1" if previous.values[var] else "0" for var in variables))
    values["scale-m-timeline"] = digest("\n".join(timeline))

    values["sweep-report"] = digest(sweep.report(_sweep_records()))

    for stage, cycle in ((1, "timed"), (2, "timed"), (3, "timed"), (3, "untimed")):
        config = supplynet_game.GameConfig(seed=11, rounds=5, stage=stage, cycle=cycle)
        values[f"stage{stage}-{cycle}-reference"] = digest(_game(supplynet_game.run_game, config, ReferenceBackend()))
        values[f"stage{stage}-{cycle}-prior"] = digest(_game(supplynet_game.run_game, config, PriorBackend()))

    values["conflict-exact"] = digest(_game(conflict_game.run_game, conflict_game.GameConfig(seed=5, size="s", history=20, rounds=4), ConflictReference("exact")))
    values["combinet-exact"] = digest(_game(combinet_game.run_game, combinet_game.GameConfig(seed=3, parents=3, history=30, rounds=4, cases=8), ExactBackend()))
    return values


GOLDEN = {
    "scale-small-reference": "d86b7e3dccf6c2c1",
    "scale-m3-reference": "961db5d27b7503d4",
    "scale-small-local": "54656a4935db81a9",
    "scale-m3-local": "12cdc61b047d1f23",
    "scale-small-prior": "3613a45f281ee853",
    "scale-m3-prior": "3a167be4a3ebe87d",
    "scale-small-budget": "0fe4b346247579f4",
    "scale-m-rules": "de25ad5989a5156c",
    "scale-m-timeline": "06bcfc526e730d11",
    "sweep-report": "fb14dfb8c31686fe",
    "stage1-timed-reference": "24bb8730067c7f24",
    "stage1-timed-prior": "f0cb930871d309a5",
    "stage2-timed-reference": "180e40b53b864710",
    "stage2-timed-prior": "8574f4581277e54f",
    "stage3-timed-reference": "7a5b8a136054ba7d",
    "stage3-timed-prior": "bced7687e107cc45",
    "stage3-untimed-reference": "1effc710403d3599",
    "stage3-untimed-prior": "72e80c40fc48f8d3",
    "conflict-exact": "ffb72ae7c173398e",
    "combinet-exact": "ec405591bbc4f059",
}


class GoldenTests(unittest.TestCase):
    def test_existing_outputs_are_unchanged(self):
        current = current_values()
        self.assertEqual(set(current), set(GOLDEN))
        for name, expected in GOLDEN.items():
            with self.subTest(name=name):
                self.assertEqual(current[name], expected)


if __name__ == "__main__":
    if "--print" in sys.argv:
        for name, value in current_values().items():
            print(f'    "{name}": "{value}",')
    else:
        unittest.main()
