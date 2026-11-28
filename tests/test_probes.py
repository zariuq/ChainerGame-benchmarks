import importlib.util
import itertools
import json
import random
import subprocess
import sys
import unittest
from pathlib import Path

from probes import explaining_away, shared_evidence, statements
from probes.backends import Floor, Independent, Oracle
from probes.cli import qualify, root_priors
from probes.game import GameConfig, run_game
from probes.world import Observation, Period, Variable, World

SRC = str(Path(__file__).resolve().parents[1] / "src")


def brute_force(world: World, evidence: dict) -> dict:
    """P(true | evidence) for every variable, over every assignment of every variable."""
    totals, mass = dict.fromkeys(world.vars, 0.0), 0.0
    for bits in itertools.product((False, True), repeat=len(world.vars)):
        values = dict(zip(world.vars, bits))
        if any(values[var] != value for var, value in evidence.items()):
            continue
        p = world.joint(values)
        mass += p
        for var, value in values.items():
            totals[var] += p * value
    return {var: total / mass for var, total in totals.items()}


def two_causes(c1=0.2, c2=0.3, h1=0.8, h2=0.7, leak=0.02) -> World:
    return World(
        (
            Variable("Cause", "c1", "root", given=c1),
            Variable("Cause", "c2", "root", given=c2),
            Variable("Hit", "c1e1", "link", (("Cause", "c1"),), h1, 0.0),
            Variable("Hit", "c2e1", "link", (("Cause", "c2"),), h2, 0.0),
            Variable("Leak", "e1", "root", given=leak),
            Variable("Effect", "e1", "or", (("Hit", "c1e1"), ("Hit", "c2e1"), ("Leak", "e1"))),
        ),
        frozenset({("Cause", "c1"), ("Cause", "c2"), ("Effect", "e1")}),
    )


class WorldTests(unittest.TestCase):
    def test_posterior_matches_brute_force(self):
        rng = random.Random(0)
        for size in ("s", "m"):
            for seed in range(3):
                world = explaining_away.build(random.Random(seed), explaining_away.SIZES[size])
                for _ in range(5):
                    values = explaining_away.sample_case(world, rng)
                    shown = [var for var in world.vars if rng.random() < 0.4]
                    evidence = {var: values[var] for var in shown}
                    exact, check = world.posterior(evidence), brute_force(world, evidence)
                    for var in world.vars:
                        self.assertAlmostEqual(exact[var], check[var], places=12)

    def test_impossible_evidence_is_refused(self):
        world = two_causes(leak=0.0)
        with self.assertRaises(ValueError):
            world.posterior({("Cause", "c1"): False, ("Cause", "c2"): False, ("Effect", "e1"): True})

    def test_variables_follow_their_parents(self):
        with self.assertRaises(ValueError):
            World((Variable("Hit", "x", "link", (("Cause", "c1"),), 0.5, 0.0), Variable("Cause", "c1", "root", given=0.5)))
        with self.assertRaises(ValueError):
            Variable("Effect", "e", "or", (("Hit", "x"),))


class ExplainingAwayTests(unittest.TestCase):
    def test_a_present_rival_explains_the_effect_away(self):
        posterior = two_causes().posterior
        alone = posterior({("Effect", "e1"): True})[("Cause", "c1")]
        rival_present = posterior({("Effect", "e1"): True, ("Cause", "c2"): True})[("Cause", "c1")]
        rival_absent = posterior({("Effect", "e1"): True, ("Cause", "c2"): False})[("Cause", "c1")]
        self.assertLess(rival_present, alone)
        self.assertLess(alone, rival_absent)
        # With the rival present the effect is nearly explained: P(e | c1, c2) = 1 - 0.2 * 0.3 * 0.98,
        # P(e | not c1, c2) = 1 - 0.3 * 0.98, so c1 rises only from its prior 0.2 to about 0.25.
        with_c1, without_c1 = 1 - 0.2 * 0.3 * 0.98, 1 - 0.3 * 0.98
        self.assertAlmostEqual(rival_present, 0.2 * with_c1 / (0.2 * with_c1 + 0.8 * without_c1), places=12)

    def test_statements(self):
        # Roots have no rule: their base rates come from the labelled cases.
        self.assertEqual(statements.rules(two_causes()), [
            "(: hit-c1e1 (Implication (Cause c1 $t) (Hit c1e1 $t)) (CTV (STV 0.8 1) (STV 0 1)))",
            "(: hit-c2e1 (Implication (Cause c2 $t) (Hit c2e1 $t)) (CTV (STV 0.7 1) (STV 0 1)))",
            "(: effect-e1 (Implication (Or (Hit c1e1 $t) (Hit c2e1 $t) (Leak e1 $t)) (Effect e1 $t)) (CTV (STV 1 1) (STV 0 1)))",
        ])
        # The nested variant states the same rule with nested binary disjunctions.
        self.assertEqual(
            statements.nested.rules(two_causes())[-1],
            "(: effect-e1 (Implication (Or (Hit c1e1 $t) (Or (Hit c2e1 $t) (Leak e1 $t))) (Effect e1 $t)) (CTV (STV 1 1) (STV 0 1)))",
        )
        self.assertEqual(statements.nested.rules(two_causes())[:2], statements.rules(two_causes())[:2])
        self.assertEqual(statements.complete_predicates(two_causes()), ["Effect"])
        observation = Observation("t1", {("Effect", "e1", "t1"): True, ("Cause", "c2", "t1"): False})
        self.assertEqual(
            statements.observation_facts(observation),
            ["(: effect-e1-t1 (Effect e1 t1) (STV 1 1))", "(: cause-c2-t1 (Cause c2 t1) (STV 0 1))"],
        )
        values = {var: True for var in two_causes().vars}
        labels = statements.resolution_facts(Period("t1", values), observation)
        self.assertEqual(len(labels), len(values) - 2)
        self.assertNotIn("(: effect-e1-t1 (Effect e1 t1) (STV 1 1))", labels)

    def test_the_selection_is_part_of_the_evidence(self):
        # Rounds keep cases whose shown effect signal is true, so conditioning on the
        # selection adds nothing to the shown evidence and the exact posterior stays exact.
        for size in explaining_away.SIZES:
            world = explaining_away.build(random.Random(5), explaining_away.SIZES[size])
            signals = [var for var in world.vars if var in world.observable and var[0] != "Cause"]
            rng = random.Random(9)
            for _ in range(30):
                values = explaining_away.sample_case(world, rng)
                evidence, queries, kinds = explaining_away.case(world, values, rng)
                self.assertTrue(any(evidence[signal] for signal in signals))

    def test_kinds_name_the_shown_rivals(self):
        world = two_causes()
        values = {var: True for var in world.vars}
        for seed in range(20):
            evidence, queries, kinds = explaining_away.case(world, values, random.Random(seed))
            self.assertTrue(queries)
            for cause in queries:
                rival = ("Cause", "c2" if cause[1] == "c1" else "c1")
                expected = "no-rival" if rival not in evidence else ("rival-true" if evidence[rival] else "rival-false")
                self.assertEqual(kinds[cause], expected)


class GameTests(unittest.TestCase):
    def test_the_controls_qualify(self):
        ok, lines = qualify(explaining_away.NAME, ["s", "m"], [1, 2], history=30, rounds=40)
        self.assertTrue(ok, "\n".join(lines))

    def test_independence_is_exact_without_a_shown_rival_at_size_s(self):
        config = GameConfig(size="s", seed=4, rounds=40)
        independent = run_game(config, Independent())
        self.assertEqual(run_game(config, Oracle())["posterior_error"], 0.0)
        self.assertLess(independent["kinds"]["no-rival"]["posterior_error"], 1e-12)
        self.assertGreater(independent["kinds"]["rival-true"]["posterior_error"], 0.05)

    def test_runs_are_deterministic(self):
        def stripped(summary):
            return {key: value for key, value in summary.items() if not key.startswith("ms_") and "seconds" not in key and "rss" not in key}

        config = GameConfig(size="m", seed=3, rounds=10)
        self.assertEqual(stripped(run_game(config, Floor())), stripped(run_game(config, Floor())))

    def test_the_cli_runs_a_control(self):
        done = subprocess.run(
            [sys.executable, "-m", "probes.cli", "run", "--family", "explaining-away", "--backend", "independent", "--rounds", "3"],
            capture_output=True, text=True, timeout=120, env={"PYTHONPATH": SRC, "PATH": "/usr/bin:/bin"},
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        summary = json.loads(done.stdout.strip().splitlines()[-1])
        self.assertEqual((summary["backend"], summary["family"], summary["rounds"]), ("independent", "explaining-away", 3))


class SharedEvidenceTests(unittest.TestCase):
    def test_posterior_matches_brute_force(self):
        world = shared_evidence.build(random.Random(2), shared_evidence.SIZES["s"])
        rng = random.Random(4)
        for _ in range(6):
            values = world.sample(rng)
            evidence, queries, kinds = shared_evidence.case(world, values, rng)
            exact, check = world.posterior(evidence, targets=queries), brute_force(world, evidence)
            for var in queries:
                self.assertAlmostEqual(exact[var], check[var], places=12)

    def test_a_copy_beside_its_report_does_not_move_the_answer(self):
        world = shared_evidence.build(random.Random(2), shared_evidence.SIZES["s"])
        fact, report = ("Fact", "x1"), ("Report", "x1r1")
        copy = next(v.var for v in world.variables if v.predicate == "Copy" and v.parents == (report,))
        alone = world.posterior({report: True}, targets=[fact])[fact]
        self.assertAlmostEqual(world.posterior({report: True, copy: True}, targets=[fact])[fact], alone, places=12)
        # a second, independent report does move it
        other = ("Report", "x1r2")
        self.assertGreater(world.posterior({report: True, other: True}, targets=[fact])[fact], alone + 0.05)

    def test_kinds_name_the_dependence_shown(self):
        world = shared_evidence.build(random.Random(3), shared_evidence.SIZES["m"])
        rng = random.Random(5)
        seen = set()
        for _ in range(60):
            evidence, queries, kinds = shared_evidence.case(world, world.sample(rng), rng)
            seen.update(kinds.values())
            for fact, kind in kinds.items():
                copies = [v.var for v in world.variables if v.predicate == "Copy" and v.var in evidence]
                if kind == "copies":
                    self.assertTrue(copies)
        self.assertEqual(seen, {"independent", "copies", "shared-source"})

    def test_the_controls_qualify_and_independence_is_exact_on_independent_evidence(self):
        ok, lines = qualify(shared_evidence.NAME, ["s", "m"], [1, 2], history=200, rounds=40)
        self.assertTrue(ok, "\n".join(lines))
        independent = run_game(GameConfig(family=shared_evidence.NAME, size="m", seed=2, rounds=40), Independent())
        self.assertLess(independent["kinds"]["independent"]["posterior_error"], 1e-12)
        self.assertGreater(independent["kinds"]["copies"]["posterior_error"], 0.05)


@unittest.skipUnless(importlib.util.find_spec("problog") is not None, "problog is not installed")
class ProblogOnProbesTests(unittest.TestCase):
    def test_counted_roots_give_the_learned_reference(self):
        from supplynet.problog_backend import ProblogBackend

        for family in ("explaining-away", "late-evidence"):
            backend = ProblogBackend(statements, "ddnnf", 60, priors=root_priors, count=True)
            summary = run_game(GameConfig(family=family, size="s", seed=1, rounds=5), backend)
            self.assertEqual(summary["coverage"], 1.0, family)
            self.assertLess(summary["learned_error"], 1e-9, family)


if __name__ == "__main__":
    unittest.main()
