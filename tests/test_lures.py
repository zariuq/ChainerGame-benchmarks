import random
import unittest

from probes import explaining_away, lures, statements
from probes.world import World


class LureTests(unittest.TestCase):
    def test_sizes_are_ratios_of_the_core(self):
        for size, factor in (("s", 10), ("m", 100)):
            world = lures.build(random.Random(1), lures.SIZES[size])
            self.assertGreaterEqual(len(world.variables), factor * len(world.core.variables))
            self.assertLess(len(world.variables), factor * len(world.core.variables) + 6)

    def test_core_and_cases_match_explaining_away(self):
        # The lures are drawn from a derived generator, so the game's stream is untouched.
        for seed in (1, 2):
            world = lures.build(random.Random(seed), lures.SIZES["m"])
            self.assertEqual(world.core, explaining_away.build(random.Random(seed), explaining_away.SIZES["s"]))
            a, b = random.Random(seed + 10), random.Random(seed + 10)
            values = lures.sample_case(world, a)
            self.assertEqual(values, explaining_away.sample_case(world.core, b))
            evidence, queries, kinds = lures.case(world, values, a)
            core_evidence, core_queries, core_kinds = explaining_away.case(world.core, values, b)
            self.assertEqual((queries, kinds), (core_queries, core_kinds))
            self.assertEqual({var: evidence[var] for var in core_evidence}, core_evidence)
            self.assertEqual(set(evidence) - set(core_evidence), set(world.shown))
            self.assertEqual(a.random(), b.random())

    def test_lures_leave_the_posterior_unchanged(self):
        # Against enumeration over the core with one dead end and one lure
        # component and its shown effect (enumeration is exponential, so one of
        # each): the dead end is barren and the lure disconnected.
        world = lures.build(random.Random(3), lures.SIZES["s"])
        core = set(world.core.vars)
        dead_end = [v for v in world.variables if v.predicate == "Relay" and v.subject.startswith("d3r")]
        lure = [v for v in world.variables if v.subject in ("l1a", "l1b", "l1")]
        self.assertEqual((len(dead_end), len(lure)), (lures.CHAIN, 5))
        part = World(tuple(v for v in world.variables if v.var in core) + tuple(dead_end) + tuple(lure),
                     world.core.observable | {("Effect", "l1")})
        rng = random.Random(4)
        for _ in range(4):
            values = lures.sample_case(world, rng)
            evidence, queries, _ = lures.case(world, values, rng)
            shown = {var: value for var, value in evidence.items() if var in core or var == ("Effect", "l1")}
            exact = part.posterior(shown, queries)
            for query in queries:
                self.assertAlmostEqual(world.posterior(evidence, queries)[query], exact[query], places=12)

    def test_history_labels_the_core_only(self):
        world = lures.build(random.Random(1), lures.SIZES["s"])
        values = world.sample(random.Random(2))
        self.assertEqual(set(values), set(world.core.vars))
        self.assertEqual(world.observable, world.core.observable)

    def test_statements_carry_the_lures(self):
        world = lures.build(random.Random(1), lures.SIZES["s"])
        rules = statements.rules(world)
        self.assertTrue(any("(Relay d" in rule for rule in rules))
        self.assertTrue(any("(Effect l" in rule for rule in rules))
        self.assertEqual(statements.complete_predicates(world), ["Effect"])


if __name__ == "__main__":
    unittest.main()


class FarChainTests(unittest.TestCase):
    def test_far_reports_are_relevant_and_dead_ends_are_not(self):
        world = lures.build(random.Random(1), lures.SIZES["s-far"])
        reports = [var for var in world.core.observable if var[0] == "Report"]
        self.assertEqual(len(reports), 2)
        rng = random.Random(2)
        moved = 0
        for _ in range(10):
            values = lures.sample_case(world, rng)
            evidence, queries, _ = lures.case(world, values, rng)
            exact = world.posterior(evidence, queries)
            core_only = world.core.posterior({v: x for v, x in evidence.items() if v in set(world.core.vars)}, queries)
            for query in queries:
                self.assertAlmostEqual(exact[query], core_only[query], places=12)  # the lures stay irrelevant
            plain = World(tuple(v for v in world.core.variables if v.predicate not in ("Relay", "Report")), frozenset())
            without = {var: value for var, value in evidence.items() if var in set(plain.vars)}
            without_reports = plain.posterior(without, queries)
            moved += any(abs(exact[q] - without_reports[q]) > 0.05 for q in queries)
        self.assertGreater(moved, 0)  # the far reports move the answers

    def test_far_without_lures_is_the_core(self):
        world = lures.build(random.Random(1), lures.SIZES["far"])
        self.assertEqual(set(world.vars), set(world.core.vars))
        self.assertTrue(any("(Report f" in rule for rule in statements.rules(world)))
