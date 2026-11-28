import random
import unittest

from probes import late_evidence
from probes.late_evidence import RELAY, REPORT, WITNESS, TreeWorld
from probes.world import Variable, World


def tiny() -> TreeWorld:
    """One fault, one witness, one relay and its report."""
    fault = ("Fault", "f1")
    relay = ("Relay", "f1c1d1")
    return TreeWorld(
        (
            Variable(*fault, "root", given=0.3),
            Variable("Witness", "f1w1", "link", (fault,), *WITNESS),
            Variable(*relay, "link", (fault,), *RELAY),
            Variable("Report", "f1c1", "link", (relay,), *REPORT),
        ),
        frozenset({("Witness", "f1w1"), ("Report", "f1c1")}),
    )


class TreePosteriorTests(unittest.TestCase):
    def test_matches_enumeration(self):
        # Every hidden variable is compared; enumeration is exponential, so the worlds stay small.
        two_faults = {"faults": 2, "witnesses": 2, "chains": 2, "depth": 2}
        for size in (late_evidence.SIZES["s"], two_faults):
            for seed in range(3):
                rng = random.Random(seed)
                world = late_evidence.build(rng, size)
                brute = World(world.variables, world.observable)
                for _ in range(4):
                    values = world.sample(rng)
                    evidence = {var: values[var] for var in world.vars if var in world.observable}
                    targets = [var for var in world.vars if var not in world.observable]
                    tree, enumerated = world.posterior(evidence, targets), brute.posterior(evidence, targets)
                    for target in targets:
                        self.assertAlmostEqual(tree[target], enumerated[target], places=10)

    def test_hand_computed_flip(self):
        # P(report false | fault) = 0.98 * 0.05 + 0.02 * 0.95 = 0.068, and 0.932 without the fault.
        world = tiny()
        values = {("Fault", "f1"): False, ("Witness", "f1w1"): True, ("Relay", "f1c1d1"): False, ("Report", "f1c1"): False}
        evidence = {("Witness", "f1w1"): True, ("Report", "f1c1"): False}
        exact = world.posterior(evidence, [("Fault", "f1")])[("Fault", "f1")]
        self.assertAlmostEqual(exact, 0.3 * 0.8 * 0.068 / (0.3 * 0.8 * 0.068 + 0.7 * 0.2 * 0.932), places=12)
        self.assertAlmostEqual(late_evidence.near_posterior(world, values, ("Fault", "f1")), 0.24 / 0.38, places=12)
        _, _, kinds = late_evidence.case(world, values, random.Random(0))
        self.assertEqual(kinds[("Fault", "f1")], "late-contradicts")

    def test_agreeing_report_is_not_a_flip(self):
        world = tiny()
        values = {("Fault", "f1"): True, ("Witness", "f1w1"): True, ("Relay", "f1c1d1"): True, ("Report", "f1c1"): True}
        _, _, kinds = late_evidence.case(world, values, random.Random(0))
        self.assertEqual(kinds[("Fault", "f1")], "late-agrees")

    def test_rejects_compounds(self):
        root = Variable("A", "a", "root", given=0.5)
        with self.assertRaises(ValueError):
            TreeWorld((root, Variable("B", "b", "or", (root.var,))), frozenset())


class GeneratorTests(unittest.TestCase):
    def test_deterministic(self):
        first = late_evidence.build(random.Random(4), late_evidence.SIZES["m"])
        second = late_evidence.build(random.Random(4), late_evidence.SIZES["m"])
        self.assertEqual(first, second)

    def test_selected_cases_flip(self):
        world = late_evidence.build(random.Random(1), late_evidence.SIZES["m"])
        rng = random.Random(2)
        for _ in range(10):
            values = late_evidence.sample_case(world, rng)
            _, queries, kinds = late_evidence.case(world, values, rng)
            self.assertIn("late-contradicts", kinds.values())
            self.assertEqual(set(queries), set(kinds))


if __name__ == "__main__":
    unittest.main()
