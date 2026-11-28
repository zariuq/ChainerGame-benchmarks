import random
import unittest

from probes import decisions
from probes.world import World


class DecisionTests(unittest.TestCase):
    def test_regret_is_the_expected_loss_difference(self):
        spec = {("Fault", "f1"): (0.5, 10.0)}
        # Acting on 0.7 when the exact posterior is 0.3: loss 10 * 0.5 = 5 instead of 10 * 0.3 = 3.
        self.assertAlmostEqual(decisions.regret(("Fault", "f1"), 0.7, 0.3, spec), 2.0)
        self.assertEqual(decisions.regret(("Fault", "f1"), 0.6, 0.9, spec), 0.0)
        # No answer is taken as 1/2, which does not act at threshold 1/2.
        self.assertAlmostEqual(decisions.regret(("Fault", "f1"), None, 0.8, spec), 3.0)

    def test_specs_are_fixed_by_the_world(self):
        world = decisions.build(random.Random(1), decisions.SIZES["s"])
        self.assertEqual(decisions.decisions(world), decisions.decisions(decisions.build(random.Random(1), decisions.SIZES["s"])))
        for threshold, stakes in decisions.decisions(world).values():
            self.assertIn(threshold, decisions.THRESHOLDS)
            self.assertIn(stakes, decisions.STAKES)

    def test_posterior_matches_enumeration(self):
        world = decisions.build(random.Random(2), {"faults": 2, "witnesses": 2, "depth": 2})
        brute = World(world.variables, world.observable)
        rng = random.Random(3)
        for _ in range(4):
            values = world.sample(rng)
            evidence = {var: values[var] for var in world.vars if var in world.observable}
            targets = [var for var in world.vars if var not in world.observable]
            tree, enumerated = world.posterior(evidence, targets), brute.posterior(evidence, targets)
            for target in targets:
                self.assertAlmostEqual(tree[target], enumerated[target], places=10)

    def test_selected_cases_have_a_contested_fault(self):
        world = decisions.build(random.Random(1), decisions.SIZES["s"])
        rng = random.Random(4)
        for _ in range(5):
            values = decisions.sample_case(world, rng)
            _, queries, kinds = decisions.case(world, values, rng)
            self.assertIn("contested", kinds.values())
            self.assertEqual(len(queries), decisions.SIZES["s"]["faults"])
            # Only faults with reports can be contested: near-only faults are settled by definition.
            for fault, kind in kinds.items():
                if int(fault[1][1:]) % 2 == 1:
                    self.assertEqual(kind, "settled")


if __name__ == "__main__":
    unittest.main()
