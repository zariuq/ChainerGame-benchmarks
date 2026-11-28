import random
import unittest

from probes import probing
from probes.backends import Oracle


def every_policy(world, shown, depth):
    """Every deterministic policy from ``shown``: a final action now, or an unrun probe and a policy per outcome."""
    for location in probing.locations(world):
        yield probing.Node(action=location[1])
    yield probing.Node(action="escalate")
    if depth >= probing.DEPTH:
        return
    for probe in probing.probes(world):
        if probe in shown:
            continue
        for on_true in every_policy(world, {**shown, probe: True}, depth + 1):
            for on_false in every_policy(world, {**shown, probe: False}, depth + 1):
                yield probing.Node(probe=probe, then={True: on_true, False: on_false})


class ProbingTests(unittest.TestCase):
    def exact(self, world):
        return lambda shown: world.posterior(shown, targets=[*probing.locations(world), *probing.probes(world)])

    def test_expectimax_is_the_best_policy(self):
        for seed in (1, 2):
            world = probing.build(random.Random(seed), probing.SIZES["s"])
            best = max(probing.expected_utility(world, policy) for policy in every_policy(world, {}, 0))
            self.assertAlmostEqual(probing.expected_utility(world, probing.plan(world, self.exact(world))), best, places=12)

    def test_one_probe_never_pays_and_two_do(self):
        for size in ("s", "m", "l"):
            world = probing.build(random.Random(3), probing.SIZES[size])
            best = probing.plan(world, self.exact(world))
            myopic = probing.plan(world, self.exact(world), myopic=True)
            self.assertEqual(probing.size_of(best), 2)
            self.assertEqual({best.probe, best.then[True].probe, best.then[False].probe} & {("Reading", "side1"), ("Reading", "level1")},
                             {("Reading", "side1"), ("Reading", "level1")})
            self.assertEqual(probing.size_of(myopic), 0)
            self.assertGreater(probing.expected_utility(world, best), -probing.ESCALATE)

    def test_regret_of_exact_beliefs_is_zero(self):
        summary = probing.run_game(probing.GameConfig(size="m", seed=1, rounds=5), Oracle())
        self.assertLess(summary["regret"], 1e-12)
        self.assertEqual(summary["probes_per_round"], 2)
        myopic = probing.run_game(probing.GameConfig(size="m", seed=1, rounds=5, planner="myopic"), Oracle())
        self.assertAlmostEqual(myopic["regret"], summary["best_value"] + probing.ESCALATE, places=9)

    def test_each_hypothetical_is_its_own_case(self):
        asked = []

        class Recording(Oracle):
            def beliefs(self, observation, keys, budget):
                asked.append(observation.period)
                return super().beliefs(observation, keys, budget)

        probing.run_game(probing.GameConfig(size="s", seed=1, rounds=2), Recording())
        self.assertEqual(len(asked), len(set(asked)))
        self.assertTrue(all("-" in name for name in asked))


if __name__ == "__main__":
    unittest.main()
