"""Canaries: what reaches a reasoner must hold nothing the scorer keeps."""

import unittest

from probes import credal, invariance, probing
from probes.backends import Oracle
from probes.game import FAMILIES, GameConfig, run_game
from supplynet.game import Bounded
from supplynet.outside import Outside

GOLD = ("core", "concepts", "changed", "earlier", "index", "studied")  # what a family's world keeps for the scorer


class GoldCanary:
    """Records what it is given; answers nothing."""

    name = "gold-canary"

    def begin(self, world, rates, history):
        self.world, self.rates = world, rates

    def beliefs(self, observation, keys, budget):
        return {}

    def resolve(self, period, observation):
        pass


class DecisionCanary(GoldCanary):
    def __init__(self):
        self.received = 0

    def decisions(self, specification):
        self.received += len(specification)


def _smallest(family: str) -> str:
    """A family's smallest size: ``s`` where it has one, else its first (the treewidth ladder's ``w2``)."""
    sizes = FAMILIES[family].SIZES
    return "s" if "s" in sizes else next(iter(sizes))


class PublicViewTests(unittest.TestCase):
    def assert_public(self, world, rates, family):
        self.assertIsNone(rates, family)
        learned = getattr(world, "learned", frozenset())
        for variable in world.variables:
            if variable.kind == "root":
                self.assertIsNone(variable.given, (family, variable.var))
            if variable.kind == "link" and variable.var in learned:
                self.assertEqual((variable.given, variable.without), (None, None), (family, variable.var))
        for name in GOLD:
            self.assertFalse(hasattr(world, name), (family, name))
        with self.assertRaises(TypeError):  # no posterior can be computed from it
            world.posterior({}, targets=[world.vars[-1]])

    def test_every_family_gives_reasoners_the_public_view(self):
        for family in FAMILIES:
            canary = GoldCanary()
            run_game(GameConfig(family=family, size=_smallest(family), seed=1, history=5, rounds=2), Outside(canary))
            self.assert_public(canary.world, canary.rates, family)

    def test_the_oracle_still_reads_the_whole_world(self):
        for family in FAMILIES:
            summary = run_game(GameConfig(family=family, size=_smallest(family), seed=1, history=5, rounds=3), Oracle())
            self.assertLess(summary["posterior_error"], 1e-12, family)

    def test_lures_show_everything_shown(self):
        canary = GoldCanary()
        run_game(GameConfig(family="lures", size="s", seed=1, history=5, rounds=1), Outside(canary))
        shown = {var for var in canary.world.vars if var[0] in ("Effect", "Note")}
        self.assertTrue(shown <= canary.world.observable)  # a lure is not told apart from the core by what shows

    def test_probing_gives_the_public_view(self):
        canary = GoldCanary()
        probing.run_game(probing.GameConfig(size="s", seed=1, history=5, rounds=1), Outside(canary))
        self.assert_public(canary.world, canary.rates, "probing")

    def test_decisions_reach_an_outside_reasoner(self):
        received = []
        for wrap in (False, True):
            canary = DecisionCanary()
            run_game(GameConfig(family="decisions", size="s", seed=1, history=3, rounds=2), Outside(canary) if wrap else canary)
            received.append(canary.received)
        self.assertEqual(received[0], received[1])
        self.assertGreater(received[0], 0)
        self.assertFalse(hasattr(Outside(GoldCanary()), "decisions"))  # offered only when the reasoner offers it

    def test_credal_reasoners_get_no_certificates(self):
        canary = GoldCanary()
        canary.statements = None
        credal.run_game(credal.GameConfig(rounds=4), Outside(canary))
        for problems in (canary.world, canary.statements.problems):
            self.assertTrue(all(problem.certificates == () for problem in problems.by_name.values()))

    def test_invariance_compares_interval_endpoints(self):
        moved = invariance.compare({"x": Bounded(0.5, 0.0, 1.0)}, {"x": Bounded(0.5, 0.49, 0.51)})
        self.assertEqual(moved["keys_differing"], 1)
        self.assertAlmostEqual(moved["max_difference"], 0.49)



class LearnedReferenceTests(unittest.TestCase):
    def test_learned_reference(self):
        from probes.backends import LearnedOracle

        config = GameConfig(family="explaining-away", size="s", seed=1, rounds=10)
        learned = run_game(config, LearnedOracle())
        self.assertLess(learned["learned_error"], 1e-12)
        self.assertGreater(learned["posterior_error"], 0.0)  # the counted base rates are not the true ones

        class AroundTheLearned(LearnedOracle):
            name = "around-the-learned"

            def beliefs(self, observation, keys, budget):
                return {key: Bounded(v, max(0.0, v - 1e-6), min(1.0, v + 1e-6)) for key, v in super().beliefs(observation, keys, budget).items()}

        summary = run_game(config, AroundTheLearned())
        self.assertEqual(summary["interval_sound_learned"], 1.0)
        self.assertLess(summary["interval_sound"], 1.0)  # narrow around the learned model, it misses the true one

    def test_no_learned_reference_where_roots_are_not_the_hidden_part(self):
        for family in ("regime", "concepts"):
            summary = run_game(GameConfig(family=family, size=_smallest(family), seed=1, rounds=3), Oracle())
            self.assertNotIn("learned_error", summary)


if __name__ == "__main__":
    unittest.main()
