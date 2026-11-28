import random
import unittest

from probes import treewidth
from probes.backends import Floor, Independent, Oracle
from probes.game import GameConfig, run_game
from probes.world import World


class EliminationTests(unittest.TestCase):
    def test_elimination_is_enumeration_on_small_grids(self):
        for seed in (1, 2, 3):
            world = treewidth.build(random.Random(seed), {"rows": 2, "columns": 3})
            values = world.sample(random.Random(seed + 10))
            evidence, queries, _ = treewidth.case(world, values, random.Random(0))
            exact = World.posterior(world, evidence, targets=queries)
            for var, p in treewidth.eliminate(world, evidence, queries).items():
                self.assertAlmostEqual(p, exact[var], places=12)
            more = {**evidence, ("Leak", "r2c2"): True}
            exact = World.posterior(world, more, targets=[("Cell", "r1c2"), ("Hit", "up-r2c1")])
            for var, p in treewidth.eliminate(world, more, [("Cell", "r1c2"), ("Hit", "up-r2c1")]).items():
                self.assertAlmostEqual(p, exact[var], places=12)

    def test_impossible_evidence_is_refused(self):
        world = treewidth.build(random.Random(1), {"rows": 2, "columns": 2})
        with self.assertRaises(ValueError):
            treewidth.eliminate(world, {("Cell", "r1c1"): True, ("Hit", "left-r1c2"): True, ("Cell", "r1c2"): False}, [("Cell", "r2c1")])

    def test_the_width_climbs_with_the_rows(self):
        widths = []
        for size in ("w2", "w4", "w8"):
            world = treewidth.build(random.Random(1), treewidth.SIZES[size])
            values = world.sample(random.Random(2))
            evidence, queries, _ = treewidth.case(world, values, random.Random(0))
            widths.append(treewidth.elimination_width(world, evidence, queries))
        self.assertEqual(widths, sorted(widths))
        self.assertGreaterEqual(widths[-1] - widths[0], 6)


class ControlTests(unittest.TestCase):
    def test_controls_separate(self):
        config = GameConfig(family="treewidth", size="w3", seed=1, rounds=10)
        oracle, floor, independent = (run_game(config, control()) for control in (Oracle, Floor, Independent))
        self.assertLess(oracle["posterior_error"], 1e-12)
        self.assertGreater(floor["posterior_error"], 0.02)
        self.assertGreater(independent["posterior_error"], 0.02)


if __name__ == "__main__":
    unittest.main()
