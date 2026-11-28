import random
import unittest

from probes import instrument, unidentified
from probes.backends import Floor, Oracle
from probes.game import GameConfig, run_game
from probes.world import Period, public_view


def world_of(size, seed):
    return instrument.build(random.Random(seed), instrument.SIZES[size])


class InstrumentWorldTests(unittest.TestCase):
    def test_either_end_is_reached_by_a_world_with_the_same_records(self):
        for seed in (1, 2, 3):
            world = world_of("m", seed)
            for x in instrument.treatments(world):
                y = "y" + x[1:]
                records = {z: instrument.records(world, x, z) for z in (False, True)}
                bounds = {p: instrument.iv_bounds(records, p) for p in instrument.POTENTIAL}
                for end, side in (("lower", 0), ("upper", 1)):
                    other = instrument.extreme(world, x, end)
                    for z in (False, True):
                        for mine, theirs in zip(records[z], instrument.records(other, x, z)):
                            self.assertAlmostEqual(mine, theirs, places=12)
                    reached = other.posterior({}, targets=[(p, y) for p in instrument.POTENTIAL])
                    for p in instrument.POTENTIAL:
                        self.assertAlmostEqual(reached[(p, y)], bounds[p][side], places=12)

    def test_the_truth_is_inside_and_the_instrument_tightens_the_bounds(self):
        for size in ("s", "m", "l"):
            for seed in (1, 2, 3):
                world = world_of(size, seed)
                for x in instrument.treatments(world):
                    y = "y" + x[1:]
                    truth = world.posterior({}, targets=[(p, y) for p in instrument.POTENTIAL])
                    records = {z: instrument.records(world, x, z) for z in (False, True)}
                    pooled = unidentified.natural_bounds(*_pooled(world, x), "IfTreated")
                    for p in instrument.POTENTIAL:
                        lower, upper = instrument.iv_bounds(records, p)
                        self.assertTrue(lower + 0.01 <= truth[(p, y)] <= upper - 0.01, (size, seed, p))
                    lower, upper = instrument.iv_bounds(records, "IfTreated")
                    self.assertLess(upper - lower, pooled[1] - pooled[0] - 0.02)

    def test_kinds_and_rates_are_never_labelled_nor_stated(self):
        world = world_of("m", 1)
        labels = Period("h1", world.sample(random.Random(2)), world.unlabelled).labels()
        self.assertEqual({var[0] for var in labels}, set(instrument.RECORDED))
        view = public_view(world)
        self.assertTrue(all(v.given is None for v in view.variables if v.kind == "root"))


def _pooled(world, x):
    i = x[1:]
    y = f"y{i}"
    uptake = world.posterior({}, targets=[("Treated", x)])[("Treated", x)]
    treated = world.posterior({("Treated", x): True}, targets=[("Outcome", y)])[("Outcome", y)]
    untreated = world.posterior({("Treated", x): False}, targets=[("Outcome", y)])[("Outcome", y)]
    return uptake, treated, untreated


class InstrumentControlTests(unittest.TestCase):
    def run_control(self, control):
        return run_game(GameConfig(family="instrument", size="m", seed=1, rounds=40), control)

    def test_the_controls(self):
        sharp, iv, natural, seeing = (self.run_control(c()) for c in (instrument.Sharp, instrument.IVBounds, instrument.NaturalBounds, instrument.Seeing))
        self.assertEqual(sharp["bounds_sound"], 1.0)
        self.assertAlmostEqual(sharp["bounds_excess"], 0.0, places=12)
        self.assertGreater(iv["bounds_sound"], 0.9)
        self.assertLess(abs(iv["bounds_excess"]), 0.05)
        self.assertEqual(natural["bounds_sound"], 1.0)
        self.assertGreater(natural["bounds_excess"], 0.05)  # sound, but it ignores what the instrument tells
        self.assertEqual(seeing["bounds_sound"], 0.0)


if __name__ == "__main__":
    unittest.main()
