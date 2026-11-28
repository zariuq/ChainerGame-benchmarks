import random
import unittest

from probes import statements, unidentified, unidentified_stated as stated
from probes.backends import Floor, Oracle
from probes.cli import unknown_branches
from probes.game import GameConfig, run_game
from probes.world import public_view


def world_of(size, seed):
    return stated.build(random.Random(seed), stated.SIZES[size])


class StatedWorldTests(unittest.TestCase):
    def test_either_end_is_reached_by_a_world_the_statements_cannot_tell_apart(self):
        for seed in (1, 2, 3):
            world = world_of("m", seed)
            for x in [x for x in stated.treatments(world) if x not in world.studied]:
                y = "y" + x[1:]
                bounds = {p: unidentified.natural_bounds(*unidentified.natural_regime(world, x), p) for p in stated.POTENTIAL}
                for value, side in ((0.0, 0), (1.0, 1)):
                    other = stated.with_unknown(world, value)
                    self.assertEqual(statements.rules(public_view(other)), statements.rules(public_view(world)))
                    reached = other.posterior({}, targets=[(p, y) for p in stated.POTENTIAL])
                    for predicate in stated.POTENTIAL:
                        self.assertAlmostEqual(reached[(predicate, y)], bounds[predicate][side], places=12)

    def test_unknown_rates_are_stated_with_confidence_zero_and_nothing_else_is_masked(self):
        world = world_of("m", 1)
        view = public_view(world)
        lines = statements.rules(view)
        unstudied = [x for x in stated.treatments(world) if x not in world.studied]
        for x in unstudied:
            y = "y" + x[1:]
            self.assertTrue(any(line.startswith(f"(: iftreated-{y} ") and line.endswith("(STV 0.5 0)))") for line in lines))
            self.assertTrue(any(line.startswith(f"(: ifuntreated-{y} ") and "(CTV (STV 0.5 0) (STV" in line for line in lines))
        self.assertEqual(sum(line.count("(STV 0.5 0)") for line in lines), 2 * len(unstudied))
        self.assertEqual(len(unknown_branches(view)), 2 * len(unstudied))

    def test_the_truth_lies_inside(self):
        for size in ("s", "m", "l"):
            for seed in (1, 2, 3):
                world = world_of(size, seed)
                for x in [x for x in stated.treatments(world) if x not in world.studied]:
                    y = "y" + x[1:]
                    truth = world.posterior({}, targets=[(p, y) for p in stated.POTENTIAL])
                    for predicate in stated.POTENTIAL:
                        lower, upper = unidentified.natural_bounds(*unidentified.natural_regime(world, x), predicate)
                        margin = 0.1 * (upper - lower) - 1e-12
                        self.assertTrue(lower + margin <= truth[(predicate, y)] <= upper - margin)


class StatedControlTests(unittest.TestCase):
    def run_control(self, control, seed=1):
        return run_game(GameConfig(family="unidentified-stated", size="m", seed=seed, rounds=40), control)

    def test_stated_bounds_are_sound_and_points_elsewhere_are_close(self):
        summary = self.run_control(stated.StatedBounds())
        self.assertEqual(summary["bounds_sound"], 1.0)
        self.assertLess(summary["kinds"]["identified"]["posterior_error"], 0.03)  # only the tendency's base rate is counted
        self.assertLess(summary["kinds"]["seeing"]["posterior_error"], 1e-12)

    def test_the_sharp_control_and_the_points(self):
        sharp = self.run_control(stated.Sharp())
        self.assertEqual(sharp["bounds_sound"], 1.0)
        self.assertAlmostEqual(sharp["bounds_excess"], 0.0, places=12)
        for control in (stated.StatedSeeing(), Floor(), Oracle()):
            self.assertLess(self.run_control(control)["bounds_excess"], -0.2, control.name)
        seeing = self.run_control(stated.StatedSeeing())
        self.assertEqual(seeing["bounds_sound"], 0.0)
        self.assertGreater(seeing["kinds"]["identified"]["posterior_error"], 0.05)


if __name__ == "__main__":
    unittest.main()
