import random
import unittest

from probes import statements, unidentified
from probes.backends import Floor, Oracle
from probes.game import GameConfig, run_game
from probes.world import World, public_view
from supplynet.outside import Outside


def world_of(size, seed):
    return unidentified.build(random.Random(seed), unidentified.SIZES[size])


def unstudied(world):
    return [x for x in unidentified.treatments(world) if x not in world.studied]


class SharpIntervalTests(unittest.TestCase):
    def test_either_end_is_reached_by_a_world_with_the_same_natural_regime(self):
        for seed in (1, 2, 3):
            world = world_of("m", seed)
            for x in unstudied(world):
                y = "y" + x[1:]
                regime = unidentified.natural_regime(world, x)
                bounds = {predicate: unidentified.natural_bounds(*regime, predicate) for predicate in unidentified.POTENTIAL}
                for end, side in (("lower", 0), ("upper", 1)):
                    other = unidentified.extreme(world, x, end)
                    for mine, theirs in zip(regime, unidentified.natural_regime(other, x)):
                        self.assertAlmostEqual(mine, theirs, places=12)
                    reached = other.posterior({}, targets=[(predicate, y) for predicate in unidentified.POTENTIAL])
                    for predicate in unidentified.POTENTIAL:
                        self.assertAlmostEqual(reached[(predicate, y)], bounds[predicate][side], places=12)

    def test_the_truth_lies_inside(self):
        for size in ("s", "m", "l"):
            for seed in (1, 2, 3):
                world = world_of(size, seed)
                for x in unstudied(world):
                    y = "y" + x[1:]
                    truth = world.posterior({}, targets=[(p, y) for p in unidentified.POTENTIAL])
                    for predicate in unidentified.POTENTIAL:
                        lower, upper = unidentified.natural_bounds(*unidentified.natural_regime(world, x), predicate)
                        margin = 0.1 * (upper - lower) - 1e-12
                        self.assertTrue(lower + margin <= truth[(predicate, y)] <= upper - margin, (size, seed, predicate))

    def test_one_treatment_at_a_time_is_the_joint_posterior(self):
        world = world_of("s", 4)
        values = world.sample(random.Random(5))
        evidence = {var: values[var] for var in world.observable}
        targets = [v.var for v in world.variables if v.predicate in ("Outcome", *unidentified.POTENTIAL, "Condition")]
        joint = World.posterior(world, evidence, targets=targets)
        for var, value in world.posterior(evidence, targets=targets).items():
            self.assertAlmostEqual(value, joint[var], places=12)

    def test_names_say_nothing_of_which_treatments_were_studied(self):
        studied = {frozenset(world_of("m", seed).studied) for seed in range(1, 9)}
        self.assertGreater(len(studied), 1)


class Canary:
    name = "canary"

    def begin(self, world, rates, history):
        self.world, self.labels = world, [period.labels() for period, _ in history]

    def beliefs(self, observation, keys, budget):
        return {}

    def resolve(self, period, observation):
        self.labels.append(period.labels())


class WhatReasonersGetTests(unittest.TestCase):
    def test_labels_record_only_what_a_study_records(self):
        canary = Canary()
        run_game(GameConfig(family="unidentified", size="m", seed=1, history=20, rounds=5), Outside(canary))
        self.assertEqual({var[0] for labels in canary.labels for var in labels}, set(unidentified.RECORDED))

    def test_the_condition_is_named_and_its_rates_are_not(self):
        world = world_of("m", 1)
        view = public_view(world)
        by_var = {v.var: v for v in view.variables}
        for x in unidentified.treatments(world):
            n = x[1:]
            self.assertIsNone(by_var[("Condition", f"u{n}")].given)
            for var in [("Tendency", x), ("Prevented", x), ("IfTreated", f"y{n}"), ("IfUntreated", f"y{n}")]:
                self.assertEqual((by_var[var].given, by_var[var].without), (None, None), var)
        self.assertFalse(hasattr(view, "studied"))
        prevented = [line for line in statements.rules(view) if line.startswith("(: prevented-")]
        self.assertEqual(len({line.split(") (CTV")[1] for line in prevented}), 1)  # studied or not, stated alike


class ControlTests(unittest.TestCase):
    def run_control(self, control, size="m", seed=1):
        return run_game(GameConfig(family="unidentified", size=size, seed=seed, rounds=40), control)

    def test_the_sharp_control_is_sound_and_no_wider(self):
        summary = self.run_control(unidentified.Sharp())
        self.assertEqual(summary["bounds_sound"], 1.0)
        self.assertAlmostEqual(summary["bounds_excess"], 0.0, places=12)
        self.assertLess(summary["kinds"]["identified"]["posterior_error"], 1e-12)

    def test_natural_bounds_learn_the_interval_and_the_experiments(self):
        summary = self.run_control(unidentified.NaturalBounds())
        self.assertGreater(summary["bounds_sound"], 0.8)
        self.assertLess(abs(summary["bounds_excess"]), 0.05)
        self.assertLess(summary["kinds"]["identified"]["posterior_error"], 0.08)

    def test_points_claim_more_than_can_be_known(self):
        for control in (unidentified.Seeing(), Floor(), Oracle()):
            summary = self.run_control(control)
            self.assertLess(summary["bounds_excess"], -0.2, control.name)  # a point: width 0
        self.assertEqual(self.run_control(unidentified.Seeing())["bounds_sound"], 0.0)

    def test_seeing_is_wrong_where_doing_was_measured(self):
        for seed in (1, 2):
            seeing, bounds = (self.run_control(c, seed=seed)["kinds"]["identified"]["posterior_error"]
                              for c in (unidentified.Seeing(), unidentified.NaturalBounds()))
            self.assertGreater(seeing, bounds + 0.03)

    def test_correlation_overstates_what_treating_does(self):
        for seed in range(1, 7):
            world = world_of("m", seed)
            for x in unidentified.treatments(world):
                y = "y" + x[1:]
                uptake, treated, untreated = unidentified.natural_regime(world, x)
                truth = world.posterior({}, targets=[(p, y) for p in unidentified.POTENTIAL])
                self.assertGreater(treated - truth[("IfTreated", y)], 0.02)  # the treated would fare well untreated too
                self.assertGreater(truth[("IfUntreated", y)] - untreated, 0.02)


if __name__ == "__main__":
    unittest.main()
