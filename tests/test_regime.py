import itertools
import math
import random
import unittest

from probes import game, regime, statements
from probes.backends import Oracle


def beta_marginal(samples: list[bool]) -> float:
    """P(an ordered sequence of samples) under a uniform rate: k! (m - k)! / (m + 1)!."""
    k, m = sum(samples), len(samples)
    return math.factorial(k) * math.factorial(m - k) / math.factorial(m + 1)


def brute_predictive(sequence: list, hazard: float) -> float:
    """P(the next case's sample is true), summing over every pattern of changes
    (one possible change before each case, the next one included)."""
    n = len(sequence)
    numerator = denominator = 0.0
    for changes in itertools.product((False, True), repeat=n + 1):
        prior = math.prod(hazard if change else 1 - hazard for change in changes)
        segments, current = [], []
        for index in range(n):
            if changes[index]:
                segments.append(current)
                current = []
            if sequence[index] is not None:
                current.append(sequence[index])
        segments.append(current)
        likelihood = math.prod(beta_marginal(segment) for segment in segments)
        following = 0.5 if changes[n] else (sum(current) + 1) / (len(current) + 2)
        numerator += prior * likelihood * following
        denominator += prior * likelihood
    return numerator / denominator


class RegimeTests(unittest.TestCase):
    def test_change_point_learner_is_exact(self):
        rng = random.Random(3)
        for hazard in (regime.HAZARD, 0.2, 0.5):
            for _ in range(30):
                sequence = [None if rng.random() < 0.3 else rng.random() < 0.6 for _ in range(rng.randint(0, 9))]
                runs = [(1.0, 1, 1)]
                for sample in sequence:
                    runs = regime.ChangePoint.step(runs, hazard)
                    if sample is not None:
                        runs = regime.ChangePoint.observe(runs, sample)
                exact = regime.ChangePoint.predictive(regime.ChangePoint.step(runs, hazard))
                self.assertAlmostEqual(exact, brute_predictive(sequence, hazard), places=12, msg=(hazard, sequence))

    def test_timeline(self):
        world = regime.build(random.Random(1), regime.SIZES["m"])
        config = game.GameConfig(family=regime.NAME, size="m", seed=1, history=200, rounds=20)
        worlds = regime.timeline(world, config)
        self.assertEqual(len(worlds), 220)
        changes = 0
        previous = world
        for index, name in enumerate([f"h{i + 1}" for i in range(200)] + [f"t{i + 1}" for i in range(20)]):
            current = worlds[name]
            self.assertEqual(current.index, index)
            for var in sorted(world.learned):
                before = next(v for v in previous.variables if v.var == var)
                after = next(v for v in current.variables if v.var == var)
                for branch, old, new in (("given", before.given, after.given), ("without", before.without, after.without)):
                    if old != new:
                        changes += 1
                        self.assertEqual(current.last_change(var, branch), index)
            previous = current
        expected = regime.HAZARD * 220 * 2 * len(world.learned)
        self.assertLess(abs(changes - expected), 4 * math.sqrt(expected))

    def test_kinds(self):
        world = regime.build(random.Random(2), regime.SIZES["s"])
        worlds = regime.timeline(world, game.GameConfig(family=regime.NAME, size="s", seed=2))
        names = list(worlds)
        rng = random.Random(4)
        for name, current in worlds.items():
            values = current.sample(rng)
            evidence, queries, kinds = regime.case(current, values, rng)
            self.assertEqual(sorted(evidence), sorted(current.observable))
            for effect in queries:
                branch = "given" if values[("Cause", effect[1])] else "without"
                index = current.index
                then = worlds[names[index - regime.WINDOW]] if index >= regime.WINDOW else world
                moved = abs(current.rate(effect, branch) - then.rate(effect, branch))
                self.assertEqual(kinds[effect] == "changed", moved >= regime.SHIFT)

    def test_oracle_reads_the_timeline(self):
        config = game.GameConfig(family=regime.NAME, size="s", seed=1, rounds=10)
        self.assertLess(game.run_game(config, Oracle())["posterior_error"], 1e-12)

    def test_statements(self):
        world = regime.build(random.Random(1), regime.SIZES["s"])
        rules = statements.rules(world)
        self.assertEqual(rules, [
            f"(: effect-k{index} (Implication (Cause k{index} $t) (Effect k{index} $t)) {statements.PRIOR})" for index in (1, 2, 3)
        ])
        self.assertEqual(statements.review(rules[0]), "(: $prf (RuleTruth (Implication (Cause k1 $t) (Effect k1 $t))) $tv)")


if __name__ == "__main__":
    unittest.main()


class MedianTests(unittest.TestCase):
    def test_median_of_the_mixture(self):
        # Against a fine grid of the mixture's density (integer Beta parameters).
        runs = [(0.6, 4, 2), (0.3, 1, 1), (0.1, 2, 7)]
        median = regime.ChangePointMedian.predictive(runs)
        grid = 200000
        density = lambda x: sum(w * x ** (a - 1) * (1 - x) ** (b - 1) / (math.factorial(a - 1) * math.factorial(b - 1) / math.factorial(a + b - 1))
                                for w, a, b in runs)
        mass, below = 0.0, 0.0
        for i in range(grid):
            x = (i + 0.5) / grid
            mass += density(x) / grid
            if x < median:
                below += density(x) / grid
        self.assertAlmostEqual(below / mass, 0.5, places=4)
        self.assertAlmostEqual(regime.beta_cdf(0.3, 1, 1), 0.3, places=12)

    def test_median_is_the_better_answer_for_absolute_error(self):
        config = game.GameConfig(family=regime.NAME, size="l", seed=1, rounds=40)
        mean = game.run_game(config, regime.ChangePoint())
        median = game.run_game(config, regime.ChangePointMedian())
        self.assertLess(median["posterior_error"], mean["posterior_error"] + 1e-9)
        self.assertLess(mean["brier"], median["brier"] + 1e-9)
