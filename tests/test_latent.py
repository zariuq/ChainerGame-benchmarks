import itertools
import math
import random
import unittest

from probes import latent, statements
from probes.backends import Oracle
from probes.game import GameConfig, run_game
from probes.world import Period, public_view


class LatentTests(unittest.TestCase):
    def test_posterior_is_the_class_mixture(self):
        world = latent.build(random.Random(1), latent.SIZES["s"])
        a = next(v.given for v in world.variables if v.var == ("Indicator", "x11"))
        b = next(v.given for v in world.variables if v.var == ("Target", "y1"))
        bits = (True, True, False, True)
        evidence = {("Indicator", f"x1{i + 1}"): bit for i, bit in enumerate(bits)}
        z1 = 0.5 * math.prod(a if bit else 1 - a for bit in bits)
        z0 = 0.5 * math.prod(1 - a if bit else a for bit in bits)
        expected = (z1 * b + z0 * (1 - b)) / (z1 + z0)
        self.assertAlmostEqual(world.posterior(evidence, [("Target", "y1")])[("Target", "y1")], expected, places=12)

    def test_the_class_is_never_named_nor_labelled(self):
        world = latent.build(random.Random(1), latent.SIZES["m"])
        view = public_view(world)
        self.assertFalse(any(v.predicate == "Class" for v in view.variables))
        self.assertTrue(all(v.kind == "root" and v.given is None for v in view.variables))
        self.assertEqual(statements.rules(view), [])
        labels = Period("h1", world.sample(random.Random(2)), world.unlabelled).labels()
        self.assertFalse(any(var[0] == "Class" for var in labels))

    def test_bayes_is_the_direct_sum(self):
        rng = random.Random(4)
        data = [(tuple(rng.random() < 0.5 for _ in range(3)), rng.random() < 0.5) for _ in range(12)]
        learner = latent.Bayes()
        learner.groups = {("Target", "y1"): [("Indicator", f"x1{i}") for i in (1, 2, 3)]}
        learner.setup()
        for bits, label in data:
            learner.fold(("Target", "y1"), bits, label)
        query = (True, False, True)
        numerator = denominator = 0.0
        for a, b in itertools.product(latent.GRID, latent.GRID):
            weight = math.prod(0.5 * sum(latent._case_likelihood(bits, label, a, b)) for bits, label in data)
            z1 = 0.5 * math.prod(a if bit else 1 - a for bit in query)
            z0 = 0.5 * math.prod(1 - a if bit else a for bit in query)
            numerator += weight * (z1 * b + z0 * (1 - b)) / (z1 + z0)
            denominator += weight
        self.assertAlmostEqual(learner.predict(("Target", "y1"), query), numerator / denominator, places=12)

    def test_controls(self):
        config = GameConfig(family=latent.NAME, size="m", seed=1, rounds=20)
        self.assertLess(run_game(config, Oracle())["posterior_error"], 1e-12)
        bayes, naive = run_game(config, latent.Bayes()), run_game(config, latent.Naive())
        self.assertLess(bayes["posterior_error"], naive["posterior_error"])


if __name__ == "__main__":
    unittest.main()
