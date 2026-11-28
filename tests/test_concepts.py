import math
import random
import unittest

from probes import concepts, statements
from probes.game import GameConfig, run_game
from probes.backends import Oracle


def direct_predictive(features: int, data: list, bits: tuple) -> float:
    """P(target | bits, data) by a plain sum over every concept, without logarithms."""
    family = concepts.family_of(features)
    sizes = {kind: sum(1 for c in family if c[0] == kind) for kind in concepts.KINDS}
    numerator = denominator = 0.0
    for concept in family:
        weight = 1 / len(concepts.KINDS) / sizes[concept[0]]
        for case_bits, label in data:
            weight *= (1 - concepts.NOISE) if concepts.value(concept, case_bits) == label else concepts.NOISE
        p = (1 - concepts.NOISE) if concepts.value(concept, bits) else concepts.NOISE
        numerator += weight * p
        denominator += weight
    return numerator / denominator


class ConceptTests(unittest.TestCase):
    def test_family(self):
        family = concepts.family_of(4)
        self.assertEqual(len(family), 8 + 3 * 6 + 4)
        xor = ("xor", (0, 1), False)
        self.assertEqual([concepts.value(xor, (a, b, False, False)) for a in (False, True) for b in (False, True)], [False, True, True, False])
        parity = ("parity", (0, 1, 2), False)
        self.assertTrue(concepts.value(parity, (True, True, True, False)))
        self.assertFalse(concepts.value(parity, (True, True, False, False)))
        self.assertTrue(concepts.value(("single", (3,), True), (True, True, True, False)))

    def test_bayes_is_the_direct_sum(self):
        rng = random.Random(5)
        for _ in range(20):
            data = [(tuple(rng.random() < 0.5 for _ in range(4)), rng.random() < 0.5) for _ in range(rng.randint(0, 12))]
            learner = concepts.Bayes()
            learner.features = [("Feature", f"f{index + 1}") for index in range(4)]
            learner.targets = [("Target", "y1")]
            learner.setup()
            for bits, label in data:
                learner.fold(("Target", "y1"), bits, label)
            bits = tuple(rng.random() < 0.5 for _ in range(4))
            self.assertAlmostEqual(learner.predict(("Target", "y1"), bits), direct_predictive(4, data, bits), places=12)

    def test_samples_follow_the_concepts(self):
        world = concepts.build(random.Random(2), concepts.SIZES["m"])
        rng = random.Random(3)
        flips = total = 0
        for _ in range(2000):
            values = world.sample(rng)
            bits = tuple(values[f] for f in world.features)
            for target, concept in world.concepts:
                flips += values[target] != concepts.value(concept, bits)
                total += 1
        self.assertLess(abs(flips / total - concepts.NOISE), 0.01)
        self.assertEqual(len(world.concepts), 2 * len(concepts.KINDS))

    def test_xor_and_parity_are_invisible_to_single_features(self):
        # Exactly: under uniform features, each feature alone leaves an xor or parity target at 1/2.
        world = concepts.build(random.Random(4), concepts.SIZES["l"])
        features = len(world.features)
        for target, concept in world.concepts:
            if concept[0] not in ("xor", "parity"):
                continue
            for index in range(features):
                for given in (False, True):
                    cases = [bits for bits in __import__("itertools").product((False, True), repeat=features) if bits[index] == given]
                    share = sum(concepts.value(concept, bits) for bits in cases) / len(cases)
                    self.assertEqual(share, 0.5, (concept, index, given))

    def test_controls(self):
        config = GameConfig(family=concepts.NAME, size="m", seed=1, rounds=20)
        self.assertLess(run_game(config, Oracle())["posterior_error"], 1e-12)
        bayes = run_game(config, concepts.Bayes())
        naive = run_game(config, concepts.Naive())
        self.assertLess(bayes["posterior_error"], 0.02)
        hard = [kind for kind in ("xor", "parity") if kind in naive["kinds"]]
        self.assertTrue(hard)
        for kind in hard:
            self.assertGreater(naive["kinds"][kind]["posterior_error"], 0.3)

    def test_statements(self):
        world = concepts.build(random.Random(1), concepts.SIZES["s"])
        self.assertEqual(statements.rules(world), [])
        self.assertEqual(statements.complete_predicates(world), [])
        self.assertEqual(statements.predicate_times(world), {"Feature": (2, 0), "Target": (2, 1)})


if __name__ == "__main__":
    unittest.main()
