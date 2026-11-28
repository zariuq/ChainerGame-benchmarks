import itertools
import math
import unittest

from probes import concepts, concepts_held_out as held
from probes.game import GameConfig, run_game


class HeldOutKindsTests(unittest.TestCase):
    def test_truth_tables(self):
        tables = {
            ("implies", (0, 1)): {(0, 0): 1, (0, 1): 1, (1, 0): 0, (1, 1): 1},
            ("implies", (1, 0)): {(0, 0): 1, (0, 1): 0, (1, 0): 1, (1, 1): 1},
            ("nor", (0, 1)): {(0, 0): 1, (0, 1): 0, (1, 0): 0, (1, 1): 0},
            ("xnor", (0, 1)): {(0, 0): 1, (0, 1): 0, (1, 0): 0, (1, 1): 1},
        }
        for (kind, members), table in tables.items():
            for bits, expected in table.items():
                self.assertEqual(concepts.value((kind, members, False), tuple(map(bool, bits))), bool(expected), (kind, members, bits))
        for bits in itertools.product((False, True), repeat=3):
            self.assertEqual(concepts.value(("majority", (0, 1, 2), False), bits), sum(bits) >= 2)

    def test_hypothesis_spaces(self):
        n = 6
        found = concepts.family_of(n, held.KINDS)
        counts = {kind: sum(1 for c in found if c[0] == kind) for kind in held.KINDS}
        self.assertEqual(counts, {"implies": n * (n - 1), "nor": math.comb(n, 2), "xnor": math.comb(n, 2), "majority": math.comb(n, 3)})
        self.assertEqual(len(concepts.family_of(4)), 30)  # the concept family's own space is unchanged
        prior = held.Bayes.kinds
        self.assertAlmostEqual(sum(math.exp(w) for w in concepts.log_prior(found, prior)), 1.0, places=12)

    def test_targets_are_drawn_from_held_out_kinds_only(self):
        import random

        kinds = {concept[0] for seed in range(1, 9) for _, concept in held.build(random.Random(seed), held.SIZES["m"]).concepts}
        self.assertEqual(kinds, set(held.KINDS))


class HeldOutControlTests(unittest.TestCase):
    def test_the_trained_prior_fails_where_the_held_out_prior_learns(self):
        config = GameConfig(family="concepts-held-out", size="s", seed=1, rounds=40)
        bayes, trained = run_game(config, held.Bayes()), run_game(config, held.BayesTrained())
        self.assertLess(bayes["posterior_error"], 0.02)
        self.assertGreater(trained["posterior_error"], bayes["posterior_error"] + 0.05)


if __name__ == "__main__":
    unittest.main()
