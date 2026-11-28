import math
import random
import unittest

from probes import mechanisms, statements
from probes.backends import Floor, Oracle
from probes.game import GameConfig, run_game
from probes.world import Period, public_view


def world_of(size, seed):
    return mechanisms.build(random.Random(seed), mechanisms.SIZES[size])


class MechanismTests(unittest.TestCase):
    def test_exactly_one_gene_mediates_and_the_truth_is_the_exact_answer(self):
        for seed in range(1, 6):
            world = world_of("m", seed)
            values = world.sample(random.Random(seed))
            evidence, queries, _ = mechanisms.case(world, values, random.Random(0))
            exact = world.posterior(evidence, targets=queries)
            hypotheses = [exact[q] for q in queries if q[0] == "Mediates"]
            self.assertEqual(sorted(hypotheses), [0.0] * (len(hypotheses) - 1) + [1.0])

    def test_nothing_names_the_mediator(self):
        world = world_of("m", 1)
        view = public_view(world)
        self.assertTrue(all(v.given is None for v in view.variables if v.predicate == "Mediates"))
        labels = Period("h1", world.sample(random.Random(2)), world.unlabelled).labels()
        self.assertEqual({var[0] for var in labels}, set(mechanisms.RECORDED))
        rules = "\\n".join(statements.rules(view))
        self.assertEqual(rules.count("(Mediates "), len(mechanisms._genes(world)))  # each gene stated alike

    def test_bayes_is_the_direct_sum(self):
        world = world_of("s", 3)
        rng = random.Random(4)
        history = [world.sample(rng) for _ in range(30)]
        bayes = mechanisms.Bayes()
        bayes.begin(public_view(world), None, [(Period(f"h{i}", v, world.unlabelled), None) for i, v in enumerate(history)])
        trait = next(v for v in world.variables if v.var == ("Trait", "y"))
        like = {g: math.prod((trait.given if v[("Expression", g)] else trait.without) if v[("Trait", "y")]
                             else 1 - (trait.given if v[("Expression", g)] else trait.without) for v in history)
                for g in mechanisms._genes(world)}
        total = sum(like.values())
        for g, w in bayes.hypotheses().items():
            self.assertAlmostEqual(w, like[g] / total, places=12)


class ControlTests(unittest.TestCase):
    def test_controls_separate(self):
        config = GameConfig(family="mechanisms", size="m", seed=1, rounds=20)
        oracle, floor, bayes, separate = (run_game(config, c()) for c in (Oracle, Floor, mechanisms.Bayes, mechanisms.Separate))
        self.assertLess(oracle["posterior_error"], 1e-12)
        hyp = lambda s: s["kinds"]["hypothesis"]["posterior_error"]  # noqa: E731
        self.assertLess(hyp(bayes), hyp(separate) - 0.05)
        self.assertGreater(hyp(floor), hyp(bayes) + 0.05)


if __name__ == "__main__":
    unittest.main()
