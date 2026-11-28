import random
import unittest

from probes import invariance, statements
from probes.backends import Oracle
from probes.game import FAMILIES, GameConfig, run_game


class FirstRuleReader(Oracle):
    """Order-dependent on purpose: its answer is a checksum of the order it was told its rules in."""

    name = "first-rule"
    statements = statements

    def begin(self, world, rates, history):
        super().begin(world, rates, history)
        rules = self.statements.rules(world)
        ranks = sorted(rules)
        self.answer = (sum(position * ranks.index(rule) for position, rule in enumerate(rules)) % 97 + 1) / 98

    def beliefs(self, observation, keys, budget):
        return {key: self.answer for key in keys}


class AskingLearns(Oracle):
    """Asking changes it on purpose: each ask moves every later answer."""

    name = "asking-learns"

    def begin(self, world, rates, history):
        super().begin(world, rates, history)
        self.asked = 0

    def beliefs(self, observation, keys, budget):
        self.asked += 1
        return {key: min(1.0, 0.01 * self.asked) for key in keys}


class InvarianceTests(unittest.TestCase):
    def test_shuffled_statements_are_the_same_statements(self):
        world = FAMILIES["explaining-away"].build(random.Random(1), FAMILIES["explaining-away"].SIZES["m"])
        shuffled = invariance.Shuffled(statements, 3)
        plain, reordered = statements.rules(world), shuffled.rules(world)
        self.assertEqual(sorted(plain), sorted(reordered))
        self.assertNotEqual(plain, reordered)
        self.assertEqual(shuffled.complete_predicates(world), statements.complete_predicates(world))

    def test_the_oracle_keeps_every_invariance(self):
        for family in ("explaining-away", "interventions", "regime"):
            config = GameConfig(family=family, size="s", seed=2, rounds=6)
            for record in invariance.run_checks(lambda seed: Oracle(), config):
                self.assertEqual(record["keys_differing"], 0, record)

    def test_violations_are_caught(self):
        config = GameConfig(family="explaining-away", size="m", seed=1, rounds=6)

        def make(seed):
            reader = FirstRuleReader()
            if seed is not None:
                reader.statements = invariance.Shuffled(statements, seed)
            return reader

        shuffled = invariance.run_checks(make, config, ["shuffled"])[0]
        self.assertGreater(shuffled["keys_differing"], 0)
        asked = invariance.run_checks(lambda seed: AskingLearns(), config, ["asked-twice"])[0]
        self.assertGreater(asked["keys_differing"], 0)  # the first answers of later rounds moved
        self.assertGreater(asked["first_vs_second"]["keys_differing"], 0)

    def test_plain_game_is_unchanged_by_recording(self):
        config = GameConfig(family="explaining-away", size="s", seed=1, rounds=5)
        plain = run_game(config, Oracle())
        recorded = run_game(config, invariance.Recorder(Oracle()))
        self.assertEqual(plain["posterior_error"], recorded["posterior_error"])


class WithdrawnTests(unittest.TestCase):
    def test_withdrawing_what_was_told_restores_every_answer(self):
        from probes.backends import Floor, LearnedOracle
        from probes.invariance import run_checks

        config = GameConfig(family="explaining-away", size="s", seed=1, rounds=5)
        for make in (lambda seed: Floor(), lambda seed: LearnedOracle()):
            (record,) = run_checks(make, config, checks=("withdrawn",))
            self.assertEqual(record["keys_differing"], 0)
            self.assertGreater(record["told_effect"]["max_difference"], 0.05)  # the corrupted cases do move answers

    def test_a_reasoner_that_cannot_withdraw_is_reported_as_such(self):
        from probes.backends import Floor
        from probes.invariance import run_checks
        from supplynet.outside import Outside

        class Counting(Floor):  # counts like the floor, offers no withdraw
            withdraw = property(lambda self: (_ for _ in ()).throw(AttributeError("withdraw")))

        config = GameConfig(family="explaining-away", size="s", seed=1, rounds=5)
        (record,) = run_checks(lambda seed: Outside(Counting()), config, checks=("withdrawn",))
        self.assertEqual(record["withdraw"], "not offered")
        self.assertGreater(record["told_effect"]["keys_differing"], 0)


if __name__ == "__main__":
    unittest.main()


class ToldBackTests(unittest.TestCase):
    def make(self, double_counts: bool):
        class Teller(Oracle):
            name = "teller"

            def begin(self, world, rates, history):
                super().begin(world, rates, history)
                self.told = set()

            def tell_back(self, keys):
                self.told.update(keys)

            def beliefs(self, observation, keys, budget):
                answers = super().beliefs(observation, keys, budget)
                if double_counts:  # a told conclusion taken as new evidence: pushed further the way it leaned
                    answers = {k: ((v ** 0.5 if v > 0.5 else v ** 2) if k in self.told else v) for k, v in answers.items()}
                return answers

        return Teller()

    def test_told_back(self):
        config = GameConfig(family="explaining-away", size="s", seed=1, rounds=6)
        clean = invariance.run_checks(lambda seed: self.make(False), config, ["told-back"])[0]
        self.assertEqual(clean["keys_differing"], 0)
        counted = invariance.run_checks(lambda seed: self.make(True), config, ["told-back"])[0]
        self.assertGreater(counted["keys_differing"], 0)
        self.assertEqual(invariance.run_checks(lambda seed: Oracle(), config, ["told-back"]), [])  # no tell_back: not applicable
