import json
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from probes import credal
from probes.credal import GameConfig, Independent, Oracle, Problems, Vacuous, run_game, sharp
from supplynet.game import Bounded

SRC = str(Path(__file__).resolve().parents[1] / "src")
PROBLEMS = credal.load()


def by_name(name):
    return next(problem for problem in PROBLEMS if problem.name == name)


class ProblemTests(unittest.TestCase):
    def test_every_shipped_problem_is_certified(self):
        self.assertEqual(len(PROBLEMS), 180)
        for problem in PROBLEMS:
            lower, upper = sharp(problem)
            self.assertLessEqual(lower, upper)
            # one admissible joint: the premises independent
            self.assertLessEqual(float(lower) - 1e-9, problem.independent())
            self.assertLessEqual(problem.independent(), float(upper) + 1e-9)

    def test_frechet_bounds_of_a_disjunction(self):
        # Smart = Young or Blue with P(Young) = 1/4 and P(Blue) = 3/4: [max, min(1, sum)] = [3/4, 1].
        problem = by_name("s-2-prediction")
        rule = problem.rules[-1]
        self.assertEqual((rule.op, rule.head[0], [atom[0] for atom in rule.body]), ("or", "Smart", ["Young", "Blue"]))
        self.assertEqual(sharp(problem), (Fraction(3, 4), Fraction(1)))

    def test_a_tampered_certificate_is_refused_at_load(self):
        entries = json.loads(credal.DATA.read_text())[:1]
        value = entries[0]["certificates"][0]["value"]
        entries[0]["certificates"][0]["value"] = [value[0] + 1, value[1]]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "tampered.json")
            path.write_text(json.dumps(entries))
            with self.assertRaises(ValueError):
                credal.load(path)

    def test_statements(self):
        problem = by_name("s-2-prediction")
        problems = Problems({"p1": problem})
        rules = credal.rules(problems)
        self.assertIn("(: rule-smart-", rules[-1])
        self.assertTrue(rules[-1].endswith("(CTV (STV 1 1) (STV 0 1)))"))
        self.assertIn("(Or (Young ", rules[-1])
        facts = credal.premise_facts(problem, "p1")
        self.assertEqual(len(facts), len(problem.premises) + len(problem.evidence))
        self.assertIn("(STV 0.75 1)", " ".join(facts))
        self.assertEqual(credal.complete_predicates(problems), sorted({rule.head[0] for rule in problem.rules}))


class ScoringTests(unittest.TestCase):
    def test_scores_of_points_and_intervals(self):
        key, bounds = ("Q", "x", "p1"), {("Q", "x", "p1"): (Fraction(1, 4), Fraction(3, 4))}
        point = credal._score({key: 0.6}, [key], bounds)
        self.assertEqual((point["admissible"], point["sound"], point["overcommitted"]), (1.0, 0.0, 1.0))
        tight = credal._score({key: Bounded(0.5, 0.25, 0.75)}, [key], bounds)
        self.assertEqual((tight["sound"], tight["width_excess"], tight["overcommitted"]), (1.0, 0.0, 0.0))
        wide = credal._score({key: Bounded(0.5, 0.0, 1.0)}, [key], bounds)
        self.assertEqual((wide["sound"], wide["width_excess"]), (1.0, 0.5))
        outside = credal._score({key: 0.9}, [key], bounds)
        self.assertEqual(outside["admissible"], 0.0)
        self.assertAlmostEqual(outside["distance"], 0.15)
        self.assertEqual(credal._score({}, [key], bounds)["coverage"], 0.0)

    def test_the_controls_qualify(self):
        ok, lines = credal.qualify(["s", "m"], [1, 2], rounds=40)
        self.assertTrue(ok, "\n".join(lines))

    def test_controls(self):
        config = GameConfig(size="m", seed=3, rounds=40)
        oracle, independent, vacuous = (run_game(config, control()) for control in (Oracle, Independent, Vacuous))
        self.assertEqual((oracle["sound"], oracle["width_excess"], oracle["admissible"]), (1.0, 0.0, 1.0))
        self.assertEqual(independent["admissible"], 1.0)
        self.assertEqual(independent["kinds"]["open"]["sound"], 0.0)
        self.assertEqual(independent["kinds"]["closed"]["sound"], 1.0)
        self.assertEqual(vacuous["sound"], 1.0)
        self.assertGreater(vacuous["width_excess"], 0.5)

    def test_the_cli_runs_the_family(self):
        done = subprocess.run(
            [sys.executable, "-m", "probes.cli", "run", "--family", "unknown-dependence", "--backend", "independent", "--size", "s", "--rounds", "5"],
            capture_output=True, text=True, timeout=120, env={"PYTHONPATH": SRC, "PATH": "/usr/bin:/bin"},
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        summary = json.loads(done.stdout.strip().splitlines()[-1])
        self.assertEqual((summary["family"], summary["rounds"], summary["admissible"]), ("unknown-dependence", 5, 1.0))


if __name__ == "__main__":
    unittest.main()
