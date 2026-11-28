import json
import pickle
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from supplynet import outside, scale, sweep
from supplynet.backends import ReferenceBackend
from supplynet.game import INTERVAL_METRICS, METRICS, Bounded, _mean, _metrics

SRC = str(Path(__file__).resolve().parents[1] / "src")


class BoundedTests(unittest.TestCase):
    def test_a_bounded_answer_is_its_point(self):
        answer = Bounded(0.3, 0.2, 0.5)
        self.assertEqual(answer, 0.3)
        self.assertEqual((answer.lower, answer.upper), (0.2, 0.5))
        self.assertEqual(json.dumps({"p": answer}), '{"p": 0.3}')
        copy = pickle.loads(pickle.dumps(answer))
        self.assertEqual((float(copy), copy.lower, copy.upper), (0.3, 0.2, 0.5))

    def test_a_bounded_answer_is_ordered_and_finite(self):
        for point, lower, upper in ((0.3, 0.4, 0.5), (0.3, 0.1, 0.2), (0.5, -0.1, 0.6), (0.5, 0.4, 1.1), (float("nan"), 0.0, 1.0)):
            with self.assertRaises(ValueError):
                Bounded(point, lower, upper)


class IntervalMetricTests(unittest.TestCase):
    keys = ["a", "b", "c", "d"]
    actual = {"a": True, "b": False, "c": True, "d": False}
    posterior = {"a": 0.8, "b": 0.3, "c": 0.6, "d": 0.1}

    def test_plain_answers_score_as_before(self):
        beliefs = {"a": 0.7, "b": 0.2, "c": 0.5}
        metrics = _metrics(self.keys, beliefs, self.actual, self.posterior)
        self.assertEqual(list(metrics), ["keys", *METRICS])
        self.assertEqual(metrics["coverage"], 0.75)

    def test_bounded_answers_add_soundness_and_width(self):
        # a contains its posterior; b does not; c is a plain point; d is unanswered.
        beliefs = {"a": Bounded(0.7, 0.6, 0.9), "b": Bounded(0.2, 0.1, 0.25), "c": 0.5}
        metrics = _metrics(self.keys, beliefs, self.actual, self.posterior)
        plain = _metrics(self.keys, {key: float(value) for key, value in beliefs.items()}, self.actual, self.posterior)
        self.assertEqual({key: metrics[key] for key in plain}, plain)
        self.assertEqual(metrics["interval_keys"], 2)
        self.assertEqual(metrics["interval_sound"], 0.5)
        self.assertAlmostEqual(metrics["interval_width"], (0.3 + 0.15) / 2)

    def test_the_mean_weights_intervals_by_their_answers(self):
        base = {"keys": 4, **{field: 0.0 for field in METRICS}}
        records = [
            {**base, "interval_keys": 1, "interval_sound": 1.0, "interval_width": 0.4},
            {**base, "interval_keys": 3, "interval_sound": 0.0, "interval_width": 0.0},
            base,
        ]
        mean = _mean(records)
        self.assertEqual(mean["keys"], 12)
        self.assertEqual(mean["interval_keys"], 4)
        self.assertEqual(mean["interval_sound"], 0.25)
        self.assertAlmostEqual(mean["interval_width"], 0.1)
        self.assertEqual(list(_mean([base, base])), ["keys", *METRICS])


class Widened:
    """The exact posterior with an interval of half-width ``radius`` around it,
    optionally shifted off the posterior by ``shift``."""

    def __init__(self, radius: float, shift: float = 0.0):
        self.inner = ReferenceBackend(scale.Knowledge)
        self.name = "widened"
        self.radius, self.shift = radius, shift

    def begin(self, *args):
        self.inner.begin(*args)

    def resolve(self, *args):
        self.inner.resolve(*args)

    def beliefs(self, observation, keys, budget):
        answers = {}
        for key, p in self.inner.beliefs(observation, keys, budget).items():
            centre = min(1.0, max(0.0, p + self.shift))
            answers[key] = Bounded(centre, max(0.0, centre - self.radius), min(1.0, centre + self.radius))
        return answers


class ScaleIntervalTests(unittest.TestCase):
    config = scale.GameConfig(seed=3, size=scale.Size(1, 3, 2, 2, 2, 2), history=10, rounds=4)

    def test_a_sound_interval_backend(self):
        summary = scale.run_game(self.config, Widened(0.1))
        self.assertEqual(summary["posterior_error"], 0.0)
        self.assertEqual(summary["interval_keys"], summary["keys"])
        self.assertEqual(summary["interval_sound"], 1.0)
        self.assertLessEqual(summary["interval_width"], 0.2 + 1e-12)
        for kind in summary["kinds"].values():
            self.assertEqual(set(INTERVAL_METRICS) <= set(kind), True)

    def test_an_unsound_interval_backend(self):
        summary = scale.run_game(self.config, Widened(0.0, shift=0.05))
        self.assertLess(summary["interval_sound"], 1.0)
        self.assertEqual(summary["interval_width"], 0.0)

    def test_point_backends_record_no_interval_fields(self):
        summary = scale.run_game(self.config, ReferenceBackend(scale.Knowledge))
        self.assertNotIn("interval_keys", summary)


def _record(backend, size, spq, error, coverage=1.0, ms=10.0, **extra):
    return {
        "backend": backend, "size": size, "seed": 1, "steps_per_query": spq, "posterior_error": error, "coverage": coverage,
        "brier": 0.2, "posterior_brier": 0.1, "ms_per_query": ms, "setup_seconds": 1.0, "peak_rss_mb": 100.0, "keys": 10,
        "queries_per_round": 10.0, "setup_statements": 800, "statements": 1000, "hidden_per_period": 22, "observed_per_period": 30,
        **vars(scale.SIZES[size]), **extra,
    }


class AnytimeReportTests(unittest.TestCase):
    records = [
        _record("pettachainer", "s", 0.5, 0.3, 0.0, ms=5.0),
        _record("pettachainer", "s", 1.0, 0.1, ms=10.0),
        _record("pettachainer", "s", 2.0, 0.1, ms=20.0),
        _record("pettachainer", "s", 4.0, 0.12, ms=80.0),
        _record("local", "s", None, 0.15),
        _record("prior", "s", None, 0.3),
        _record("anytime", "s", 0.5, 0.2, ms=2.0, interval_keys=10, interval_sound=1.0, interval_width=0.5),
        _record("anytime", "s", 1.0, 0.1, ms=4.0, interval_keys=10, interval_sound=1.0, interval_width=0.25),
        _record("pettachainer", "s", 1.0, 0.2, variant="loops"),
        _record("pettachainer", "s", 2.0, 0.15, variant="loops"),
        {"backend": "pettachainer", "size": "s", "variant": "loops", "seed": 2, "steps_per_query": 4.0, "failed": "timeout"},
    ]

    def test_the_published_tables_cover_the_published_stage_only(self):
        plain = sweep.report([r for r in self.records if not r.get("variant")])
        text = sweep.report(self.records)
        failed = "\n\nFailed: pettachainer s loops seed 2 spq 4.0 (timeout)"
        self.assertIn(failed, text)
        self.assertEqual(text.replace(failed, ""), plain)

    def test_anytime_rows_count_rises_and_flats(self):
        text = sweep.report(self.records, anytime=True)
        self.assertTrue(text.startswith(sweep.report(self.records)))
        # 0.3 -> 0.1 improves, 0.1 -> 0.1 is flat, 0.1 -> 0.12 rises; cost per step 10 at 0.5 and 20 at 4.
        self.assertIn("| base | s | pettachainer | 0.300 (0.00) | 0.100 (1.00) | 0.100 (1.00) | 0.120 (1.00) | 1/3 | 1/3 | 0.155 | 10.00 → 20.00 |", text)
        self.assertIn("| base | s | anytime | 0.200 (1.00) | 0.100 (1.00) |  |  | 0/1 | 0/1 | 0.150 | 4.00 → 4.00 |", text)
        self.assertIn("| loops | s | pettachainer |  | 0.200 (1.00) | 0.150 (1.00) |  | 0/1 | 0/1 | 0.175 |", text)
        self.assertIn("| base | s | anytime | 0.5 | 1.00 | 1.000 | 0.500 |", text)
        self.assertNotIn("| base | s | local |", text)


class OutsideTests(unittest.TestCase):
    """A reasoner from outside the harness, written to a temporary module: the
    stationary front rate for every query, as an interval."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        Path(self.directory.name, "outside_answering.py").write_text(
            textwrap.dedent('''
            from supplynet import scale
            from supplynet.game import Bounded

            class Answering:
                name = "answering"

                def __init__(self, radius=0.5):
                    self.radius = radius
                    self.rounds = 0

                def begin(self, network, rates, history):
                    self.p = scale.Rates().front_stationary

                def beliefs(self, observation, keys, budget):
                    self.rounds += 1
                    return {key: Bounded(self.p, max(0.0, self.p - self.radius), min(1.0, self.p + self.radius)) for key in keys}

                def resolve(self, period, observation):
                    pass

                def summary(self):
                    return {"posterior_error": "not mine", "rounds": self.rounds}
            ''')
        )

    def tearDown(self):
        self.directory.cleanup()

    def test_load_constructs_with_json_arguments_and_wraps_the_summary(self):
        backend = outside.load("outside_answering:Answering", [self.directory.name], ["radius=0.25"])
        self.assertEqual((backend.name, backend.inner.radius), ("answering", 0.25))
        summary = scale.run_game(scale.GameConfig(seed=3, size=scale.Size(1, 3, 2, 2, 2, 2), history=5, rounds=2), backend)
        self.assertIsInstance(summary["posterior_error"], float)
        self.assertEqual(summary["backend_summary"], {"posterior_error": "not mine", "rounds": 2})
        self.assertEqual(summary["interval_keys"], summary["keys"])

    def test_bad_specifications_are_refused(self):
        for spec in ("no_colon", ":Class", "module:"):
            with self.assertRaises(ValueError):
                outside.load(spec)
        with self.assertRaises(ValueError):
            outside.keyword_arguments(["no_equals"])

    def _cli(self, *arguments):
        done = subprocess.run(
            [sys.executable, "-m", *arguments], capture_output=True, text=True, timeout=300,
            env={"PYTHONPATH": SRC, "PATH": "/usr/bin:/bin"},
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        return done.stdout

    def test_the_cli_runs_an_outside_reasoner(self):
        out = self._cli(
            "supplynet.cli", "run", "--stage", "scale", "--backend-class", "outside_answering:Answering",
            "--backend-path", self.directory.name, "--backend-arg", "radius=0.1", "--history", "3", "--rounds", "2",
        )
        summary = json.loads(out.strip().splitlines()[-1])
        self.assertEqual(summary["backend"], "answering")
        self.assertEqual(summary["backend_summary"]["rounds"], 2)

    def test_the_sweep_runs_an_outside_reasoner_at_every_budget(self):
        grid = Path(self.directory.name, "grid.json")
        out = self._cli(
            "supplynet.sweep", "run", "--backend-class", "outside_answering:Answering", "--backend-path", self.directory.name,
            "--backend-label", "answering", "--no-baselines", "--sizes", "s", "--seeds", "1", "--steps-per-query", "1,2",
            "--history", "3", "--rounds", "2", "--jobs", "2", "--reserve-gb", "0", "--out", str(grid),
        )
        records = json.loads(grid.read_text())["records"]
        self.assertEqual(sorted(r["steps_per_query"] for r in records), [1.0, 2.0])
        self.assertTrue(all(r["backend"] == "answering" and "failed" not in r for r in records))
        report = self._cli("supplynet.sweep", "report", str(grid), "--anytime")
        self.assertIn("| base | s | answering |", report)
        self.assertIn("Interval answers", report)
        self.assertIn("answering", out)


if __name__ == "__main__":
    unittest.main()
