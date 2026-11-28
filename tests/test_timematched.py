import unittest

from probes import timematched


def run(backend, seed, steps, ms, error, coverage=1.0):
    return {"type": "run-summary", "family": "late-evidence", "size": "s", "seed": seed, "backend": backend,
            "steps_per_query": steps, "ms_per_query": ms, "posterior_error": error, "coverage": coverage}


class TimeMatchedTests(unittest.TestCase):
    def setUp(self):
        self.records = [
            # an exact engine: one point per seed
            run("exact", 1, 16, 50.0, 0.010), run("exact", 2, 16, 60.0, 0.030),
            # an anytime engine whose error rises at its largest budget
            run("anytime", 1, 1, 5.0, 0.300), run("anytime", 1, 4, 20.0, 0.100), run("anytime", 1, 16, 200.0, 0.150),
            run("anytime", 2, 1, 6.0, 0.320), run("anytime", 2, 4, 25.0, 0.120), run("anytime", 2, 16, 210.0, 0.170),
        ]

    def test_each_budget_buys_the_largest_step_budget_that_fits(self):
        table = timematched.time_matched(self.records, (10, 100, 1000))[("late-evidence", "s")]
        self.assertIsNone(table["exact"][10])  # no seed's exact run fits in 10 ms
        self.assertAlmostEqual(table["exact"][100][0], 0.020)
        self.assertAlmostEqual(table["anytime"][10][0], 0.310)
        self.assertAlmostEqual(table["anytime"][100][0], 0.110)
        self.assertAlmostEqual(table["anytime"][1000][0], 0.160)  # spending the time, not the best budget in hindsight

    def test_a_seed_without_a_fitting_run_leaves_the_cell_empty(self):
        records = [run("exact", 1, 16, 50.0, 0.01), run("exact", 2, 16, 150.0, 0.03)]
        self.assertIsNone(timematched.time_matched(records, (100,))[("late-evidence", "s")]["exact"][100])

    def test_report_reads_run_outputs(self):
        lines = ['{"type": "round", "round": 1}'] + [__import__("json").dumps(r) for r in self.records]
        records = timematched.summaries(lines)
        self.assertEqual(len(records), len(self.records))
        text = timematched.report(records, (10, 100))
        self.assertIn("| anytime | 0.310 (1.00) | 0.110 (1.00) |", text)
        self.assertIn("| exact | — | 0.020 (1.00) |", text)


if __name__ == "__main__":
    unittest.main()
