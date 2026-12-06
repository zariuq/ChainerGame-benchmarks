"""The reasoners run by CeTTa (benchmarks/cetta), end to end through the probe and SupplyNet command lines.

They need CeTTa and a checkout of PLN, named by the environment as benchmarks/cetta/backends/session.py reads it:
CETTA (or cetta on the PATH) and PLN_DIR. A test whose needs are not met is skipped.
"""
import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKENDS = str(ROOT / "benchmarks" / "cetta" / "backends")
HAS_CETTA = bool(os.environ.get("CETTA") or shutil.which("cetta"))
HAS_PLN = HAS_CETTA and bool(os.environ.get("PLN_DIR"))

PAIR = ("probes.cli", "run", "--family", "explaining-away", "--size", "pair", "--seed", "1", "--rounds", "20",
        "--steps-per-query", "16")


def run(*arguments, backend):
    module, *more = backend
    return subprocess.run(
        [sys.executable, "-m", *arguments, "--backend-path", BACKENDS, "--backend-class", module, *more],
        capture_output=True, text=True, timeout=600, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )


def summary(*arguments, backend):
    done = run(*arguments, backend=backend)
    if done.returncode:
        raise AssertionError(done.stderr[-3000:])
    return json.loads(done.stdout.strip().splitlines()[-1])


@unittest.skipUnless(HAS_CETTA, "needs CeTTa")
class ExactLibraryTests(unittest.TestCase):
    def test_it_equals_the_learned_oracle(self):
        result = summary(*PAIR, backend=["ctv_probes_backend:CtvExactProbes"])
        self.assertEqual(result["coverage"], 1.0)
        self.assertLess(result["learned_error"], 1e-9)

    def test_on_a_grid_with_loops_it_equals_the_learned_oracle(self):
        result = summary("probes.cli", "run", "--family", "treewidth", "--size", "w4", "--seed", "1", "--rounds", "3",
                         backend=["ctv_probes_backend:CtvExactProbes"])
        self.assertEqual(result["coverage"], 1.0)
        self.assertLess(result["learned_error"], 1e-9)

    def test_a_part_with_a_cycle_answers_nothing(self):
        sys.path.insert(0, BACKENDS)
        from session import CettaSession, exact_library
        session = CettaSession(*exact_library())
        try:
            rule = "(: {0} (Implication {1} {2}) (CTV (STV {3} 1) (STV {4} 1)))".format
            rules = [rule("a", "(Period $t)", "(A x $t)", 0.3, 0), rule("b", "(Period $t)", "(B x $t)", 0.6, 0),
                     rule("c", "(Or (A x $t) (D x $t))", "(C x $t)", 0.8, 0.1),
                     rule("d", "(And (C x $t) (B x $t))", "(D x $t)", 0.9, 0)]
            session.call(f"(kb-add-all kb-rule ({' '.join(rules)}))")
            session.call("(kb-add-all kb-observe ((: p (Period t1) (STV 1 1)) (: c (C x t1) (STV 1 1))))")
            self.assertEqual(session.call("(ctv-round ((A x t1) (D x t1)))").strip(), "(serve-reply (()))")
        finally:
            session.process.kill()

    def test_it_refuses_rates_left_to_learning(self):
        done = run("probes.cli", "run", "--family", "regime", "--size", "s", "--seed", "1", "--rounds", "2",
                   backend=["ctv_probes_backend:CtvExactProbes"])
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("link rates to learning", done.stderr)

    def test_it_refuses_premises_of_unknown_dependence(self):
        done = run("probes.cli", "run", "--family", "unknown-dependence", "--size", "s", "--seed", "1", "--rounds", "2",
                   backend=["ctv_probes_backend:CtvExactProbes"])
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("leave their dependence unknown", done.stderr)

    def test_at_the_corners_of_the_unknown_rates_its_intervals_are_sound_and_sharp(self):
        result = summary("probes.cli", "run", "--family", "unidentified-stated", "--size", "s", "--seed", "1",
                         "--rounds", "20", "--steps-per-query", "16", backend=["credal_vertices:CtvCorners"])
        self.assertEqual(result["bounds_sound"], 1.0)
        self.assertLess(abs(result["bounds_excess"]), 1e-9)

    def test_it_equals_the_supplynet_reference(self):
        result = summary("supplynet.cli", "run", "--stage", "scale", "--size", "s", "--seed", "1", "--rounds", "3",
                         backend=["ctv_exact_backend:CtvExactBackend"])
        self.assertEqual(result["coverage"], 1.0)
        self.assertLess(result["posterior_error"], 1e-9)


@unittest.skipUnless(HAS_PLN, "needs CeTTa and PLN_DIR")
class PublishedPLNTests(unittest.TestCase):
    def test_it_answers_every_query(self):
        result = summary(*PAIR, backend=["pln_probes_backend:PatrickPLN", "--backend-arg", "queues=2000"])
        self.assertEqual(result["coverage"], 1.0)


@unittest.skipUnless(HAS_PLN, "needs CeTTa and PLN_DIR")
class PLNLearnsWorldAnswersTests(unittest.TestCase):
    def test_it_comes_within_the_prior_of_the_learned_oracle(self):
        result = summary(*PAIR, backend=["pln_world_backend:PLNWorld"])
        self.assertEqual(result["coverage"], 1.0)
        self.assertLess(result["learned_error"], 0.01)


if __name__ == "__main__":
    unittest.main()
