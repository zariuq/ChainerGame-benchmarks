import copy
import json
import unittest
from fractions import Fraction
from pathlib import Path

from probes.certificates import CertificateError, check_endpoint, check_sharp

# Certificates proposed by a linear-programming solver and checked by an
# independent Lean replay, which gave the same sharp intervals as `expected`.
FIXTURES = json.loads((Path(__file__).parent / "fixtures" / "credal_certificates.json").read_text())


def _expected(fixture):
    return tuple(Fraction(*pair) for pair in fixture["expected"])


class CertificateTests(unittest.TestCase):
    def test_every_fixture_certifies_its_sharp_interval(self):
        for fixture in FIXTURES:
            with self.subTest(fixture["name"]):
                self.assertEqual(check_sharp(fixture["problem"]), _expected(fixture))

    def test_frechet_bounds_of_a_conjunction(self):
        # P(A) = P(B) = 3/4 with any coupling: P(A and B) ranges over [1/2, 3/4].
        fixture = next(f for f in FIXTURES if f["name"] == "frechet-and")
        self.assertEqual(check_sharp(fixture["problem"]), (Fraction(1, 2), Fraction(3, 4)))

    def _tampered(self, change):
        fixture = next(f for f in FIXTURES if f["name"] == "three-majority")
        problem = copy.deepcopy(fixture["problem"])
        change(problem)
        return problem

    def test_tampered_certificates_are_refused(self):
        def bump_weight(problem):
            weights = problem["certificates"][0]["weights"]
            index = next(i for i, (n, d) in enumerate(weights) if n)
            weights[index] = [weights[index][0] + 1, weights[index][1]]

        def raise_lower(problem):
            n, d = problem["certificates"][0]["value"]
            problem["certificates"][0]["value"] = [n + 1, d * 100]

        def move_witness(problem):
            witness = problem["certificates"][1]["witness"]
            witness[0] = [witness[0][0] + 1, witness[0][1]]

        def negate_weight(problem):
            problem["certificates"][1]["weights"][0] = [-1, 1]

        def drop_weight(problem):
            problem["certificates"][0]["weights"].pop()

        def swap_sides(problem):
            problem["certificates"].reverse()

        def tighten_a_constraint(problem):
            problem["constraints"][0]["lower"] = [7, 8]
            problem["constraints"][0]["upper"] = [7, 8]

        for change in (bump_weight, raise_lower, move_witness, negate_weight, drop_weight, swap_sides, tighten_a_constraint):
            with self.subTest(change.__name__), self.assertRaises(CertificateError):
                check_sharp(self._tampered(change))

    def test_malformed_numbers_and_masks_are_refused(self):
        problem = self._tampered(lambda p: p["query"].pop())
        with self.assertRaises(CertificateError):
            check_sharp(problem)
        for value in ([1, 0], [1, -2], [True, 2], [1, True], [1, 2, 3], [1], "1/2", [1.0, 2]):
            with self.subTest(value=value):
                problem = self._tampered(lambda p: p["certificates"][0].update(value=value))
                with self.assertRaises(CertificateError):
                    check_endpoint(problem, problem["certificates"][0], "lower")

    def test_constraints_must_be_probability_intervals(self):
        for lower, upper in (([1, 2], [1, 4]), ([-1, 4], [1, 2]), ([1, 2], [5, 4])):
            with self.subTest(lower=lower, upper=upper):
                problem = self._tampered(lambda p: p["constraints"][0].update(lower=lower, upper=upper))
                with self.assertRaises(CertificateError):
                    check_sharp(problem)
        with self.assertRaises(CertificateError):
            check_sharp(self._tampered(lambda p: p.update(worlds=0)))


if __name__ == "__main__":
    unittest.main()
