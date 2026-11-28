"""Exact checks of certified probability intervals.

A problem is a finite set of worlds with interval constraints on conditional
probabilities, ``lower <= P(event | condition) <= upper``, a query event and an
evidence event. Its answer is the set of values P(query | evidence) over every
distribution that satisfies the constraints and gives the evidence positive
mass. Scaling a distribution so that the evidence has mass 1 leaves every
conditional constraint unchanged, so the answer is the set of values ``v`` for
which some world weights ``x >= 0`` satisfy

    lower * m(condition) - m(event and condition) <= 0      (each constraint)
    m(event and condition) - upper * m(condition) <= 0
    m(evidence) = 1,  v = m(query and evidence)

where ``m(A)`` is the total weight of the worlds in ``A``.

A certificate for the lower endpoint ``L`` is a nonnegative weight per
inequality whose weighted sum is exactly ``L - v`` (for the upper endpoint
``U``, ``v - U``), so every admissible ``v`` lies on the right side of it
(Farkas), together with world weights that satisfy every inequality and give
``v`` the endpoint itself. With both endpoints certified, the answer is exactly
the interval ``[L, U]``. The inequalities are taken in this order:

1. ``-x_i <= 0`` for each world;
2. the two rows above for each constraint, in constraint order;
3. evidence normalisation, ``m(evidence) - 1 <= 0`` and ``1 - m(evidence) <= 0``;
4. the query coordinate, ``v - m(query and evidence) <= 0`` and ``m(query and evidence) - v <= 0``.

Numbers are exact fractions written as ``[numerator, denominator]``. The
format is shared with an independent checker in Lean, which proves that
passing these checks makes the answer exactly ``[L, U]``.
"""

from __future__ import annotations

from fractions import Fraction


class CertificateError(ValueError):
    """A certificate that does not establish its endpoint."""


def number(pair) -> Fraction:
    """``[numerator, denominator]``: two integers (not booleans), the denominator positive."""
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        raise CertificateError(f"a fraction is a [numerator, denominator] pair, not {pair!r}")
    numerator, denominator = pair
    if type(numerator) is not int or type(denominator) is not int or denominator <= 0:
        raise CertificateError(f"not an exact fraction with a positive denominator: {pair!r}")
    return Fraction(numerator, denominator)


def _mask(values, worlds: int, what: str) -> list[bool]:
    if len(values) != worlds or not all(isinstance(value, bool) for value in values):
        raise CertificateError(f"{what} must name {worlds} worlds as booleans")
    return list(values)


def _inequalities(problem: dict) -> list[tuple[list[Fraction], Fraction, Fraction]]:
    """Each inequality as (world coefficients, coefficient of v, constant), meaning
    ``sum(c_i * x_i) + a * v + b <= 0``."""
    worlds = problem["worlds"]
    if type(worlds) is not int or worlds <= 0:
        raise CertificateError(f"a problem has a positive number of worlds, not {worlds!r}")
    zero = [Fraction(0)] * worlds
    rows = []
    for i in range(worlds):
        row = list(zero)
        row[i] = Fraction(-1)
        rows.append((row, Fraction(0), Fraction(0)))
    for constraint in problem["constraints"]:
        event = _mask(constraint["event"], worlds, "a constraint's event")
        condition = _mask(constraint["condition"], worlds, "a constraint's condition")
        lower, upper = number(constraint["lower"]), number(constraint["upper"])
        if not 0 <= lower <= upper <= 1:
            raise CertificateError(f"a constraint needs 0 <= lower <= upper <= 1, not [{lower}, {upper}]")
        joint = [e and c for e, c in zip(event, condition)]
        rows.append(([lower * c - j for c, j in zip(condition, joint)], Fraction(0), Fraction(0)))
        rows.append(([j - upper * c for c, j in zip(condition, joint)], Fraction(0), Fraction(0)))
    evidence = _mask(problem["evidence"], worlds, "the evidence")
    query = [q and e for q, e in zip(_mask(problem["query"], worlds, "the query"), evidence)]
    rows.append(([Fraction(e) for e in evidence], Fraction(0), Fraction(-1)))
    rows.append(([-Fraction(e) for e in evidence], Fraction(0), Fraction(1)))
    rows.append(([-Fraction(q) for q in query], Fraction(1), Fraction(0)))
    rows.append(([Fraction(q) for q in query], Fraction(-1), Fraction(0)))
    return rows


def check_endpoint(problem: dict, certificate: dict, side: str) -> Fraction:
    """The endpoint ``certificate`` establishes on ``side`` ("lower" or "upper"),
    after checking its weights and its witness; raises ``CertificateError``."""
    if side not in ("lower", "upper"):
        raise ValueError("side is 'lower' or 'upper'")
    rows = _inequalities(problem)
    value = number(certificate["value"])
    weights = [number(w) for w in certificate["weights"]]
    if len(weights) != len(rows):
        raise CertificateError(f"{len(weights)} weights for {len(rows)} inequalities")
    if any(w < 0 for w in weights):
        raise CertificateError("a weight is negative")
    worlds = problem["worlds"]
    total = [sum((w * row[0][i] for w, row in zip(weights, rows)), Fraction(0)) for i in range(worlds)]
    v_coefficient = sum((w * row[1] for w, row in zip(weights, rows)), Fraction(0))
    constant = sum((w * row[2] for w, row in zip(weights, rows)), Fraction(0))
    # lower: the weighted sum is L - v; upper: it is v - U.
    expected = (Fraction(-1), value) if side == "lower" else (Fraction(1), -value)
    if any(total) or (v_coefficient, constant) != expected:
        raise CertificateError(f"the weighted inequalities do not sum to the {side} bound {value}")
    witness = [number(x) for x in certificate["witness"]]
    if len(witness) != worlds or any(x < 0 for x in witness):
        raise CertificateError("the witness must give every world a nonnegative weight")
    for coefficients, a, b in rows:
        if sum((c * x for c, x in zip(coefficients, witness)), Fraction(0)) + a * value + b > 0:
            raise CertificateError(f"the witness does not attain the {side} bound {value}")
    return value


def check_sharp(problem: dict) -> tuple[Fraction, Fraction]:
    """The exact answer interval of a problem carrying ``certificates`` [lower, upper]."""
    lower_certificate, upper_certificate = problem["certificates"]
    lower = check_endpoint(problem, lower_certificate, "lower")
    upper = check_endpoint(problem, upper_certificate, "upper")
    if lower > upper:
        raise CertificateError(f"the lower bound {lower} exceeds the upper bound {upper}")
    return lower, upper
