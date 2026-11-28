"""Unidentified effects with an instrument: what an encouragement that moves only some cases tells.

Each treatment comes with an instrument (an encouragement, or a genetic variant in Mendelian randomization). The
instrument is drawn at random, is recorded and shown, and changes whether a case takes the treatment but nothing
else. A case is one of three kinds, never labelled:
- an always-taker takes the treatment whatever the instrument;
- a complier takes it exactly when the instrument is on;
- a never-taker never takes it.

Each kind has its own rate for each potential outcome (``IfTreated``, ``IfUntreated``), so the outcome may depend on
the kind in any way. The statements name the kinds and give every rule's shape, but no rate that involves them.

For a new case, the treated outcome is P(IfTreated) = Σ over kinds of P(kind) × P(IfTreated | kind). The labelled
cases reveal it for always-takers and compliers, who take the treatment when the instrument is on. They never reveal
it for never-takers. The sharp interval is the intersection, over the instrument's two values z, of the natural
bounds of the cases with that value:

    max_z P(X=1, Y=1 | z)  ≤  P(IfTreated)  ≤  min_z [P(X=1, Y=1 | z) + P(X=0 | z)],

and symmetrically for the untreated outcome (Balke and Pearl 1997). A world with the same records whose never-takers'
treated outcome (always-takers' untreated outcome) is 0 or 1 reaches each end (``extreme``). Ignoring the instrument
gives the natural bounds of all cases together, which are sound and wider.

Cases and kinds are the unidentified family's, with the instrument shown wherever the treatment is. Controls:
- ``iv-bounds`` counts the records for each value of the instrument and answers the intersection;
- ``natural-bounds`` ignores the instrument and answers the bounds of all records together;
- ``seeing``, the broken one, answers each potential outcome with the rate among those who took the treatment (or
  did not);
- ``sharp`` knows the truth.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import replace

from supplynet.game import Bounded

from .unidentified import NEW, POTENTIAL, UnidentifiedWorld, natural_bounds, treatments
from .world import Var, Variable, World

NAME = "instrument"
SIZES = {"s": {"treatments": 1}, "m": {"treatments": 2}, "l": {"treatments": 3}}
TARGET_KINDS = ("unidentified",)
RECORDED = ("Instrument", "Treated", "Outcome")
LEARNED_REFERENCE = False
KINDS = ("a", "c", "n")  # always-taker, complier, never-taker


def treatment_variables(i: int, rates: dict) -> list[Variable]:
    x, y, z = f"x{i}", f"y{i}", f"z{i}"
    v = [
        Variable("Instrument", z, "root", given=rates["instrument"]),
        Variable("Always", x, "root", given=rates["always"]),
        Variable("Complier", x, "root", given=rates["complier"]),
        Variable("NotAlways", x, "link", (("Always", x),), 0.0, 1.0),
        Variable("NotComplier", x, "link", (("Complier", x),), 0.0, 1.0),
        Variable("Encouraged", x, "and", (("Complier", x), ("Instrument", z))),
        Variable("Treated", x, "or", (("Always", x), ("Encouraged", x))),
        Variable("Untreated", x, "link", (("Treated", x),), 0.0, 1.0),
        Variable("KindC", x, "and", (("NotAlways", x), ("Complier", x))),
        Variable("KindN", x, "and", (("NotAlways", x), ("NotComplier", x))),
    ]
    kind = {"a": ("Always", x), "c": ("KindC", x), "n": ("KindN", x)}
    for outcome, rate_key in (("IfTreated", "treated"), ("IfUntreated", "untreated")):
        parts = []
        for k in KINDS:
            response = (f"{outcome}Rate", f"{k}{i}")
            v.append(Variable(*response, "root", given=rates[rate_key][k]))
            v.append(Variable(f"{outcome}Part", f"{k}{i}", "and", (kind[k], response)))
            parts.append((f"{outcome}Part", f"{k}{i}"))
        v.append(Variable(outcome, y, "or", tuple(parts)))
    v += [
        Variable("WithTreatment", y, "and", (("Treated", x), ("IfTreated", y))),
        Variable("WithoutTreatment", y, "and", (("Untreated", x), ("IfUntreated", y))),
        Variable("Outcome", y, "or", (("WithTreatment", y), ("WithoutTreatment", y))),
    ]
    return v


def _assemble(parts: dict[int, dict]) -> UnidentifiedWorld:
    variables = [v for i, rates in sorted(parts.items()) for v in treatment_variables(i, rates)]
    observable = frozenset(v.var for v in variables if v.predicate in ("Instrument", "Treated"))
    unlabelled = frozenset(v.var for v in variables if v.predicate not in RECORDED)
    return UnidentifiedWorld(tuple(variables), observable, unlabelled=unlabelled)


def build(rng: random.Random, size: dict) -> UnidentifiedWorld:
    """Always-takers fare best either way and never-takers worst, so correlation overstates what treating does. The
    unseen rates lie inside [0.1, 0.9], so the truth lies inside the sharp interval, away from its ends."""
    draw = lambda low, high: round(rng.uniform(low, high), 2)  # noqa: E731
    parts = {}
    for i in range(1, size["treatments"] + 1):
        parts[i] = {
            "instrument": draw(0.4, 0.6), "always": draw(0.15, 0.3), "complier": draw(0.4, 0.7),
            "treated": {"a": draw(0.6, 0.9), "c": draw(0.35, 0.65), "n": draw(0.1, 0.4)},
            "untreated": {"a": draw(0.5, 0.8), "c": draw(0.25, 0.5), "n": draw(0.1, 0.3)},
        }
    return _assemble(parts)


def case(world: UnidentifiedWorld, values: dict[Var, bool], rng: random.Random):
    """For each treatment, a new case of which nothing is shown (both potential outcomes asked), or a case whose
    instrument and treatment show (its outcome asked)."""
    evidence, queries, kinds = {}, [], {}
    for x in treatments(world):
        i = x[1:]
        y, z = f"y{i}", f"z{i}"
        if rng.random() < NEW:
            for predicate in POTENTIAL:
                queries.append((predicate, y))
                kinds[(predicate, y)] = "unidentified"
        else:
            for var in (("Instrument", z), ("Treated", x)):
                evidence[var] = values[var]
            queries.append(("Outcome", y))
            kinds[("Outcome", y)] = "seeing"
    return evidence, queries, kinds


def records(world: World, x: str, z_value: bool) -> tuple[float, float, float]:
    """P(treated | z), P(outcome | treated, z) and P(outcome | untreated, z)."""
    i = x[1:]
    y, z = f"y{i}", f"z{i}"
    given = {("Instrument", z): z_value}
    uptake = world.posterior(given, targets=[("Treated", x)])[("Treated", x)]
    treated = world.posterior({**given, ("Treated", x): True}, targets=[("Outcome", y)])[("Outcome", y)]
    untreated = world.posterior({**given, ("Treated", x): False}, targets=[("Outcome", y)])[("Outcome", y)]
    return uptake, treated, untreated


def iv_bounds(by_z: dict[bool, tuple[float, float, float]], predicate: str) -> tuple[float, float]:
    """The intersection over the instrument's values of the natural bounds."""
    intervals = [natural_bounds(*by_z[z], predicate) for z in (False, True)]
    return max(low for low, _ in intervals), min(high for _, high in intervals)


def sharp(world: UnidentifiedWorld, evidence, queries):
    out = {}
    for predicate, subject in queries:
        if predicate in POTENTIAL:
            x = "x" + subject[1:]
            out[(predicate, subject)] = iv_bounds({z: records(world, x, z) for z in (False, True)}, predicate)
    return out


def extreme(world: UnidentifiedWorld, x: str, end: str) -> UnidentifiedWorld:
    """The world with never-takers' treated outcome and always-takers' untreated outcome at 0 (``lower``) or 1
    (``upper``): no record can tell it from ``world``."""
    value = 0.0 if end == "lower" else 1.0
    i = x[1:]
    unseen = {("IfTreatedRate", f"n{i}"), ("IfUntreatedRate", f"a{i}")}
    return replace(world, variables=tuple(replace(v, given=value) if v.var in unseen else v for v in world.variables))


class _Counts:
    def begin(self, world, rates, history) -> None:
        self.treatments = treatments(world)
        self.counts = {x: Counter() for x in self.treatments}
        for period, observation in history:
            self.resolve(period, observation)

    def resolve(self, period, observation) -> None:
        labels = period.labels()
        for x in self.treatments:
            i = x[1:]
            z, t, o = labels[("Instrument", f"z{i}")], labels[("Treated", x)], labels[("Outcome", f"y{i}")]
            self.counts[x][z, t] += 1
            self.counts[x][z, t, "outcome"] += o

    def regime(self, x, z):
        """Laplace estimates of P(treated | z), P(outcome | treated, z), P(outcome | untreated, z); z None pools both."""
        c = self.counts[x]
        zs = (False, True) if z is None else (z,)
        n_t = sum(c[v, True] for v in zs)
        n_u = sum(c[v, False] for v in zs)
        y_t = sum(c[v, True, "outcome"] for v in zs)
        y_u = sum(c[v, False, "outcome"] for v in zs)
        return (n_t + 1) / (n_t + n_u + 2), (y_t + 1) / (n_t + 2), (y_u + 1) / (n_u + 2)

    def beliefs(self, observation, keys, budget):
        seen = {key[:2]: value for key, value in observation.seen.items()}
        out = {}
        for key in keys:
            predicate, subject = key[:2]
            x = "x" + subject[1:]
            if predicate == "Outcome":
                z = seen[("Instrument", "z" + subject[1:])]
                _, treated, untreated = self.regime(x, z)
                out[key] = treated if seen[("Treated", x)] else untreated
            else:
                out[key] = self.potential(x, predicate)
        return out


class IVBounds(_Counts):
    """The intersection over the instrument's values of the natural bounds of the counted records."""

    name = "iv-bounds"

    def potential(self, x, predicate):
        lower, upper = iv_bounds({z: self.regime(x, z) for z in (False, True)}, predicate)
        lower, upper = min(lower, upper), max(lower, upper)  # counts can cross where the truth sits on an end
        return Bounded((lower + upper) / 2, lower, upper)


class NaturalBounds(_Counts):
    """Ignores the instrument: the natural bounds of all records together, sound and wider."""

    name = "natural-bounds"

    def potential(self, x, predicate):
        lower, upper = natural_bounds(*self.regime(x, None), predicate)
        return Bounded((lower + upper) / 2, lower, upper)


class Seeing(_Counts):
    """The broken control: each potential outcome is the rate among those who took the treatment (or did not)."""

    name = "seeing"

    def potential(self, x, predicate):
        _, treated, untreated = self.regime(x, None)
        return treated if predicate == "IfTreated" else untreated


class Sharp:
    """Built to know the truth: the sharp interval of the true records where a query is unidentified, the exact
    posterior elsewhere."""

    name = "sharp"
    privileged = True  # reads the true model

    def begin(self, world, rates, history) -> None:
        self.world = world

    def beliefs(self, observation, keys, budget):
        evidence = {key[:2]: value for key, value in observation.seen.items()}
        targets = [key[:2] for key in keys]
        exact = self.world.posterior(evidence, targets=targets)
        bounds = sharp(self.world, evidence, targets)
        return {key: Bounded(sum(bounds[key[:2]]) / 2, *bounds[key[:2]]) if key[:2] in bounds else exact[key[:2]] for key in keys}

    def resolve(self, period, observation) -> None:
        pass


BROKEN_CONTROL = Seeing
CONTROLS = {"iv-bounds": IVBounds, "natural-bounds": NaturalBounds, "seeing": Seeing, "sharp": Sharp}
