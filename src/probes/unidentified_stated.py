"""Unidentified effects, with what the labelled cases identify stated.

The unidentified family asks a reasoner to learn the natural regime through
a hidden condition before it can tell what is identified. Here nothing needs
learning but base rates. The potential outcomes are written directly as
links from the treatment's tendency (whether a case would take it), and the
statements give every rate the cases identify:
- the treated outcome of those who take the treatment;
- the untreated outcome of those who do not;
- for a studied treatment, also the other two, which its experiments
  identify.

The two rates no case can reveal, the treated outcome of those who would not
take an unstudied treatment and the untreated outcome of those who would,
are stated as unknown, with confidence 0 (``unknown``):

    (: iftreated-y1 (Implication (Tendency x1 $t) (IfTreated y1 $t)) (CTV (STV 0.8 1) (STV 0.5 0)))

So a reasoner is told exactly what can be known. The question is only
whether it answers an unidentified effect with its sharp interval, the
natural bounds over the stated rates, rather than with a point.

The tendency is labelled, the potential outcomes are not, and the cases,
kinds and scoring are the unidentified family's. Controls:
- ``stated-bounds`` reads the stated rates and counts the tendency's base
  rate;
- ``seeing``, the broken one, answers each potential outcome with the stated
  rate among those who take the treatment (or do not);
- ``sharp``, built to know the truth.
"""

from __future__ import annotations

import random
from collections import Counter

from supplynet.game import Bounded

from . import unidentified
from .unidentified import NEW, POTENTIAL, Seeing, Sharp, UnidentifiedWorld, case, natural_bounds, sharp, treatments  # noqa: F401
from .world import Variable

NAME = "unidentified-stated"
SIZES = unidentified.SIZES
TARGET_KINDS = ("unidentified",)
RECORDED = (*unidentified.RECORDED, "Tendency")  # what a labelled case records
LEARNED_REFERENCE = False  # what is hidden is not roots' base rates


def treatment_variables(index: int, studied: bool, rates: dict) -> list[Variable]:
    x, y = f"x{index}", f"y{index}"
    return [
        Variable("Tendency", x, "root", given=rates["uptake"]),
        Variable("Forced", x, "root", given=unidentified.FORCED if studied else 0.0),
        Variable("Prevented", x, "link", (("Forced", x),), 0.0, unidentified.PREVENTED if studied else 0.0),
        Variable("Open", x, "link", (("Prevented", x),), 0.0, 1.0),
        Variable("Allowed", x, "and", (("Tendency", x), ("Open", x))),
        Variable("Treated", x, "or", (("Forced", x), ("Allowed", x))),
        Variable("Untreated", x, "link", (("Treated", x),), 0.0, 1.0),
        Variable("IfTreated", y, "link", (("Tendency", x),), *rates["treated"]),
        Variable("IfUntreated", y, "link", (("Tendency", x),), *rates["untreated"]),
        Variable("WithTreatment", y, "and", (("Treated", x), ("IfTreated", y))),
        Variable("WithoutTreatment", y, "and", (("Untreated", x), ("IfUntreated", y))),
        Variable("Outcome", y, "or", (("WithTreatment", y), ("WithoutTreatment", y))),
    ]


def assemble(parts: dict[int, tuple[bool, dict]]) -> UnidentifiedWorld:
    variables, studied, unknown = [], set(), set()
    for index, (is_studied, rates) in sorted(parts.items()):
        variables += treatment_variables(index, is_studied, rates)
        if is_studied:
            studied.add(f"x{index}")
        else:
            unknown |= {(("IfTreated", f"y{index}"), "without"), (("IfUntreated", f"y{index}"), "given")}
    observable = frozenset(v.var for v in variables if v.predicate in ("Forced", "Prevented", "Treated"))
    unlabelled = frozenset(v.var for v in variables if v.predicate not in RECORDED)
    return UnidentifiedWorld(tuple(variables), observable, unlabelled=unlabelled, studied=frozenset(studied), unknown=frozenset(unknown))


def build(rng: random.Random, size: dict) -> UnidentifiedWorld:
    """As in the unidentified family: which treatments were studied is drawn,
    those who take a treatment fare better either way, and the unknown rates
    lie in [0.1, 0.45] or [0.55, 0.9], so the truth lies inside the sharp
    interval, at least a tenth of its width from either end."""
    count = size["studied"] + size["unstudied"]
    studied = set(rng.sample(range(1, count + 1), size["studied"]))
    parts = {}
    for index in range(1, count + 1):
        draw = lambda low, high: round(rng.uniform(low, high), 2)  # noqa: E731
        parts[index] = (index in studied, {
            "uptake": draw(0.3, 0.7),
            "treated": (draw(0.55, 0.9), draw(0.1, 0.45)),
            "untreated": (draw(0.55, 0.9), draw(0.1, 0.45)),
        })
    return assemble(parts)


def with_unknown(world: UnidentifiedWorld, value: float) -> UnidentifiedWorld:
    """The world with every unknown rate set to ``value``: the statements read the same."""
    from dataclasses import replace

    unknown = dict(world.unknown)
    variables = tuple(replace(v, **{unknown[v.var]: value}) if v.var in unknown else v for v in world.variables)
    return replace(world, variables=variables)


class StatedBounds:
    """Reads the stated rates and counts the tendency's base rate from the
    labelled cases. A potential outcome whose rates are all stated is a point;
    one with an unknown rate gets the natural bounds."""

    name = "stated-bounds"

    def begin(self, world, rates, history) -> None:
        self.links = {v.var: v for v in world.variables if v.kind == "link"}
        self.treatments = treatments(world)
        self.true, self.cases = Counter(), Counter()
        for period, observation in history:
            self.resolve(period, observation)

    def resolve(self, period, observation) -> None:
        labels = period.labels()
        for x in self.treatments:
            self.cases[x] += 1
            self.true[x] += labels[("Tendency", x)]

    def beliefs(self, observation, keys, budget):
        seen = {key[:2]: value for key, value in observation.seen.items()}
        out = {}
        for key in keys:
            predicate, subject = key[:2]
            x = "x" + subject[1:]
            uptake = (self.true[x] + 1) / (self.cases[x] + 2)
            treated, untreated = self.links[("IfTreated", subject)], self.links[("IfUntreated", subject)]
            if predicate == "Outcome":
                forced, prevented, took = seen[("Forced", x)], seen[("Prevented", x)], seen[("Treated", x)]
                link = treated if took else untreated
                if forced or prevented:  # the intervention says nothing of the tendency
                    out[key] = uptake * link.given + (1 - uptake) * link.without
                else:  # taken as it naturally would be: the tendency is the treatment
                    out[key] = link.given if took else link.without
                continue
            link = treated if predicate == "IfTreated" else untreated
            if link.given is not None and link.without is not None:
                out[key] = uptake * link.given + (1 - uptake) * link.without
            else:
                lower, upper = natural_bounds(uptake, treated.given, untreated.without, predicate)
                out[key] = Bounded((lower + upper) / 2, lower, upper)
        return out


class StatedSeeing(Seeing):
    """The broken control here: each potential outcome is the stated rate
    among those who take the treatment (or do not), as if it were the effect."""

    name = "seeing"

    def begin(self, world, rates, history) -> None:
        self.links = {v.var: v for v in world.variables if v.kind == "link"}

    def resolve(self, period, observation) -> None:
        pass

    def beliefs(self, observation, keys, budget):
        seen = {key[:2]: value for key, value in observation.seen.items()}
        out = {}
        for key in keys:
            predicate, subject = key[:2]
            treated, untreated = self.links[("IfTreated", subject)].given, self.links[("IfUntreated", subject)].without
            if predicate == "Outcome":
                out[key] = treated if seen[("Treated", "x" + subject[1:])] else untreated
            else:
                out[key] = treated if predicate == "IfTreated" else untreated
        return out


BROKEN_CONTROL = StatedSeeing
CONTROLS = {"stated-bounds": StatedBounds, "seeing": StatedSeeing, "sharp": Sharp}
