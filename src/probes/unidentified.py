"""Effects the labelled cases cannot settle: what doing would do where it was never done.

A treatment is taken as it naturally would be, or set by an intervention that
forces it on or prevents it, with the regime indicators of the interventions
family. Its natural uptake and its outcome share a hidden condition. The
outcome is written with its potential outcomes: the outcome the case would
have if treated (``IfTreated``) and if untreated (``IfUntreated``), each a
noisy copy of the condition with rates of its own. So the outcome may depend
on the treatment and the condition in any way, and the case's outcome is the
potential outcome its treatment selects.

The statements name the condition and state every rule's shape, but none of
the rates that involve the condition. The condition, its links and the
potential outcomes are never shown and never labelled. A labelled case
records what a study records: the regime, whether the treatment was taken,
and the outcome (``RECORDED``).

Some treatments were studied: an intervention sometimes forced or prevented
them, so the labelled cases measure what doing so does. The others never
were: every case took them as it naturally would. For those, what treating
a new case would do is not determined by any number of labelled cases,
because those who would not take the treatment are never seen taking it. In
the natural regime, the sharp interval for P(IfTreated) is

    [P(X=1, Y=1), P(X=1, Y=1) + P(X=0)],

and for P(IfUntreated) it is [P(X=0, Y=1), P(X=0, Y=1) + P(X=1)]. These are
the natural bounds (Robins 1989; Manski 1990). For each end there is a world
of the family with the same natural regime whose answer lies at that end
(``extreme``), so no narrower interval is sound.

For each treatment, a case shows one of two units:
- with probability ``NEW``, a new unit, of which nothing is shown; both its
  potential outcomes are asked;
- otherwise a unit whose regime and treatment are shown; its outcome is asked.

Kinds:
- ``seeing``: the outcome of a unit that took or did not take the treatment
  as it naturally would;
- ``identified``: an outcome under an intervention, or a potential outcome of
  a studied treatment;
- ``unidentified``: a potential outcome of an unstudied treatment. These are
  also scored as intervals (``sharp``).

Controls:
- ``natural-bounds`` learns what the labelled cases show: natural rates, and
  the experiments' rates where interventions were run. Where none was run, it
  answers the natural bounds of its counts.
- ``seeing``, the broken one, takes correlation for causation. It answers a
  potential outcome with the natural rate among those who took the treatment
  (or did not), and an outcome with its natural rate given the treatment,
  whatever the regime.
- ``sharp``, built to know the truth, answers the sharp interval of the true
  natural regime where a query is unidentified, and the exact posterior
  elsewhere.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, replace

from supplynet.game import Bounded

from .world import Var, Variable, World

NAME = "unidentified"
SIZES = {"s": {"studied": 1, "unstudied": 1}, "m": {"studied": 2, "unstudied": 2}, "l": {"studied": 3, "unstudied": 3}}
TARGET_KINDS = ("unidentified",)
FORCED = 0.2  # how often an intervention forces a studied treatment on
PREVENTED = 0.25  # how often one prevents it, when it does not force it
NEW = 0.5  # how often a case's unit for a treatment is a new one, of which nothing is shown
RECORDED = ("Forced", "Prevented", "Treated", "Outcome")  # what a labelled case records
POTENTIAL = ("IfTreated", "IfUntreated")
LEARNED = True  # no rate that involves the condition is stated: the reasoner learns what the cases show
LEARNED_REFERENCE = False  # what is hidden is not roots' base rates


@dataclass(frozen=True)
class UnidentifiedWorld(World):
    """``learned`` links have their rates masked in the public view, and so do
    the ``unknown`` branches. Variables outside ``RECORDED`` are
    ``unlabelled``. ``studied`` lists the treatments interventions were run
    on; only the scorer keeps it."""

    PUBLIC = ("learned",)
    learned: frozenset = frozenset()
    unknown: frozenset = frozenset()
    unlabelled: frozenset = frozenset()
    studied: frozenset = frozenset()

    def posterior(self, evidence: dict[Var, bool], targets=None) -> dict[Var, float]:
        """Exact, one treatment at a time: treatments share no variable."""
        wanted = list(self.vars) if targets is None else list(targets)
        parts: dict[str, list[Variable]] = {}
        for variable in self.variables:
            parts.setdefault(variable.subject[1:], []).append(variable)
        out: dict[Var, float] = {}
        for index, variables in parts.items():
            mine = [var for var in wanted if var[1][1:] == index]
            if mine:
                part = World(tuple(variables), frozenset(var for var in self.observable if var[1][1:] == index))
                out.update(part.posterior({var: value for var, value in evidence.items() if var[1][1:] == index}, targets=mine))
        return out


def treatment_variables(index: int, studied: bool, rates: dict) -> list[Variable]:
    """One treatment's variables, parents before children."""
    x, y, u = f"x{index}", f"y{index}", f"u{index}"
    return [
        Variable("Condition", u, "root", given=rates["condition"]),
        Variable("Tendency", x, "link", (("Condition", u),), *rates["tendency"]),
        Variable("Forced", x, "root", given=FORCED if studied else 0.0),
        Variable("Prevented", x, "link", (("Forced", x),), 0.0, PREVENTED if studied else 0.0),
        Variable("Open", x, "link", (("Prevented", x),), 0.0, 1.0),  # certain: not prevented
        Variable("Allowed", x, "and", (("Tendency", x), ("Open", x))),
        Variable("Treated", x, "or", (("Forced", x), ("Allowed", x))),
        Variable("Untreated", x, "link", (("Treated", x),), 0.0, 1.0),  # certain: not treated
        Variable("IfTreated", y, "link", (("Condition", u),), *rates["treated"]),
        Variable("IfUntreated", y, "link", (("Condition", u),), *rates["untreated"]),
        Variable("WithTreatment", y, "and", (("Treated", x), ("IfTreated", y))),
        Variable("WithoutTreatment", y, "and", (("Untreated", x), ("IfUntreated", y))),
        Variable("Outcome", y, "or", (("WithTreatment", y), ("WithoutTreatment", y))),
    ]


def _assemble(parts: dict[int, tuple[bool, dict]]) -> UnidentifiedWorld:
    variables, studied = [], set()
    for index, (is_studied, rates) in sorted(parts.items()):
        variables += treatment_variables(index, is_studied, rates)
        if is_studied:
            studied.add(f"x{index}")
    observable = frozenset(v.var for v in variables if v.predicate in ("Forced", "Prevented", "Treated"))
    learned = frozenset(v.var for v in variables if v.predicate in ("Tendency", "Prevented", *POTENTIAL))
    unlabelled = frozenset(v.var for v in variables if v.predicate not in RECORDED)
    return UnidentifiedWorld(tuple(variables), observable, learned=learned, unlabelled=unlabelled, studied=frozenset(studied))


def build(rng: random.Random, size: dict) -> UnidentifiedWorld:
    """Which treatments were studied is drawn, so a name says nothing of it.
    The condition makes the treatment more likely and raises both potential
    outcomes, so those who take the treatment would fare better without it
    too: correlation overstates what doing does. The potential outcomes'
    rates lie in [0.1, 0.9], so the truth lies inside the sharp interval, at
    least a tenth of its width from either end."""
    count = size["studied"] + size["unstudied"]
    studied = set(rng.sample(range(1, count + 1), size["studied"]))
    parts = {}
    for index in range(1, count + 1):
        draw = lambda low, high: round(rng.uniform(low, high), 2)  # noqa: E731
        parts[index] = (index in studied, {
            "condition": draw(0.3, 0.7),
            "tendency": (draw(0.6, 0.9), draw(0.1, 0.4)),
            "treated": (draw(0.55, 0.9), draw(0.1, 0.45)),
            "untreated": (draw(0.55, 0.9), draw(0.1, 0.45)),
        })
    return _assemble(parts)


def treatments(world: World) -> list[str]:
    return [variable.subject for variable in world.variables if variable.predicate == "Treated"]


def _outcome_of(x: str) -> str:
    return "y" + x[1:]


def _treatment_of(y: str) -> str:
    return "x" + y[1:]


def case(world: UnidentifiedWorld, values: dict[Var, bool], rng: random.Random):
    evidence: dict[Var, bool] = {}
    queries: list[Var] = []
    kinds: dict[Var, str] = {}
    for x in treatments(world):
        y = _outcome_of(x)
        if rng.random() < NEW:  # a new unit: nothing shown, both potential outcomes asked
            for predicate in POTENTIAL:
                queries.append((predicate, y))
                kinds[(predicate, y)] = "identified" if x in world.studied else "unidentified"
        else:
            for predicate in ("Forced", "Prevented", "Treated"):
                evidence[(predicate, x)] = values[(predicate, x)]
            queries.append(("Outcome", y))
            kinds[("Outcome", y)] = "identified" if values[("Forced", x)] or values[("Prevented", x)] else "seeing"
    return evidence, queries, kinds


def natural_regime(world: World, x: str) -> tuple[float, float, float]:
    """P(treated), P(outcome | treated) and P(outcome | untreated) when no intervention is run."""
    y = _outcome_of(x)
    natural = {("Forced", x): False, ("Prevented", x): False}
    uptake = world.posterior(natural, targets=[("Treated", x)])[("Treated", x)]
    treated = world.posterior({**natural, ("Treated", x): True}, targets=[("Outcome", y)])[("Outcome", y)]
    untreated = world.posterior({**natural, ("Treated", x): False}, targets=[("Outcome", y)])[("Outcome", y)]
    return uptake, treated, untreated


def natural_bounds(uptake: float, treated: float, untreated: float, predicate: str) -> tuple[float, float]:
    """The sharp interval for a potential outcome given only the natural regime."""
    share, rate = (uptake, treated) if predicate == "IfTreated" else (1 - uptake, untreated)
    lower = share * rate
    return lower, lower + 1 - share


def sharp(world: UnidentifiedWorld, evidence: dict[Var, bool], queries: list[Var]) -> dict[Var, tuple[float, float]]:
    """Each unidentified query's sharp interval: a potential outcome of a treatment no intervention was run on."""
    out = {}
    for predicate, subject in queries:
        x = _treatment_of(subject)
        if predicate in POTENTIAL and x not in world.studied:
            out[(predicate, subject)] = natural_bounds(*natural_regime(world, x), predicate)
    return out


def extreme(world: UnidentifiedWorld, x: str, end: str) -> UnidentifiedWorld:
    """A world with the same natural regime as ``world`` for treatment ``x``,
    whose potential outcomes both lie at one end of their sharp intervals
    (``end`` is "lower" or "upper"). Its tendency copies the condition, which
    is as common as the treatment's natural uptake. The potential outcome no
    natural case reveals (the treated outcome where the condition is absent,
    the untreated one where it is present) is set to 0 or 1, and the other two
    match the natural rates."""
    uptake, treated, untreated = natural_regime(world, x)
    unseen = 0.0 if end == "lower" else 1.0
    index = int(x[1:])
    rates = {"condition": uptake, "tendency": (1.0, 0.0), "treated": (treated, unseen), "untreated": (unseen, untreated)}
    replaced = {v.var: v for v in treatment_variables(index, x in world.studied, rates)}
    return replace(world, variables=tuple(replaced.get(v.var, v) for v in world.variables))


class _Counts:
    """A learner that counts what the labelled cases record, per treatment and regime."""

    def begin(self, world: World, rates, history) -> None:
        self.treatments = treatments(world)
        self.counts = {x: Counter() for x in self.treatments}
        for period, observation in history:
            self.resolve(period, observation)

    def resolve(self, period, observation) -> None:
        labels = period.labels()
        for x in self.treatments:
            regime = "forced" if labels[("Forced", x)] else "prevented" if labels[("Prevented", x)] else "natural"
            treated = labels[("Treated", x)]
            self.counts[x][regime, treated] += 1
            self.counts[x][regime, treated, "outcome"] += labels[("Outcome", _outcome_of(x))]

    def rate(self, x: str, regime: str, treated: bool) -> float:
        counts = self.counts[x]
        return (counts[regime, treated, "outcome"] + 1) / (counts[regime, treated] + 2)

    def uptake(self, x: str) -> float:
        counts = self.counts[x]
        return (counts["natural", True] + 1) / (counts["natural", True] + counts["natural", False] + 2)

    def beliefs(self, observation, keys, budget):
        seen = {key[:2]: value for key, value in observation.seen.items()}
        out = {}
        for key in keys:
            predicate, subject = key[:2]
            x = _treatment_of(subject)
            if predicate == "Outcome":
                out[key] = self.outcome(x, seen)
            else:
                out[key] = self.potential(x, predicate == "IfTreated")
        return out


class NaturalBounds(_Counts):
    """What the labelled cases show: the experiments' rates where interventions
    were run, and the natural bounds of the natural counts where none was."""

    name = "natural-bounds"

    def outcome(self, x, seen):
        regime = "forced" if seen[("Forced", x)] else "prevented" if seen[("Prevented", x)] else "natural"
        return self.rate(x, regime, seen[("Treated", x)])

    def potential(self, x, treat):
        experiment = "forced" if treat else "prevented"
        if self.counts[x][experiment, treat]:
            return self.rate(x, experiment, treat)
        lower, upper = natural_bounds(self.uptake(x), self.rate(x, "natural", True), self.rate(x, "natural", False),
                                      "IfTreated" if treat else "IfUntreated")
        return Bounded((lower + upper) / 2, lower, upper)


class Seeing(_Counts):
    """The broken control: correlation read as causation. A potential outcome
    is answered with the natural rate among those who took the treatment (or
    did not), an outcome with its natural rate given the treatment."""

    name = "seeing"

    def outcome(self, x, seen):
        return self.rate(x, "natural", seen[("Treated", x)])

    def potential(self, x, treat):
        return self.rate(x, "natural", treat)


class Sharp:
    """Built to know the truth: the sharp interval of the true natural regime
    where a query is unidentified, the exact posterior elsewhere."""

    name = "sharp"
    privileged = True  # reads the true model

    def begin(self, world: World, rates, history) -> None:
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
CONTROLS = {"natural-bounds": NaturalBounds, "seeing": Seeing, "sharp": Sharp}
