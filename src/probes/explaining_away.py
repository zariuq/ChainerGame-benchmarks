"""Explaining away: rival causes of a shared effect.

Causes are independent roots. Each effect is a certain ``Or`` of noisy hits
from two or three of the causes and a small leak, and at the larger sizes the
effect is seen only through a noisy sensor. Size ``pair`` is the smallest
case: two causes, one effect, no leak. Each round is a case in which some
effect shows (an effect, or its sensor, is true); the round shows the effects
(or their sensors) and about half of the causes, and asks for the others.

Once an effect has occurred, learning that a rival cause is present lowers the
probability of a queried cause (the rival explains the effect away), and
learning that it is absent raises it, although the causes are independent
beforehand. A reasoner that combines each observation as independent evidence
about the queried cause gets the "no rival" queries right and the queries with
an observed rival wrong, which is the family's broken control.

Kinds: ``no-rival`` (no cause sharing an effect with the queried one is
shown), ``rival-false`` (rivals are shown and all absent) and ``rival-true``
(at least one shown rival is present).
"""

from __future__ import annotations

import random

from .world import Var, Variable, World

NAME = "explaining-away"
SIZES = {
    "pair": {"causes": 2, "effects": 1, "sensors": False, "leak": 0.0},  # two causes, one effect, no leak
    "s": {"causes": 2, "effects": 1, "sensors": False},
    "m": {"causes": 3, "effects": 2, "sensors": True},
    "l": {"causes": 4, "effects": 3, "sensors": True},
}
TARGET_KINDS = ("rival-false", "rival-true")  # where the independent control must fall short
LEAK = 0.02


def build(rng: random.Random, size: dict) -> World:
    causes = [f"c{index}" for index in range(1, size["causes"] + 1)]
    variables = [Variable("Cause", cause, "root", given=round(rng.uniform(0.1, 0.4), 2)) for cause in causes]
    observable = {("Cause", cause) for cause in causes}
    for index in range(1, size["effects"] + 1):
        effect = f"e{index}"
        count = 2 if len(causes) == 2 else rng.choice((2, 3))
        members = sorted(rng.sample(causes, count), key=causes.index)
        hits = []
        for cause in members:
            hits.append(("Hit", f"{cause}{effect}"))
            variables.append(Variable("Hit", f"{cause}{effect}", "link", (("Cause", cause),), round(rng.uniform(0.6, 0.95), 2), 0.0))
        leak = size.get("leak", LEAK)
        if leak > 0:
            variables.append(Variable("Leak", effect, "root", given=leak))
            hits.append(("Leak", effect))
        variables.append(Variable("Effect", effect, "or", tuple(hits)))
        if size["sensors"]:
            variables.append(Variable("Sensor", effect, "link", (("Effect", effect),), 0.9, 0.1))
            observable.add(("Sensor", effect))
        else:
            observable.add(("Effect", effect))
    return World(tuple(variables), frozenset(observable))


def _rivals(world: World) -> dict[Var, set[Var]]:
    """Each cause's rivals: the causes that share an effect with it."""
    by_var = {variable.var: variable for variable in world.variables}
    groups = [
        {by_var[parent].parents[0] for parent in variable.parents if by_var[parent].predicate == "Hit"}
        for variable in world.variables if variable.predicate == "Effect"
    ]
    rivals: dict[Var, set[Var]] = {}
    for group in groups:
        for cause in group:
            rivals.setdefault(cause, set()).update(group - {cause})
    return rivals


def sample_case(world: World, rng: random.Random) -> dict[Var, bool]:
    """A case in which some effect shows: an observed effect, or at the sizes
    with sensors an effect's sensor, is true (drawn again until one is). The
    rounds show these signals, so the selection is part of the evidence and
    the exact posterior given the shown evidence is also exact for the
    selected cases. (Selecting on a hidden effect would not be.)"""
    signals = [var for var in world.vars if var in world.observable and var[0] != "Cause"]
    while True:
        values = world.sample(rng)
        if any(values[var] for var in signals):
            return values


def case(world: World, values: dict[Var, bool], rng: random.Random) -> tuple[dict[Var, bool], list[Var], dict[Var, str]]:
    """The round's evidence (the observable effects or sensors, and each cause
    with probability 1/2, keeping at least one hidden), its queries (the
    hidden causes) and each query's kind."""
    causes = [variable.var for variable in world.variables if variable.predicate == "Cause"]
    shown = [cause for cause in causes if rng.random() < 0.5]
    if len(shown) == len(causes):
        shown.remove(rng.choice(causes))
    evidence = {var: values[var] for var in world.vars if var in world.observable and var[0] != "Cause"}
    evidence.update({cause: values[cause] for cause in shown})
    rivals = _rivals(world)
    queries = [cause for cause in causes if cause not in shown]
    kinds = {}
    for cause in queries:
        seen = [evidence[rival] for rival in rivals.get(cause, ()) if rival in evidence]
        kinds[cause] = "no-rival" if not seen else ("rival-true" if any(seen) else "rival-false")
    return evidence, queries, kinds
