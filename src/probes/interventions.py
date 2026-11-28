"""Seeing, doing and imagining: interventions and counterfactuals, stated in
the statement language.

A treatment is taken as it naturally would be, or set by an intervention that
forces it on or prevents it. The intervention is an ordinary variable of the
case, a regime indicator (the augmented graph of the intervention
literature): the treatment holds when it is forced, or when it is allowed
(not prevented) and its own tendency holds. A hidden condition drives both
the tendency and the outcome, so it confounds the treatment's effect.

- Seeing: in its natural regime a treatment is evidence about the condition,
  which moves the outcome along the back-door path.
- Doing: a forced or prevented treatment is explained by the intervention, so
  it says nothing about the condition, and the outcome moves only through the
  treatment's own effect.
- Imagining: where the treatment was taken and the outcome occurred, would
  the outcome have occurred without the treatment? The outcome is a certain
  ``Or`` of explicit hits, one per cause, and a leak, and every hit is false
  when its cause is, so the outcome without the treatment is the ``Or`` of the
  other hits: a variable of the same case (``Without``), whose posterior given
  what happened is the counterfactual. One minus it is the probability that
  the treatment was necessary for the outcome.

Exact inference in the stated model answers all three; a reasoner needs no
intervention primitive. The broken control reads every treatment as taken
naturally, taking correlation for causation: it is exact when no treatment is
intervened on and wrong on the doing queries. A second control answers each
counterfactual from the case without the outcome it asks about: the
population's answer to a question about this case.

Kinds: ``seeing`` (no treatment of the case is intervened on), ``doing`` (some
treatment is) and ``counterfactual`` (the ``Without`` queries).
"""

from __future__ import annotations

import random
import re
from dataclasses import replace

from .world import Var, Variable, World

NAME = "interventions"
SIZES = {
    "s": {"conditions": 1, "treatments": 1, "proxies": False},
    "m": {"conditions": 1, "treatments": 2, "proxies": True},
    "l": {"conditions": 2, "treatments": 3, "proxies": True},
}
TARGET_KINDS = ("doing",)
FORCED = 0.2  # how often an intervention forces a treatment on
PREVENTED = 0.25  # how often one prevents it, when it does not force it
LEAK = 0.05
REGIME = ("Forced", "Prevented")


def build(rng: random.Random, size: dict) -> World:
    """Each treatment's tendency follows one condition; each outcome is hit by
    its treatment and by that condition, and has a small leak. With proxies,
    each condition also has a noisy sign that every case shows."""
    conditions = [f"u{index}" for index in range(1, size["conditions"] + 1)]
    variables = [Variable("Condition", u, "root", given=round(rng.uniform(0.2, 0.5), 2)) for u in conditions]
    observable: set[Var] = set()
    if size["proxies"]:
        for u in conditions:
            variables.append(Variable("Proxy", u, "link", (("Condition", u),), 0.7, 0.2))
            observable.add(("Proxy", u))
    treatments = [f"x{index}" for index in range(1, size["treatments"] + 1)]
    condition_of = {x: conditions[index % len(conditions)] for index, x in enumerate(treatments)}
    for x in treatments:
        variables += [
            Variable("Tendency", x, "link", (("Condition", condition_of[x]),), round(rng.uniform(0.7, 0.9), 2), round(rng.uniform(0.05, 0.2), 2)),
            Variable("Forced", x, "root", given=FORCED),
            Variable("Prevented", x, "link", (("Forced", x),), 0.0, PREVENTED),
            Variable("Open", x, "link", (("Prevented", x),), 0.0, 1.0),  # certain: not prevented
            Variable("Allowed", x, "and", (("Tendency", x), ("Open", x))),
            Variable("Treated", x, "or", (("Forced", x), ("Allowed", x))),
        ]
        observable |= {("Forced", x), ("Prevented", x), ("Treated", x)}
    for index, x in enumerate(treatments, start=1):
        y, u = f"y{index}", condition_of[x]
        variables += [
            Variable("Hit", f"{x}{y}", "link", (("Treated", x),), round(rng.uniform(0.3, 0.6), 2), 0.0),
            Variable("Hit", f"{u}{y}", "link", (("Condition", u),), round(rng.uniform(0.5, 0.8), 2), 0.0),
            Variable("Leak", y, "root", given=LEAK),
            Variable("Outcome", y, "or", (("Hit", f"{x}{y}"), ("Hit", f"{u}{y}"), ("Leak", y))),
            Variable("Without", f"{x}{y}", "or", (("Hit", f"{u}{y}"), ("Leak", y))),
        ]
        observable.add(("Outcome", y))
    return World(tuple(variables), frozenset(observable))


def pair(subject: str) -> tuple[str, str]:
    """The treatment and the outcome of a ``Without`` subject such as ``x1y1``."""
    match = re.fullmatch(r"(x\d+)(y\d+)", subject)
    if match is None:
        raise ValueError(f"not a treatment-outcome pair: {subject!r}")
    return match.group(1), match.group(2)


def intervened(values: dict[Var, bool], treatment: str) -> bool:
    return values[("Forced", treatment)] or values[("Prevented", treatment)]


def case(world: World, values: dict[Var, bool], rng: random.Random) -> tuple[dict[Var, bool], list[Var], dict[Var, str]]:
    """The case shows every treatment with its regime, the proxies, and each
    outcome with probability 1/2. It asks for every condition, every hidden
    outcome, and, for each shown outcome that occurred after its treatment
    was taken, whether it would have occurred without the treatment."""
    treatments = [variable.subject for variable in world.variables if variable.predicate == "Treated"]
    outcomes = [variable.subject for variable in world.variables if variable.predicate == "Outcome"]
    shown = {y for y in outcomes if rng.random() < 0.5}
    evidence = {var: values[var] for var in world.vars if var in world.observable and (var[0] != "Outcome" or var[1] in shown)}
    regime = "doing" if any(intervened(values, x) for x in treatments) else "seeing"
    queries = [variable.var for variable in world.variables if variable.predicate == "Condition"]
    queries += [("Outcome", y) for y in outcomes if y not in shown]
    for variable in world.variables:
        if variable.predicate == "Without":
            x, y = pair(variable.subject)
            if y in shown and values[("Outcome", y)] and values[("Treated", x)]:
                queries.append(variable.var)
    kinds = {query: "counterfactual" if query[0] == "Without" else regime for query in queries}
    return evidence, queries, kinds


def natural_world(world: World) -> World:
    """The world with every treatment read as its natural tendency: what a
    reasoner computes when it takes an intervened treatment for a natural one."""
    return replace(world, variables=tuple(
        Variable("Treated", variable.subject, "link", (("Tendency", variable.subject),), 1.0, 0.0)
        if variable.predicate == "Treated" else variable
        for variable in world.variables
    ))


class Seeing:
    """The broken control: every treatment read as taken naturally, so a forced
    or prevented treatment is taken as evidence about the condition. Exact when
    no treatment is intervened on; wrong on the doing queries."""

    name = "seeing"
    privileged = True  # reads the true model

    def begin(self, world: World, rates, history) -> None:
        self.world = natural_world(world)

    def beliefs(self, observation, keys, budget):
        evidence = {key[:2]: value for key, value in observation.seen.items() if key[0] not in REGIME}
        posterior = self.world.posterior(evidence, targets=[key[:2] for key in keys])
        return {key: posterior[key[:2]] for key in keys}

    def resolve(self, period, observation) -> None:
        pass


class Population:
    """Each counterfactual answered from the case without the outcome it asks
    about (what the treatment's absence would do to such cases, not to this
    one); the other queries exactly."""

    name = "population"
    privileged = True  # reads the true model

    def begin(self, world: World, rates, history) -> None:
        self.world = world

    def beliefs(self, observation, keys, budget):
        evidence = {key[:2]: value for key, value in observation.seen.items()}
        plain = [key for key in keys if key[0] != "Without"]
        posterior = self.world.posterior(evidence, targets=[key[:2] for key in plain]) if plain else {}
        beliefs = {key: posterior[key[:2]] for key in plain}
        for key in keys:
            if key[0] == "Without":
                outcome = ("Outcome", pair(key[1])[1])
                rest = {var: value for var, value in evidence.items() if var != outcome}
                beliefs[key] = self.world.posterior(rest, targets=[key[:2]])[key[:2]]
        return beliefs

    def resolve(self, period, observation) -> None:
        pass


BROKEN_CONTROL = Seeing
CONTROLS = {"seeing": Seeing, "population": Population}
