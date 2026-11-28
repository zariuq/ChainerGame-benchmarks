"""Budget allocation by decision value: several faults per case share one
round budget, and each fault carries a decision with its own threshold and
stakes. Some faults have only near evidence, which settles them; others have
reports at the end of relay chains that can flip their decision. A reasoner
that spends its budget where decisions are at stake loses little; one that
spreads it evenly, or spends it on settled faults, loses on the contested ones.

Each fault's decision is to act when P(fault) exceeds tau = c / l, where
acting costs c and missing a fault costs l (its stakes). The expected loss of
acting is c = tau * l and of not acting l * P, so a decision that differs from
the exact one costs l * |P - tau|: the regret. Thresholds and stakes are part
of the world, given to a reasoner that asks for them (``decisions``).

The world is a forest of single links, so the exact posterior comes from
message passing (``late_evidence.TreeWorld``).
"""

from __future__ import annotations

import random

from .late_evidence import REPORT, RELAY, WITNESS, Shallow, TreeWorld, near_posterior
from .world import Var, Variable, World

NAME = "decisions"
SIZES = {
    "s": {"faults": 4, "witnesses": 2, "depth": 3},
    "m": {"faults": 6, "witnesses": 3, "depth": 4},
    "l": {"faults": 8, "witnesses": 3, "depth": 6},
}
TARGET_KINDS = ("contested",)
THRESHOLDS = (0.2, 0.5, 0.8)
STAKES = (1.0, 3.0, 10.0)


def build(rng: random.Random, size: dict) -> TreeWorld:
    """Faults alternate between near only (witnesses) and deep (witnesses and
    two chains of the size's depth)."""
    variables, observable = [], set()
    for f in range(1, size["faults"] + 1):
        fault = ("Fault", f"f{f}")
        variables.append(Variable(*fault, "root", given=round(rng.uniform(0.2, 0.5), 2)))
        for w in range(1, size["witnesses"] + 1):
            witness = ("Witness", f"f{f}w{w}")
            variables.append(Variable(*witness, "link", (fault,), *WITNESS))
            observable.add(witness)
        if f % 2 == 0:
            for c in (1, 2):
                parent = fault
                for d in range(1, size["depth"] + 1):
                    relay = ("Relay", f"f{f}c{c}d{d}")
                    variables.append(Variable(*relay, "link", (parent,), *RELAY))
                    parent = relay
                report = ("Report", f"f{f}c{c}")
                variables.append(Variable(*report, "link", (parent,), *REPORT))
                observable.add(report)
    return TreeWorld(tuple(variables), frozenset(observable))


def decisions(world: World) -> dict[Var, tuple[float, float]]:
    """Each fault's threshold and stakes, fixed by the world (drawn from its
    subject, so they are the same in every case)."""
    out = {}
    for variable in world.variables:
        if variable.predicate == "Fault":
            local = random.Random(f"decisions-{variable.subject}-{variable.given}")
            out[variable.var] = (local.choice(THRESHOLDS), local.choice(STAKES))
    return out


def regret(var: Var, belief: float | None, exact: float, spec: dict[Var, tuple[float, float]]) -> float:
    """The expected loss of acting on ``belief`` over acting on the exact posterior."""
    threshold, stakes = spec[var]
    chosen = (belief if belief is not None else 0.5) > threshold
    return stakes * abs(exact - threshold) if chosen != (exact > threshold) else 0.0


def sample_case(world: World, rng: random.Random) -> dict[Var, bool]:
    """A case with at least one contested fault (drawn again until one is). The
    selection is on shown variables only, so the exact posterior given the
    shown evidence is also exact for the selected cases."""
    while True:
        values = world.sample(rng)
        if "contested" in case(world, values, rng)[2].values():
            return values


def case(world: World, values: dict[Var, bool], rng: random.Random):
    """All witnesses and reports show; every fault is asked about. A fault is
    contested when its near evidence alone would take the other decision than
    the exact posterior, settled otherwise."""
    evidence = {var: values[var] for var in world.vars if var in world.observable}
    queries = [variable.var for variable in world.variables if variable.predicate == "Fault"]
    exact = world.posterior(evidence, targets=queries)
    spec = decisions(world)
    kinds = {}
    for fault in queries:
        threshold = spec[fault][0]
        near = near_posterior(world, values, fault)
        kinds[fault] = "contested" if (near > threshold) != (exact[fault] > threshold) else "settled"
    return evidence, queries, kinds


BROKEN_CONTROL = Shallow  # decides from the witnesses alone: right when settled, wrong when contested
CONTROLS = {"shallow": Shallow}
