"""Late contradicting evidence: a fault whose nearby witnesses point one way,
while reports at the far end of long relay chains, which a reasoner reaches
only with more inference, point the other way and weigh more. It probes
anytime inference control: an answer formed from the near evidence alone is
confidently wrong, and a good reasoner's answer moves toward the exact
posterior as its budget grows, without overshooting or stalling.

Each fault (a root) has witnesses, weak single links from it, and chains of
near-deterministic relays ending in a report. Witnesses and reports show;
faults and relays stay hidden. The world is a forest of single-parent links,
so the exact posterior is computed by passing likelihoods up each tree.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .world import Var, Variable, World

NAME = "late-evidence"
SIZES = {
    "s": {"faults": 1, "witnesses": 2, "chains": 2, "depth": 2},
    "m": {"faults": 2, "witnesses": 3, "chains": 3, "depth": 3},
    "l": {"faults": 2, "witnesses": 3, "chains": 3, "depth": 5},
    "xl": {"faults": 3, "witnesses": 4, "chains": 4, "depth": 8},
    # size s with deeper chains: with a budget that reaches the reports, error must not grow with depth
    "deep-4": {"faults": 1, "witnesses": 2, "chains": 2, "depth": 4},
    "deep-8": {"faults": 1, "witnesses": 2, "chains": 2, "depth": 8},
    "deep-16": {"faults": 1, "witnesses": 2, "chains": 2, "depth": 16},
}
TARGET_KINDS = ("late-contradicts",)
WITNESS = (0.8, 0.2)  # P(witness | fault), P(witness | no fault): a near observation, likelihood ratio 4
RELAY = (0.98, 0.02)  # a relay passes its parent's state on almost surely
REPORT = (0.95, 0.05)  # the chain's end shows, as a report


@dataclass(frozen=True)
class TreeWorld(World):
    """A world of roots and single-parent links only. Every variable's
    posterior given the evidence is exact by message passing: each node's
    likelihood of the evidence below it, given its own state, is the product
    over its children of the child's link summed over the child's state."""

    def __post_init__(self):
        super().__post_init__()
        for variable in self.variables:
            if variable.kind not in ("root", "link"):
                raise ValueError(f"{variable.var} is a {variable.kind}; a tree world has roots and links only")

    def posterior(self, evidence: dict[Var, bool], targets=None) -> dict[Var, float]:
        wanted = list(self.vars) if targets is None else list(targets)
        by_var = {variable.var: variable for variable in self.variables}
        children: dict[Var, list[Var]] = {var: [] for var in by_var}
        for variable in self.variables:
            for parent in variable.parents:
                children[parent].append(variable.var)
        # Upward: lam[v][s] = P(evidence below v, v's own observation included | v = s).
        lam: dict[Var, tuple[float, float]] = {}
        for variable in reversed(self.variables):
            var = variable.var
            up = [1.0, 1.0]
            for child in children[var]:
                link = by_var[child]
                for state in (0, 1):
                    p = link.given if state else link.without
                    up[state] *= (1 - p) * lam[child][0] + p * lam[child][1]
            if var in evidence:
                up = [up[0] if not evidence[var] else 0.0, up[1] if evidence[var] else 0.0]
            lam[var] = (up[0], up[1])
        # Downward: pi[v][s] = P(v = s, evidence outside v's subtree).
        pi: dict[Var, tuple[float, float]] = {}
        for variable in self.variables:
            var = variable.var
            if variable.kind == "root":
                pi[var] = (1 - variable.given, variable.given)
                continue
            parent = variable.parents[0]
            siblings = [c for c in children[parent] if c != var]
            outside = []
            for state in (0, 1):
                weight = pi[parent][state]
                if parent in evidence and evidence[parent] != bool(state):
                    weight = 0.0
                for sibling in siblings:
                    link = by_var[sibling]
                    p = link.given if state else link.without
                    weight *= (1 - p) * lam[sibling][0] + p * lam[sibling][1]
                outside.append(weight)
            p_true = (outside[0] * variable.without, outside[1] * variable.given)
            p_false = (outside[0] * (1 - variable.without), outside[1] * (1 - variable.given))
            pi[var] = (p_false[0] + p_false[1], p_true[0] + p_true[1])
        result = {}
        for var in wanted:
            false, true = pi[var][0] * lam[var][0], pi[var][1] * lam[var][1]
            if false + true == 0.0:
                raise ValueError("the evidence has probability zero")
            result[var] = true / (false + true)
        return result


def build(rng: random.Random, size: dict) -> TreeWorld:
    variables, observable = [], set()
    for f in range(1, size["faults"] + 1):
        fault = ("Fault", f"f{f}")
        variables.append(Variable(*fault, "root", given=round(rng.uniform(0.2, 0.4), 2)))
        for w in range(1, size["witnesses"] + 1):
            witness = ("Witness", f"f{f}w{w}")
            variables.append(Variable(*witness, "link", (fault,), *WITNESS))
            observable.add(witness)
        for c in range(1, size["chains"] + 1):
            parent = fault
            for d in range(1, size["depth"] + 1):
                relay = ("Relay", f"f{f}c{c}d{d}")
                variables.append(Variable(*relay, "link", (parent,), *RELAY))
                parent = relay
            report = ("Report", f"f{f}c{c}")
            variables.append(Variable(*report, "link", (parent,), *REPORT))
            observable.add(report)
    return TreeWorld(tuple(variables), frozenset(observable))


def _faults(world: World) -> list[Var]:
    return [variable.var for variable in world.variables if variable.predicate == "Fault"]


def near_posterior(world: World, values: dict[Var, bool], fault: Var) -> float:
    """The fault's posterior from its witnesses alone: the answer of a
    reasoner that stops before reaching any report."""
    witnesses = {var: values[var] for var in world.observable if var[0] == "Witness" and var[1].startswith(fault[1] + "w")}
    return world.posterior(witnesses, targets=[fault])[fault]


def _flips(world: World, values: dict[Var, bool], fault: Var) -> bool:
    """Whether the far reports move the fault's posterior across 1/2."""
    evidence = {var: values[var] for var in world.vars if var in world.observable}
    exact = world.posterior(evidence, targets=[fault])[fault]
    return (near_posterior(world, values, fault) - 0.5) * (exact - 0.5) < 0


def sample_case(world: World, rng: random.Random) -> dict[Var, bool]:
    """A case in which, for some fault, the far reports carry its posterior
    across 1/2 from where its witnesses alone put it (drawn again until one
    does). The selection is on shown variables only, so the exact posterior
    given the shown evidence is also exact for the selected cases."""
    while True:
        values = world.sample(rng)
        if any(_flips(world, values, fault) for fault in _faults(world)):
            return values


def case(world: World, values: dict[Var, bool], rng: random.Random):
    """All witnesses and reports show; each fault is asked about. A fault is
    late-contradicts when the reports carry it across 1/2, late-agrees
    otherwise."""
    evidence = {var: values[var] for var in world.vars if var in world.observable}
    queries = _faults(world)
    kinds = {fault: "late-contradicts" if _flips(world, values, fault) else "late-agrees" for fault in queries}
    return evidence, queries, kinds


class Shallow:
    """The broken control: a reasoner that stops before any relay, answering
    each fault's posterior from its witnesses alone. It is exact wherever the
    reports agree, and wrong exactly on late-contradicts."""

    name = "shallow"
    privileged = True  # reads the true rates

    def begin(self, world: World, rates, history) -> None:
        self.world = world

    def beliefs(self, observation, keys, budget):
        values = {key[:2]: value for key, value in observation.seen.items()}
        return {key: near_posterior(self.world, values, key[:2]) for key in keys}

    def resolve(self, period, observation) -> None:
        pass


BROKEN_CONTROL = Shallow  # qualification's broken control: the independent one is exact on a tree
CONTROLS = {"shallow": Shallow}
