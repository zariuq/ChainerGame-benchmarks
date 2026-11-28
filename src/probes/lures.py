"""Large knowledge bases with lures: the explaining-away core of size s inside
10 to 10,000 times as many statements that cannot change its posterior. It
probes how a reasoner's answers, time and memory hold up as irrelevant and
misleading material grows at a fixed budget.

The additions, cycled until the world holds ``factor`` times the core's
variables:
- **dead ends:** chains of relays hanging off the core's causes, never shown,
  so they are barren and sum out;
- **lures:** whole explaining-away components over other subjects with the
  core's own predicates (Cause, Hit, Leak, Effect), their effects shown in the
  case and their causes never labelled; they are disconnected from the core;
- **noise:** shown facts of unrelated predicates, with no rule.

None is an ancestor of a query, nor connected to one through shown evidence,
so the exact posterior is the core's (d-separation), computed on the core
alone.

The ``far`` sizes also give each core cause a chain like a dead end's that
ends in a report shown in every case: relevant evidence, at the end of a chain
that looks like the barren ones around it. The chains belong to the core, so
these cases are no longer the explaining-away family's, and size ``far`` is
the core with its chains and no lures. The labelled cases label the core only: a reasoner learns the core's
base rates as in the explaining-away family, and nothing about the lures.
The lures are drawn from a generator derived from the game's, without
drawing from it, so at a given seed the core's cases are the explaining-away
family's at size s, and the two compare round for round.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from functools import cached_property

from . import explaining_away
from .world import Var, Variable, World

NAME = "lures"
SIZES = {"s": {"factor": 10}, "m": {"factor": 100}, "l": {"factor": 1000}, "xl": {"factor": 10000},
         "far": {"factor": 1, "far": True}, "s-far": {"factor": 10, "far": True}, "m-far": {"factor": 100, "far": True},
         "l-far": {"factor": 1000, "far": True}}
TARGET_KINDS = explaining_away.TARGET_KINDS
CORE = explaining_away.SIZES["s"]
CHAIN = 4  # relays per dead end
RELAY = (0.9, 0.1)


@dataclass(frozen=True)
class LureWorld(World):
    """A world whose queries live in ``core``: every other variable is barren
    or disconnected from it, so posteriors and samples are the core's."""

    core: World = field(default=None)
    shown: frozenset = field(default_factory=frozenset)  # lure effects and noise facts each case shows

    def _core(self) -> World:
        """The core with this world's own rates (a learned copy's included)."""
        core = set(self.core.vars)
        return World(tuple(v for v in self.variables if v.var in core), self.core.observable)

    def sample(self, rng: random.Random) -> dict[Var, bool]:
        return self._core().sample(rng)

    @cached_property
    def _parents(self) -> dict[Var, tuple]:
        return {variable.var: variable.parents for variable in self.variables}

    def _ancestors(self, var: Var) -> set[Var]:
        found, stack = set(), [var]
        while stack:
            current = stack.pop()
            if current not in found:
                found.add(current)
                stack.extend(self._parents[current])
        return found

    def posterior(self, evidence: dict[Var, bool], targets=None) -> dict[Var, float]:
        """A core target's posterior is the core's. Any other variable's comes
        from its own ancestors with the core: a lure is independent of the core,
        and a dead end follows the core cause it hangs off."""
        wanted = list(self.vars) if targets is None else list(targets)
        core = set(self.core.vars)
        inside = [target for target in wanted if target in core]
        result = self._core().posterior({var: value for var, value in evidence.items() if var in core}, inside) if inside else {}
        for target in wanted:
            if target not in core:
                reach = self._ancestors(target) | core
                part = World(tuple(v for v in self.variables if v.var in reach), frozenset())
                result[target] = part.posterior({var: value for var, value in evidence.items() if var in reach}, [target])[target]
        return result


def _derived(rng: random.Random) -> random.Random:
    """A generator seeded from ``rng``'s state, leaving ``rng`` as it was (a
    string seed is deterministic; ``hash`` is salted per process)."""
    return random.Random(str(rng.getstate()))


REPORT = (0.95, 0.05)  # the end of a relevant chain, shown in every case


def _with_far_chains(core: World) -> World:
    """The core with a chain of ``CHAIN`` relays off each cause, ending in a shown report."""
    variables, observable = list(core.variables), set(core.observable)
    for cause in [variable.var for variable in core.variables if variable.predicate == "Cause"]:
        parent = cause
        for depth in range(1, CHAIN + 1):
            relay = ("Relay", f"f{cause[1]}r{depth}")
            variables.append(Variable(*relay, "link", (parent,), *RELAY))
            parent = relay
        report = ("Report", f"f{cause[1]}")
        variables.append(Variable(*report, "link", (parent,), *REPORT))
        observable.add(report)
    return World(tuple(variables), frozenset(observable))


def build(rng: random.Random, size: dict) -> LureWorld:
    core = explaining_away.build(rng, CORE)
    if size.get("far"):
        core = _with_far_chains(core)
    lure_rng = _derived(rng)
    target = size["factor"] * len(core.variables)
    variables, shown = list(core.variables), set()
    causes = [variable.var for variable in core.variables if variable.predicate == "Cause"]
    unit = 0
    while len(variables) < target:
        unit += 1
        kind = unit % 3
        if kind == 0:  # a dead end off a core cause
            parent = causes[unit % len(causes)]
            for depth in range(1, CHAIN + 1):
                relay = ("Relay", f"d{unit}r{depth}")
                variables.append(Variable(*relay, "link", (parent,), *RELAY))
                parent = relay
        elif kind == 1:  # a lure component with the core's predicates
            first, second = ("Cause", f"l{unit}a"), ("Cause", f"l{unit}b")
            variables += [Variable(*first, "root", given=round(lure_rng.uniform(0.1, 0.4), 2)),
                          Variable(*second, "root", given=round(lure_rng.uniform(0.1, 0.4), 2))]
            hits = [("Hit", f"l{unit}a"), ("Hit", f"l{unit}b")]
            variables += [Variable(*hits[0], "link", (first,), round(lure_rng.uniform(0.6, 0.95), 2), 0.0),
                          Variable(*hits[1], "link", (second,), round(lure_rng.uniform(0.6, 0.95), 2), 0.0)]
            effect = ("Effect", f"l{unit}")
            variables.append(Variable(*effect, "or", tuple(hits)))
            shown.add(effect)
        else:  # a noise fact
            noise = ("Note", f"n{unit}")
            variables.append(Variable(*noise, "root", given=0.5))
            shown.add(noise)
    return LureWorld(tuple(variables), core.observable, core, frozenset(shown))


def sample_case(world: LureWorld, rng: random.Random) -> dict[Var, bool]:
    return explaining_away.sample_case(world.core, rng)


def case(world: LureWorld, values: dict[Var, bool], rng: random.Random):
    """The core's evidence, queries and kinds, plus every lure effect and noise
    fact shown with a value drawn at random."""
    evidence, queries, kinds = explaining_away.case(world.core, values, rng)
    lure_rng = _derived(rng)
    for var in sorted(world.shown):
        evidence[var] = lure_rng.random() < 0.5
    return evidence, queries, kinds
