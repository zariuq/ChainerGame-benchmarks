"""Regime change: rule rates that change at times nobody announces.

Each rule is a link from a cause to an effect whose two rates, P(effect |
cause) and P(effect | no cause), the reasoner learns from the labelled cases:
the rules are stated with SupplyNet's weak prior in place of their rates.
Each branch's rate starts a new regime at each case with probability
``HAZARD``, its new rate drawn uniformly from [0, 1], so a rate holds between
change points that are never announced. This is the generative model of
Bayesian online change-point detection. The labelled history and every
answered round are the samples, in order.

Each round shows every cause and asks for every effect. The exact posterior is
the current rate of the branch that the shown cause selects. The ceiling for a
learner is the exact change-point posterior given the samples so far
(``change-point``, which knows the hazard). After a change it falls short of
the oracle by what the samples since the change cannot yet tell.

Kinds: ``changed`` (the queried branch's rate now differs by at least
``SHIFT`` from its rate ``WINDOW`` cases earlier, so what older samples teach
about it is wrong) and ``steady`` (otherwise: no change since, or only small
ones). The broken control
counts every sample of a branch alike (``counts``, Laplace's rule over the
whole history): right while a rate holds, slow after it changes. ``window``
counts only a branch's last ``SAMPLES`` samples: quick after a change, but
noisy and forgetful where nothing changed.
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, replace

from .world import Var, Variable, World

NAME = "regime"
LEARNED_REFERENCE = False  # its hidden parameters are not roots: no learned-model reference
SIZES = {"s": {"rules": 3}, "m": {"rules": 6}, "l": {"rules": 12}}
TARGET_KINDS = ("changed",)
LEARNED = True  # the rules' rates are left to the labelled cases
HAZARD = 0.01  # per case and branch: the probability that the branch's rate starts a new regime
WINDOW = 60  # how far back a query's branch is compared, in cases
SHIFT = 0.25  # how far its rate must have moved since then for the query to count as changed
SAMPLES = 20  # the window control's samples per branch
BRANCHES = ("given", "without")


@dataclass(frozen=True)
class RegimeWorld(World):
    """A world whose ``learned`` links have rates the reasoner must learn, at
    one case of its timeline: ``index`` is the case's position in time,
    ``changed`` each branch's last change, as ((link, branch), case index)
    pairs, and ``earlier`` each branch's rate ``WINDOW`` cases before, as
    ((link, branch), rate) pairs."""

    PUBLIC = ("learned", "stages")  # what a reasoner may read of it (``world.public_view``)
    learned: frozenset = frozenset()
    stages: bool = True  # its cases are stages in time
    index: int = -1
    changed: tuple = ()
    earlier: tuple = ()

    def last_change(self, var: Var, branch: str) -> int:
        """The case index of the branch's last change, or -1 if it never changed."""
        return dict(self.changed).get((var, branch), -1)

    def rate(self, var: Var, branch: str) -> float:
        variable = next(v for v in self.variables if v.var == var)
        return variable.given if branch == "given" else variable.without

    def rate_then(self, var: Var, branch: str) -> float:
        """The branch's rate ``WINDOW`` cases before (its first rate, before then)."""
        return dict(self.earlier)[(var, branch)]


def build(rng: random.Random, size: dict) -> RegimeWorld:
    variables, links = [], []
    for index in range(1, size["rules"] + 1):
        cause, effect = ("Cause", f"k{index}"), ("Effect", f"k{index}")
        variables.append(Variable(*cause, "root", given=round(rng.uniform(0.3, 0.7), 2)))
        variables.append(Variable(*effect, "link", (cause,), rng.random(), rng.random()))
        links.append(effect)
    causes = frozenset(v.var for v in variables if v.predicate == "Cause")
    return RegimeWorld(tuple(variables), causes, learned=frozenset(links))


def timeline(world: RegimeWorld, config) -> dict[str, RegimeWorld]:
    """The world in force at each case, history then rounds, by case name. Its
    changes are drawn from their own generator, so the cases' draws are the
    same as without them."""
    rng = random.Random(f"{NAME}-timeline-{config.seed}")
    names = [f"h{index + 1}" for index in range(config.history)] + [f"t{index + 1}" for index in range(config.rounds)]
    rates = {v.var: {"given": v.given, "without": v.without} for v in world.variables if v.var in world.learned}
    first = {(var, branch): rates[var][branch] for var in rates for branch in BRANCHES}
    past: list[dict] = []  # each case's rates, by (link, branch)
    changed: dict = {}
    worlds = {}
    for index, name in enumerate(names):
        for var in sorted(rates):
            for branch in BRANCHES:
                if rng.random() < HAZARD:
                    rates[var][branch] = rng.random()
                    changed[(var, branch)] = index
        past.append({(var, branch): rates[var][branch] for var in rates for branch in BRANCHES})
        earlier = past[index - WINDOW] if index >= WINDOW else first
        variables = tuple(
            replace(v, given=rates[v.var]["given"], without=rates[v.var]["without"]) if v.var in rates else v
            for v in world.variables
        )
        worlds[name] = replace(world, variables=variables, index=index, changed=tuple(sorted(changed.items())),
                               earlier=tuple(sorted(earlier.items())))
    return worlds


def case(world: RegimeWorld, values: dict[Var, bool], rng: random.Random):
    """Every cause shows; every effect is asked."""
    by_var = {v.var: v for v in world.variables}
    evidence = {var: values[var] for var in world.vars if var in world.observable}
    queries = [v.var for v in world.variables if v.var in world.learned]
    kinds = {}
    for effect in queries:
        branch = "given" if values[by_var[effect].parents[0]] else "without"
        moved = abs(world.rate(effect, branch) - world.rate_then(effect, branch))
        kinds[effect] = "changed" if moved >= SHIFT else "steady"
    return evidence, queries, kinds


class Counts:
    """The broken control: Laplace's rule over every sample of a branch."""

    name = "counts"

    def begin(self, world: RegimeWorld, rates, history) -> None:
        self.parents = {v.var: v.parents[0] for v in world.variables if v.var in world.learned}
        self.samples = {(var, branch): self._store() for var in self.parents for branch in BRANCHES}
        for period, observation in history:
            self.resolve(period, observation)

    def _store(self):
        return []

    def _estimate(self, samples) -> float:
        return (sum(samples) + 1) / (len(samples) + 2)

    def beliefs(self, observation, keys, budget):
        beliefs = {}
        for key in keys:
            var = key[:2]
            branch = "given" if observation.seen[(*self.parents[var], key[2])] else "without"
            beliefs[key] = self._estimate(self.samples[(var, branch)])
        return beliefs

    def resolve(self, period, observation) -> None:
        labels = period.labels()
        for var, parent in self.parents.items():
            self.samples[(var, "given" if labels[parent] else "without")].append(labels[var])


class Window(Counts):
    """Laplace's rule over a branch's last ``SAMPLES`` samples."""

    name = "window"

    def _store(self):
        return deque(maxlen=SAMPLES)


class ChangePoint:
    """The exact posterior under the family's own model: per branch, a
    distribution over the case of its last change (run lengths), each run with
    the Beta posterior of its samples, stepped once per case (a change with
    ``HAZARD``, its new rate uniform) and updated by the branch's samples."""

    name = "change-point"

    def begin(self, world: RegimeWorld, rates, history) -> None:
        self.parents = {v.var: v.parents[0] for v in world.variables if v.var in world.learned}
        self.runs = {(var, branch): [(1.0, 1, 1)] for var in self.parents for branch in BRANCHES}
        for period, observation in history:
            self.resolve(period, observation)

    @staticmethod
    def step(runs, hazard: float = HAZARD):
        """A case passes: each run continues, or a new regime starts with a uniform rate."""
        total = sum(weight for weight, _, _ in runs)
        return [(weight * (1 - hazard), a, b) for weight, a, b in runs] + [(total * hazard, 1, 1)]

    @staticmethod
    def observe(runs, value: bool):
        updated = [(weight * (a if value else b) / (a + b), a + value, b + (not value)) for weight, a, b in runs]
        total = sum(weight for weight, _, _ in updated)
        return [(weight / total, a, b) for weight, a, b in updated]

    @staticmethod
    def predictive(runs) -> float:
        return sum(weight * a / (a + b) for weight, a, b in runs) / sum(weight for weight, _, _ in runs)

    def beliefs(self, observation, keys, budget):
        beliefs = {}
        for key in keys:
            var = key[:2]
            branch = "given" if observation.seen[(*self.parents[var], key[2])] else "without"
            beliefs[key] = self.predictive(self.step(self.runs[(var, branch)]))
        return beliefs

    def resolve(self, period, observation) -> None:
        labels = period.labels()
        for var, parent in self.parents.items():
            active = "given" if labels[parent] else "without"
            for branch in BRANCHES:
                runs = self.step(self.runs[(var, branch)])
                self.runs[(var, branch)] = self.observe(runs, labels[var]) if branch == active else runs


def beta_cdf(x: float, a: int, b: int) -> float:
    """P(rate <= x) under Beta(a, b) with integer a, b: the binomial tail
    P(Binomial(a + b - 1, x) >= a)."""
    n = a + b - 1
    return sum(math.comb(n, j) * x ** j * (1 - x) ** (n - j) for j in range(a, n + 1))


class ChangePointMedian(ChangePoint):
    """The same posterior, answered by its median: the Bayes action for the
    absolute error to the current rate, which the error to the exact posterior
    measures here. (The mean, ``change-point``, is the Bayes action for the
    Brier score and log loss of the outcomes.)"""

    name = "change-point-median"

    @staticmethod
    def predictive(runs) -> float:
        total = sum(weight for weight, _, _ in runs)
        live = [(weight / total, a, b) for weight, a, b in runs if weight > 1e-12 * total]
        low, high = 0.0, 1.0
        for _ in range(48):
            middle = (low + high) / 2
            if sum(weight * beta_cdf(middle, a, b) for weight, a, b in live) < 0.5:
                low = middle
            else:
                high = middle
        return (low + high) / 2


BROKEN_CONTROL = Counts
CONTROLS = {"counts": Counts, "window": Window, "change-point": ChangePoint, "change-point-median": ChangePointMedian}
