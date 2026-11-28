"""A hidden class: indicators that agree because of a cause nobody names.

Each class is hidden: never shown, never labelled, and never named to a
reasoner. It drives several indicators and one target, each a noisy copy of
it: an indicator agrees with the class with probability ``a``, the target with
probability ``b``, both drawn for each class from ``GRID``. A case shows every
indicator and asks for every target. The statements state no rule: in the
public view the indicators and targets are bare variables, with each target
named after its class's indicators (``x{j}{i}``, ``y{j}``). A reasoner learns
from the labelled cases, which label indicators and targets only.

The indicators are independent given the class, not given the target. A
reasoner that takes them as independent evidence about the target counts
what they share several times and is overconfident: with five indicators of
accuracy 0.8 all on, the target's probability is about 0.8, not 0.98. A
reasoner that posits the class does not. The ceiling for a learner is the
exact posterior predictive under the generator's prior (``bayes``): for each
class, every pair (a, b) of ``GRID`` equally likely, given the labelled cases
so far. It reads only what a reasoner reads. The controls ``naive``, the
broken one (each indicator as independent evidence about the target), and
``table`` (each combination of indicators counted on its own) learn from the
labelled cases as well.
"""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass

from .world import Var, Variable, World

NAME = "latent"
SIZES = {"s": {"classes": 2, "indicators": 4}, "m": {"classes": 3, "indicators": 5}, "l": {"classes": 4, "indicators": 6}}
GRID = (0.6, 0.7, 0.8, 0.9)  # each class's indicator accuracy, and its target's, drawn from these
TARGET_KINDS = ("latent",)
LEARNED_REFERENCE = False  # what is hidden is a class and its accuracies, not roots' base rates
LEARNED = True  # nothing about the targets is stated: everything is learned from the labelled cases
MINED = (16, 64)  # a reasoner that proposes rules: up to 16 new per fact, 64 live per consequent


@dataclass(frozen=True)
class LatentWorld(World):
    """Its classes are never named in the public view (``unnamed``) and never
    labelled (``unlabelled``)."""

    PUBLIC = ("layers",)
    unnamed: frozenset = frozenset()
    unlabelled: frozenset = frozenset()
    layers: tuple = (("Indicator", 0), ("Target", 1))  # where each predicate sits, for a reasoner proposing rules


def build(rng: random.Random, size: dict) -> LatentWorld:
    variables, unnamed, observable = [], set(), set()
    for j in range(1, size["classes"] + 1):
        a, b = rng.choice(GRID), rng.choice(GRID)
        hidden = ("Class", f"z{j}")
        variables.append(Variable(*hidden, "root", given=0.5))
        unnamed.add(hidden)
        for i in range(1, size["indicators"] + 1):
            indicator = ("Indicator", f"x{j}{i}")
            variables.append(Variable(*indicator, "link", (hidden,), a, 1 - a))
            observable.add(indicator)
        variables.append(Variable("Target", f"y{j}", "link", (hidden,), b, 1 - b))
    return LatentWorld(tuple(variables), frozenset(observable), unnamed=frozenset(unnamed), unlabelled=frozenset(unnamed))


def case(world: LatentWorld, values: dict[Var, bool], rng: random.Random):
    """Every indicator shows; every target is asked."""
    evidence = {var: values[var] for var in world.vars if var in world.observable}
    queries = [v.var for v in world.variables if v.predicate == "Target"]
    return evidence, queries, {query: "latent" for query in queries}


def _groups(world: World) -> dict[Var, list[Var]]:
    """Each target's indicators, by name (``y{j}`` and ``x{j}{i}``)."""
    targets = [v.var for v in world.variables if v.predicate == "Target"]
    indicators = [v.var for v in world.variables if v.predicate == "Indicator"]
    return {target: [x for x in indicators if x[1][1:-1] == target[1][1:]] for target in targets}


class _Learner:
    def begin(self, world: World, rates, history) -> None:
        self.groups = _groups(world)
        self.setup()
        for period, observation in history:
            self.resolve(period, observation)

    def beliefs(self, observation, keys, budget):
        seen = {key[:2]: value for key, value in observation.seen.items()}
        return {key: self.predict(key[:2], tuple(seen[x] for x in self.groups[key[:2]])) for key in keys}

    def resolve(self, period, observation) -> None:
        labels = period.labels()
        for target, indicators in self.groups.items():
            self.fold(target, tuple(labels[x] for x in indicators), labels[target])


def _case_likelihood(bits, label, a, b) -> tuple[float, float]:
    """P(indicators, target | class) for class 0 and 1."""
    out = []
    for z in (False, True):
        p = 1.0
        for bit in bits:
            p *= a if bit == z else 1 - a
        out.append(p * (b if label == z else 1 - b))
    return out[0], out[1]


class Bayes(_Learner):
    """The exact posterior predictive under the generator's prior: each (a, b) of the grid equally likely."""

    name = "bayes"

    def setup(self):
        self.grid = list(itertools.product(GRID, GRID))
        self.log_weights = {target: [0.0] * len(self.grid) for target in self.groups}

    def fold(self, target, bits, label):
        weights = self.log_weights[target]
        for index, (a, b) in enumerate(self.grid):
            l0, l1 = _case_likelihood(bits, label, a, b)
            weights[index] += math.log(0.5 * l0 + 0.5 * l1)

    def predict(self, target, bits):
        weights = self.log_weights[target]
        top = max(weights)
        total = answer = 0.0
        for weight, (a, b) in zip(weights, self.grid):
            mass = math.exp(weight - top)
            z1 = z0 = 0.5
            for bit in bits:
                z1 *= a if bit else 1 - a
                z0 *= 1 - a if bit else a
            p_class = z1 / (z0 + z1)
            answer += mass * (p_class * b + (1 - p_class) * (1 - b))
            total += mass
        return answer / total


class Naive(_Learner):
    """The broken control: each indicator as independent evidence about the target (naive Bayes, Laplace counts)."""

    name = "naive"

    def setup(self):
        self.labels = {target: [0, 0] for target in self.groups}
        self.counts = {target: [[0] * len(xs), [0] * len(xs)] for target, xs in self.groups.items()}

    def fold(self, target, bits, label):
        self.labels[target][label] += 1
        for index, bit in enumerate(bits):
            self.counts[target][label][index] += bit

    def predict(self, target, bits):
        scores = []
        for label in (0, 1):
            n = self.labels[target][label]
            score = math.log((n + 1) / (sum(self.labels[target]) + 2))
            for index, bit in enumerate(bits):
                p = (self.counts[target][label][index] + 1) / (n + 2)
                score += math.log(p if bit else 1 - p)
            scores.append(score)
        top = max(scores)
        return math.exp(scores[1] - top) / sum(math.exp(s - top) for s in scores)


class Table(_Learner):
    """Each combination of indicators counted on its own (Laplace per cell)."""

    name = "table"

    def setup(self):
        self.cells = {target: {} for target in self.groups}

    def fold(self, target, bits, label):
        cell = self.cells[target].setdefault(bits, [0, 0])
        cell[0] += label
        cell[1] += 1

    def predict(self, target, bits):
        true, total = self.cells[target].get(bits, [0, 0])
        return (true + 1) / (total + 2)


BROKEN_CONTROL = Naive
CONTROLS = {"bayes": Bayes, "naive": Naive, "table": Table}
