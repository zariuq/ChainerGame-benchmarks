"""Concept invention: targets that follow a combination of features.

Each case shows k binary features, each true with probability 1/2, and asks
for every target. A target is a function of the features, its concept, of one
of five kinds:

- ``single``: one feature, or its negation;
- ``and`` / ``or``: of two features;
- ``xor``: two features, true when exactly one holds;
- ``parity``: three features, true when an odd number hold.

Each label is flipped with probability ``NOISE``. No rule names the concept:
the statements state no rule for the targets, so a reasoner has to find each
concept in the labelled cases. A reasoner that proposes its own rules is told
that features come before targets (``predicate_times``). On ``xor`` and
``parity`` every feature alone leaves the target at 1/2, so a reasoner that
weighs features one at a time learns nothing about them.

Each target's kind is drawn on its own, each kind equally likely, then its
concept uniformly within the kind, so a target's name says nothing of its
kind. The ceiling for a learner is the exact posterior predictive under that
prior given the labelled cases so far (``bayes``): every concept of the five
kinds over the features, its labels flipped with ``NOISE``. It reads only what
a reasoner reads. Controls: ``naive``, the broken
one, weighs each feature as independent evidence (naive Bayes with counted
rates); ``table`` counts each combination of features on its own.
"""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass

from .world import Var, Variable, World

NAME = "concepts"
LEARNED_REFERENCE = False  # its hidden parameters are not roots: no learned-model reference
SIZES = {
    "s": {"features": 4, "targets": 6},
    "m": {"features": 6, "targets": 10},
    "l": {"features": 8, "targets": 15},
}
KINDS = ("single", "and", "or", "xor", "parity")
TARGET_KINDS = ("xor", "parity")
NOISE = 0.1
LEARNED = True  # nothing about the targets is stated: everything is learned from the labelled cases
MINED = (16, 64)  # a reasoner that proposes rules: up to 16 new per fact, 64 live per consequent


WIDTH = {"single": 1, "and": 2, "or": 2, "xor": 2, "parity": 3, "implies": 2, "nor": 2, "xnor": 2, "majority": 3}
ORDERED = ("implies",)  # kinds whose members' order matters: implies(a, b) is not implies(b, a)


def value(concept: tuple, features: tuple[bool, ...]) -> bool:
    """A concept (kind, feature indices, negated) applied to a case's features."""
    kind, members, negated = concept
    bits = [features[index] for index in members]
    if kind == "single":
        return bits[0] != negated
    if kind == "and":
        return all(bits)
    if kind == "or":
        return any(bits)
    if kind == "implies":
        return not bits[0] or bits[1]
    if kind == "nor":
        return not any(bits)
    if kind == "xnor":
        return bits[0] == bits[1]
    if kind == "majority":
        return sum(bits) >= 2
    return sum(bits) % 2 == 1  # xor and parity


def family_of(features: int, kinds: tuple = KINDS) -> list[tuple]:
    """Every concept of the given kinds over ``features`` features."""
    indices = range(features)
    concepts = []
    for kind in kinds:
        if kind == "single":
            concepts += [("single", (index,), negated) for index in indices for negated in (False, True)]
        else:
            groups = itertools.permutations if kind in ORDERED else itertools.combinations
            concepts += [(kind, members, False) for members in groups(indices, WIDTH[kind])]
    return concepts


def log_prior(concepts: list[tuple], kinds: tuple = KINDS) -> list[float]:
    """Each kind equally likely, then uniform within the kind."""
    sizes = {kind: sum(1 for concept in concepts if concept[0] == kind) for kind in kinds}
    return [-math.log(len(kinds)) - math.log(sizes[concept[0]]) for concept in concepts]


@dataclass(frozen=True)
class ConceptWorld(World):
    """Features and targets, both stated like roots (no rule names a target's
    concept); ``concepts`` holds each target's, as (target, concept) pairs."""

    PUBLIC = ("layers",)  # what a reasoner may read of it (``world.public_view``)
    concepts: tuple = ()
    layers: tuple = (("Feature", 0), ("Target", 1))  # where each predicate sits, for a reasoner proposing rules

    @property
    def features(self) -> list[Var]:
        return [variable.var for variable in self.variables if variable.predicate == "Feature"]

    def sample(self, rng: random.Random) -> dict[Var, bool]:
        """One draw per variable in order: a feature's value, or a target's flip."""
        concepts = dict(self.concepts)
        values: dict[Var, bool] = {}
        for variable in self.variables:
            draw = rng.random()
            if variable.var in concepts:
                bits = tuple(values[feature] for feature in self.features)
                values[variable.var] = value(concepts[variable.var], bits) != (draw < NOISE)
            else:
                values[variable.var] = draw < variable.given
        return values

    def posterior(self, evidence: dict[Var, bool], targets=None) -> dict[Var, float]:
        """A target's probability given every feature: 1 - NOISE when its concept holds, NOISE otherwise."""
        concepts = dict(self.concepts)
        bits = tuple(evidence[feature] for feature in self.features)
        wanted = list(concepts) if targets is None else list(targets)
        return {target: 1 - NOISE if value(concepts[target], bits) else NOISE for target in wanted}


def build(rng: random.Random, size: dict) -> ConceptWorld:
    count = size["features"]
    variables = [Variable("Feature", f"f{index + 1}", "root", given=0.5) for index in range(count)]
    concepts = []
    kinds = size.get("kinds", KINDS)
    for index in range(size["targets"]):
        kind = rng.choice(kinds)  # each target's kind drawn on its own: the prior the ceiling uses
        drawn = rng.sample(range(count), WIDTH[kind])
        members = tuple(drawn) if kind in ORDERED else tuple(sorted(drawn))
        negated = kind == "single" and rng.random() < 0.5
        target = ("Target", f"y{index + 1}")
        variables.append(Variable(*target, "root", given=0.5))
        concepts.append((target, (kind, members, negated)))
    return ConceptWorld(tuple(variables), frozenset(v.var for v in variables if v.predicate == "Feature"), concepts=tuple(concepts))


def case(world: ConceptWorld, values: dict[Var, bool], rng: random.Random):
    """Every feature shows; every target is asked; a target's kind is its concept's."""
    evidence = {feature: values[feature] for feature in world.features}
    queries = [target for target, _ in world.concepts]
    kinds = {target: concept[0] for target, concept in world.concepts}
    return evidence, queries, kinds


class _Learner:
    """A control that learns from the labelled cases, reading only what a
    reasoner reads: ``fold`` takes one case, ``predict`` answers one target."""

    def begin(self, world: World, rates, history) -> None:
        self.features = [v.var for v in world.variables if v.predicate == "Feature"]
        self.targets = [v.var for v in world.variables if v.predicate == "Target"]
        self.setup()
        for period, observation in history:
            self.resolve(period, observation)

    def beliefs(self, observation, keys, budget):
        seen = {key[:2]: value for key, value in observation.seen.items()}
        bits = tuple(seen[feature] for feature in self.features)
        return {key: self.predict(key[:2], bits) for key in keys}

    def resolve(self, period, observation) -> None:
        labels = period.labels()
        bits = tuple(labels[feature] for feature in self.features)
        for target in self.targets:
            self.fold(target, bits, labels[target])


class Bayes(_Learner):
    """The exact posterior predictive under the generator's prior (the ceiling for a learner)."""

    name = "bayes"
    kinds = KINDS  # the generator's kinds: its prior

    def setup(self):
        self.concepts = family_of(len(self.features), self.kinds)
        prior = log_prior(self.concepts, self.kinds)
        self.log_weights = {target: list(prior) for target in self.targets}

    def fold(self, target, bits, label):
        hit, miss = math.log(1 - NOISE), math.log(NOISE)
        weights = self.log_weights[target]
        for index, concept in enumerate(self.concepts):
            weights[index] += hit if value(concept, bits) == label else miss

    def predict(self, target, bits):
        weights = self.log_weights[target]
        top = max(weights)
        mass = [math.exp(weight - top) for weight in weights]
        holds = sum(m for m, concept in zip(mass, self.concepts) if value(concept, bits))
        p_holds = holds / sum(mass)
        return p_holds * (1 - NOISE) + (1 - p_holds) * NOISE


class Naive(_Learner):
    """The broken control: each feature as independent evidence about the target (naive Bayes, Laplace counts)."""

    name = "naive"

    def setup(self):
        count = len(self.features)
        self.label_counts = {target: [0, 0] for target in self.targets}  # cases with the target false / true
        self.feature_counts = {target: [[0] * count, [0] * count] for target in self.targets}  # features true, by label

    def fold(self, target, bits, label):
        self.label_counts[target][label] += 1
        for index, bit in enumerate(bits):
            self.feature_counts[target][label][index] += bit

    def predict(self, target, bits):
        scores = []
        for label in (0, 1):
            n = self.label_counts[target][label]
            score = math.log((n + 1) / (sum(self.label_counts[target]) + 2))
            for index, bit in enumerate(bits):
                p = (self.feature_counts[target][label][index] + 1) / (n + 2)
                score += math.log(p if bit else 1 - p)
            scores.append(score)
        top = max(scores)
        return math.exp(scores[1] - top) / sum(math.exp(score - top) for score in scores)


class Table(_Learner):
    """Each combination of features counted on its own (Laplace per cell)."""

    name = "table"

    def setup(self):
        self.cells = {target: {} for target in self.targets}

    def fold(self, target, bits, label):
        cell = self.cells[target].setdefault(bits, [0, 0])
        cell[0] += label
        cell[1] += 1

    def predict(self, target, bits):
        true, total = self.cells[target].get(bits, [0, 0])
        return (true + 1) / (total + 2)


BROKEN_CONTROL = Naive
CONTROLS = {"bayes": Bayes, "naive": Naive, "table": Table}
