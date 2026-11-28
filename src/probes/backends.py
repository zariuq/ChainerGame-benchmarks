"""The controls every probe family is qualified against.

- ``Oracle``: the exact posterior of the case given what it shows.
- ``LearnedOracle``: the same with each root's base rate counted from the
  labelled cases (Laplace), which is all the statements say about roots: the
  ceiling for a reasoner that learns base rates from the history.
- ``Floor``: each variable's base rate in the labelled cases (Laplace).
- ``Independent``: Bayes' rule with every observed variable taken as
  independent evidence about the queried one, using the exact pairwise
  likelihoods. It is the best a reasoner can do while assuming independence,
  so where it falls short of the oracle, assuming independence is what fails.

A family qualifies when the oracle is exact, and the floor and the
independent control fall short of it where the family says they should.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

from .world import Key, Observation, Period, World


class Oracle:
    name = "oracle"
    privileged = True  # a control of the harness: it reads the world the scorer reads

    def begin(self, world: World, rates, history) -> None:
        # A family whose world changes over time passes its timeline (case name -> world) in ``rates``.
        self.world, self.timeline = world, rates if isinstance(rates, dict) else None

    def beliefs(self, observation: Observation, keys: list[Key], budget: int) -> dict[Key, float]:
        world = self.timeline[observation.period] if self.timeline else self.world
        posterior = world.posterior({key[:2]: value for key, value in observation.seen.items()}, targets=[key[:2] for key in keys])
        return {key: posterior[key[:2]] for key in keys}

    def resolve(self, period: Period, observation: Observation) -> None:
        pass

    def withdraw(self, names) -> None:
        """Nothing to forget: it learns nothing from labelled cases."""


class LearnedOracle:
    name = "learned-oracle"
    privileged = True  # a control of the harness: it reads the world the scorer reads

    def begin(self, world: World, rates, history) -> None:
        self.world = world
        self.true, self.cases = Counter(), Counter()
        for period, observation in history:
            self.resolve(period, observation)

    def beliefs(self, observation: Observation, keys: list[Key], budget: int) -> dict[Key, float]:
        # The world's own class, so a family's exact method (message passing on a
        # tree, the core of a world with lures) applies to the learned rates too.
        learned = replace(
            self.world,
            variables=tuple(
                replace(v, given=(self.true[v.var] + 1) / (self.cases[v.var] + 2))
                if v.kind == "root" and v.var in self.cases else v
                for v in self.world.variables
            ),
        )
        posterior = learned.posterior({key[:2]: value for key, value in observation.seen.items()}, targets=[key[:2] for key in keys])
        return {key: posterior[key[:2]] for key in keys}

    def resolve(self, period: Period, observation: Observation) -> None:
        labels = period.labels()
        self.told = getattr(self, "told", {})
        self.told[period.name] = labels
        for variable in self.world.variables:
            if variable.kind == "root" and variable.var in labels:  # a root no case labels keeps its rate
                self.cases[variable.var] += 1
                self.true[variable.var] += labels[variable.var]

    def withdraw(self, names) -> None:
        """Forget the labelled cases named, as if they had never been told."""
        for name in names:
            labels = self.told.pop(name, {})
            for variable in self.world.variables:
                if variable.kind == "root" and variable.var in labels:
                    self.cases[variable.var] -= 1
                    self.true[variable.var] -= labels[variable.var]


class Floor:
    name = "floor"

    def begin(self, world: World, rates, history) -> None:
        self.true, self.cases = Counter(), Counter()
        for period, observation in history:
            self.resolve(period, observation)

    def beliefs(self, observation: Observation, keys: list[Key], budget: int) -> dict[Key, float]:
        return {key: (self.true[key[:2]] + 1) / (self.cases[key[:2]] + 2) for key in keys}

    def resolve(self, period: Period, observation: Observation) -> None:
        self.told = getattr(self, "told", {})
        self.told[period.name] = period.labels()
        for var, value in period.labels().items():
            self.cases[var] += 1
            self.true[var] += value

    def withdraw(self, names) -> None:
        """Forget the labelled cases named, as if they had never been told."""
        for name in names:
            for var, value in self.told.pop(name, {}).items():
                self.cases[var] -= 1
                self.true[var] -= value


class Independent:
    name = "independent"
    privileged = True  # a control of the harness: it reads the world the scorer reads

    def begin(self, world: World, rates, history) -> None:
        self.world = world
        self.prior: dict = {}
        self.pairwise: dict = {}  # (queried, other) -> (P(other | queried true), P(other | queried false))

    def _pairwise(self, var, other):
        if (var, other) not in self.pairwise:
            self.pairwise[(var, other)] = tuple(self.world.posterior({var: value}, targets=[other])[other] for value in (True, False))
        return self.pairwise[(var, other)]

    def beliefs(self, observation: Observation, keys: list[Key], budget: int) -> dict[Key, float]:
        seen = {key[:2]: value for key, value in observation.seen.items()}
        answers = {}
        for key in keys:
            var = key[:2]
            if var not in self.prior:
                self.prior[var] = self.world.posterior({}, targets=[var])[var]
            p = self.prior[var]
            if p in (0.0, 1.0):
                answers[key] = p
                continue
            odds = p / (1 - p)
            for other in (other for other in seen if other != var):
                value = seen[other]
                when_true, when_false = self._pairwise(var, other)
                numerator = when_true if value else 1 - when_true
                denominator = when_false if value else 1 - when_false
                if numerator == 0.0 and denominator == 0.0:
                    continue
                if denominator == 0.0:
                    odds = float("inf")
                    break
                odds *= numerator / denominator
                if odds == 0.0:
                    break
            answers[key] = 1.0 if odds == float("inf") else odds / (1 + odds)
        return answers

    def resolve(self, period: Period, observation: Observation) -> None:
        pass
