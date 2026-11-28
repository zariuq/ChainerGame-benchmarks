"""Ranking hypotheses: which candidate mechanism carries an effect.

A variant shifts the expression of several genes, and exactly one of them mediates the variant's effect on a trait.
Every gene's expression follows the variant, so every gene is associated with the trait; only the mediator carries
it. The statements give each candidate mechanism as rules, with whether a gene mediates as a root no case labels:

    (: through-g2 (Implication (And (Mediates g2 $t) (Expression g2 $t)) (Through g2 $t)) (CTV (STV 1 1) (STV 0 1)))
    (: mediated-y (Implication (Or (Through g1 $t) (Through g2 $t) (Through g3 $t)) (Mediated y $t)) (CTV (STV 1 1) (STV 0 1)))
    (: trait-y (Implication (Mediated y $t) (Trait y $t)) (CTV (STV 0.9 1) (STV 0.1 1)))

The expressions' and the trait's rates are stated; which gene mediates is the hypothesis. A labelled case records the
variant, every expression and the trait. A case shows the variant and every expression, and asks, for each gene,
whether it mediates (``hypothesis``, whose exact answer is the truth: 1 for the mediator, 0 for the others) and the
trait (``prediction``).

The ceiling for a learner is ``bayes``: exact model comparison over which gene mediates, each equally likely a priori
(the generator's prior), given the labelled cases. Genes whose expressions agree in most cases are hard to tell
apart, so its posterior stays spread over them until cases where they disagree arrive. The broken control,
``separate``, tests each gene on its own against the hypothesis that none mediates. Each correlated gene then looks
like the mediator, because rival explanations are never weighed against each other.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .world import Var, Variable, World

NAME = "mechanisms"
SIZES = {"s": {"genes": 3}, "m": {"genes": 6}, "l": {"genes": 10}}
TARGET_KINDS = ("hypothesis",)
LEARNED_REFERENCE = False  # the hidden part is which gene mediates, not roots' base rates
RECORDED = ("Variant", "Expression", "Trait")


def build(rng: random.Random, size: dict) -> World:
    """Expressions follow the variant closely (0.96 to 0.995) and the trait is noisy, so genes agree in most cases
    and the labelled cases leave the mediator genuinely uncertain: a ranking must be calibrated, not just right."""
    genes = size["genes"]
    mediator = rng.randrange(1, genes + 1)
    draw = lambda low, high: round(rng.uniform(low, high), 3)  # noqa: E731
    variables = [Variable("Variant", "v1", "root", given=draw(0.3, 0.7))]
    for j in range(1, genes + 1):
        variables.append(Variable("Expression", f"g{j}", "link", (("Variant", "v1"),), draw(0.96, 0.995), draw(0.005, 0.04)))
    for j in range(1, genes + 1):
        variables.append(Variable("Mediates", f"g{j}", "root", given=1.0 if j == mediator else 0.0))
        variables.append(Variable("Through", f"g{j}", "and", (("Mediates", f"g{j}"), ("Expression", f"g{j}"))))
    variables.append(Variable("Mediated", "y", "or", tuple(("Through", f"g{j}") for j in range(1, genes + 1))))
    variables.append(Variable("Trait", "y", "link", (("Mediated", "y"),), draw(0.6, 0.75), draw(0.25, 0.4)))
    observable = frozenset(v.var for v in variables if v.predicate in ("Variant", "Expression"))
    unlabelled = frozenset(v.var for v in variables if v.predicate not in RECORDED)
    return MechanismWorld(tuple(variables), observable, unlabelled=unlabelled)


@dataclass(frozen=True)
class MechanismWorld(World):
    """Its ``unlabelled`` variables (which gene mediates, and the paths) are never labelled."""

    unlabelled: frozenset = frozenset()


def _genes(world: World) -> list[str]:
    return [v.subject for v in world.variables if v.predicate == "Expression"]


def case(world: World, values: dict[Var, bool], rng: random.Random):
    evidence = {var: values[var] for var in world.vars if var in world.observable}
    queries = [("Mediates", g) for g in _genes(world)] + [("Trait", "y")]
    kinds = {query: "prediction" if query[0] == "Trait" else "hypothesis" for query in queries}
    return evidence, queries, kinds


class _Ranker:
    """Reads the stated trait rates and the labelled cases' expressions and traits."""

    def begin(self, world, rates, history) -> None:
        self.genes = _genes(world)
        trait = next(v for v in world.variables if v.var == ("Trait", "y"))
        self.given, self.without = trait.given, trait.without
        self.log_like = {g: 0.0 for g in self.genes}  # log P(traits | g mediates)
        self.log_null = 0.0  # log P(traits | none mediates)
        for period, observation in history:
            self.resolve(period, observation)

    def _p(self, mediated: bool, trait: bool) -> float:
        p = self.given if mediated else self.without
        return p if trait else 1 - p

    def resolve(self, period, observation) -> None:
        labels = period.labels()
        trait = labels[("Trait", "y")]
        for g in self.genes:
            self.log_like[g] += math.log(self._p(labels[("Expression", g)], trait))
        self.log_null += math.log(self._p(False, trait))

    def beliefs(self, observation, keys, budget):
        seen = {key[:2]: value for key, value in observation.seen.items()}
        weights = self.hypotheses()
        out = {}
        for key in keys:
            predicate, subject = key[:2]
            if predicate == "Mediates":
                out[key] = weights[subject]
            else:
                total = sum(weights.values()) or 1.0
                out[key] = sum(w * (self.given if seen[("Expression", g)] else self.without) for g, w in weights.items()) / total
        return out


class Bayes(_Ranker):
    """Exact model comparison: P(gene mediates | labelled cases), each gene equally likely a priori."""

    name = "bayes"

    def hypotheses(self) -> dict[str, float]:
        top = max(self.log_like.values())
        mass = {g: math.exp(v - top) for g, v in self.log_like.items()}
        total = sum(mass.values())
        return {g: m / total for g, m in mass.items()}


class Separate(_Ranker):
    """The broken control: each gene tested alone against no mediator, with no rival weighed against it."""

    name = "separate"

    def hypotheses(self) -> dict[str, float]:
        return {g: _logistic(v - self.log_null) for g, v in self.log_like.items()}


def _logistic(x: float) -> float:
    return 1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x) / (1 + math.exp(x))


BROKEN_CONTROL = Separate
CONTROLS = {"bayes": Bayes, "separate": Separate}
