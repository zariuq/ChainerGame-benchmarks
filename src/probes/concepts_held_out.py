"""Concept invention on held-out generator families.

The concept family's kinds (single features, and, or, xor, parity) are those
reasoners are developed and tuned on. These are held out from them:
- ``implies`` (not a, or b) and ``nor`` (neither a nor b), which need a
  negated feature;
- ``xnor`` (a and b agree), which no feature taken alone, nor any sum of
  them, separates, like xor;
- ``majority`` (at least two of three).

The family scores whether a reasoner's learning carries over to concepts it
was not shaped around. Everything else is the concept family's: each
target's kind drawn on its own, labels flipped with probability ``NOISE``,
no rule stated.

Controls:
- ``bayes`` is the exact posterior predictive under this generator's prior;
- ``bayes-trained``, the broken control, is the same learner with the
  concept family's prior, which held-out concepts lie outside;
- ``naive`` and ``table`` are as in the concept family.
"""

from __future__ import annotations

import random

from . import concepts
from .concepts import ConceptWorld, Naive, Table, case  # noqa: F401

NAME = "concepts-held-out"
KINDS = ("implies", "nor", "xnor", "majority")
SIZES = {name: {**size, "kinds": KINDS} for name, size in concepts.SIZES.items()}
TARGET_KINDS = KINDS
LEARNED = True
MINED = concepts.MINED
LEARNED_REFERENCE = False


def build(rng: random.Random, size: dict) -> ConceptWorld:
    return concepts.build(rng, size)


class Bayes(concepts.Bayes):
    """The exact posterior predictive under the held-out generator's prior."""

    kinds = KINDS


class BayesTrained(concepts.Bayes):
    """The broken control: exact under the concept family's prior, which held-out concepts lie outside."""

    name = "bayes-trained"


BROKEN_CONTROL = BayesTrained
CONTROLS = {"bayes": Bayes, "bayes-trained": BayesTrained, "naive": Naive, "table": Table}
