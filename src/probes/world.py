"""Case worlds: binary variables per case (a period), in the statement
language's own shape, with exact posteriors by enumeration.

Every variable is one of
- a root: true with its prior, stated as a rule from the case's ``Period`` fact;
- a link: a noisy copy of exactly one parent, true with ``given`` when the
  parent is true and ``without`` when it is false (a two-sided CTV);
- an ``and`` or an ``or`` of two or more parents, which holds with certainty,
  so a variable with several causes is a certain combination of single-parent
  noisy links, as in the SupplyNet stages.

A link whose two probabilities are 0 or 1 (an exact copy of its parent, say)
and a root with prior 0 or 1 are deterministic: computed, never drawn.

Cases are independent unless a family links them. The exact posterior of a
case given its observed variables sums over the hidden roots and links; the
certain combinations follow from them.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field, replace

Var = tuple[str, str]  # (predicate, subject)
Key = tuple[str, str, str]  # (predicate, subject, period)
KINDS = ("root", "link", "and", "or")


@dataclass(frozen=True)
class Variable:
    predicate: str
    subject: str
    kind: str
    parents: tuple[Var, ...] = ()
    given: float = 0.0  # a root's prior; a link's P(true | parent)
    without: float = 0.0  # a link's P(true | not parent)

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown kind {self.kind!r}")
        needed = {"root": 0, "link": 1}.get(self.kind)
        if needed is not None and len(self.parents) != needed:
            raise ValueError(f"a {self.kind} has {needed} parent(s)")
        if self.kind in ("and", "or") and len(self.parents) < 2:
            raise ValueError(f"an {self.kind} combines two or more parents")

    @property
    def var(self) -> Var:
        return (self.predicate, self.subject)

    @property
    def stochastic(self) -> bool:
        """Drawn at random: a root or link whose probabilities are not all 0 or 1."""
        if self.kind == "root":
            return self.given not in (0.0, 1.0)
        if self.kind == "link":
            return not (self.given in (0.0, 1.0) and self.without in (0.0, 1.0))
        return False

    def p_true(self, values: dict[Var, bool]) -> float:
        """P(true) given the parents' values (0 or 1 for a certain combination)."""
        if self.kind == "root":
            return self.given
        if self.kind == "link":
            return self.given if values[self.parents[0]] else self.without
        combine = all if self.kind == "and" else any
        return 1.0 if combine(values[parent] for parent in self.parents) else 0.0


@dataclass(frozen=True)
class World:
    variables: tuple[Variable, ...]  # parents before children
    observable: frozenset[Var] = field(default_factory=frozenset)  # variables a case can show; the others are hidden

    def __post_init__(self):
        seen: set[Var] = set()
        for variable in self.variables:
            missing = [parent for parent in variable.parents if parent not in seen]
            if missing:
                raise ValueError(f"{variable.var} comes before its parents {missing}")
            if variable.var in seen:
                raise ValueError(f"{variable.var} is defined twice")
            seen.add(variable.var)

    @property
    def vars(self) -> list[Var]:
        return [variable.var for variable in self.variables]

    def sample(self, rng: random.Random) -> dict[Var, bool]:
        """A case: one draw per root and link in variable order."""
        values: dict[Var, bool] = {}
        for variable in self.variables:
            p = variable.p_true(values)
            values[variable.var] = rng.random() < p if variable.stochastic else p == 1.0
        return values

    def joint(self, values: dict[Var, bool]) -> float:
        probability = 1.0
        for variable in self.variables:
            p = variable.p_true(values)
            probability *= p if values[variable.var] else 1.0 - p
            if probability == 0.0:
                break
        return probability

    def ancestors(self, vars_) -> set[Var]:
        """The variables and all their ancestors."""
        by_var = {variable.var: variable for variable in self.variables}
        closed: set[Var] = set()
        stack = list(vars_)
        while stack:
            var = stack.pop()
            if var not in closed:
                closed.add(var)
                stack.extend(by_var[var].parents)
        return closed

    def posterior(self, evidence: dict[Var, bool], targets=None) -> dict[Var, float]:
        """P(true | evidence) for each target (every variable by default). Only
        the ancestors of the evidence and the targets matter, since every other
        variable has no shown or asked descendant and sums out, so the hidden
        roots and links among them are enumerated. Raises ``ValueError`` when the
        evidence is impossible."""
        wanted = list(self.vars) if targets is None else list(targets)
        relevant = self.ancestors([*evidence, *wanted])
        variables = [v for v in self.variables if v.var in relevant]
        free = [v for v in variables if v.stochastic and v.var not in evidence]
        totals = dict.fromkeys(wanted, 0.0)
        mass = 0.0
        for bits in itertools.product((False, True), repeat=len(free)):
            assignment = dict(zip((v.var for v in free), bits))
            values: dict[Var, bool] = {}
            probability = 1.0
            for variable in variables:
                p = variable.p_true(values)
                if variable.stochastic:
                    value = evidence[variable.var] if variable.var in evidence else assignment[variable.var]
                else:
                    value = p == 1.0
                    if variable.var in evidence and evidence[variable.var] != value:
                        probability = 0.0
                        break
                values[variable.var] = value
                if variable.stochastic:
                    probability *= p if value else 1.0 - p
                    if probability == 0.0:
                        break
            if probability == 0.0:
                continue
            mass += probability
            for var in wanted:
                if values[var]:
                    totals[var] += probability
        if mass == 0.0:
            raise ValueError("the evidence has probability zero")
        return {var: totals[var] / mass for var in wanted}


@dataclass(frozen=True)
class PublicWorld(World):
    """What a reasoner is given of a world (``public_view``). It cannot be
    sampled or asked for posteriors: the parameters behind them are masked."""

    learned: frozenset = frozenset()  # links whose rates the reasoner learns
    unknown: frozenset = frozenset()  # (link, branch) pairs the statements leave unknown
    stages: bool = False  # cases are stages in time
    layers: tuple = ()  # where each predicate sits within a case


def public_view(world: World) -> PublicWorld:
    """The world as a reasoner may read it: its variables with every
    parameter the statements leave unstated masked (a root's prior, a learned
    link's rates, a link's branch they leave unknown, ``unknown``: pairs of a
    link and "given" or "without") and without the variables it never names
    (``unnamed``, whose
    children become bare variables), every variable a case can show, and the
    public attributes its family names (``PUBLIC``). The scorer keeps the
    rest: hidden rates, a timeline, which variables matter, the concepts
    behind targets, hidden classes."""
    learned = frozenset(getattr(world, "learned", frozenset()))
    unknown = frozenset(getattr(world, "unknown", frozenset()))
    unnamed = frozenset(getattr(world, "unnamed", frozenset()))  # variables a reasoner is never told of
    variables = []
    for v in world.variables:
        if v.var in unnamed:
            continue
        if any(parent in unnamed for parent in v.parents):
            v = Variable(v.predicate, v.subject, "root")  # its cause is not named: a bare variable
        if v.kind == "root":
            v = replace(v, given=None)
        elif v.kind == "link" and v.var in learned:
            v = replace(v, given=None, without=None)
        elif v.kind == "link":
            v = replace(v, **{branch: None for var, branch in unknown if var == v.var})
        variables.append(v)
    variables = tuple(variables)
    shown = frozenset(world.observable) | frozenset(getattr(world, "shown", frozenset()))
    named = {name: getattr(world, name) for name in getattr(world, "PUBLIC", ())}
    return PublicWorld(variables, shown, **({"unknown": unknown} if unknown else {}), **named)


@dataclass(frozen=True)
class Period:
    """A case: its name and every variable's value. Its labels leave out the
    variables its world never labels (a world's ``unlabelled``), whose values
    the scorer alone keeps."""

    name: str
    values: dict[Var, bool]
    unlabelled: frozenset = frozenset()

    def labels(self) -> dict[Var, bool]:
        if not self.unlabelled:
            return self.values
        return {var: value for var, value in self.values.items() if var not in self.unlabelled}


@dataclass(frozen=True)
class Observation:
    """What a case shows when it is asked about: the observed variables, keyed by case."""

    period: str
    seen: dict[Key, bool]
