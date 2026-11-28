"""The MeTTa a reasoner receives for a case world: one rule per link and
combination, each case's observed variables, the labels of a resolved case,
and belief queries. It is the same ``statements`` interface as the SupplyNet
stages', so their backends run every probe family unchanged.

    (: hit-c1e1 (Implication (Cause c1 $t) (Hit c1e1 $t)) (CTV (STV 0.8 1) (STV 0 1)))
    (: effect-e1 (Implication (Or (Hit c1e1 $t) (Leak e1 $t)) (Effect e1 $t)) (CTV (STV 1 1) (STV 0 1)))

A link is a two-sided CTV from its one parent; an ``and`` or ``or`` is a
certain rule over one ``And`` / ``Or`` of all its parents, as the SupplyNet
stages write theirs. ``nested`` states the same rules with nested binary
compounds, (Or a (Or b c)), the logically equal form a reasoner should answer
alike (``--compounds nested``). Roots have no
rule: as in the SupplyNet stages, their base rates come from the labelled
cases (a certain rule would state each root's value as a conclusion, which a
reasoner may rightly let override the evidence).

A link whose rates the reasoner must learn (``learned``, or one the world
lists in its ``learned``) is stated with SupplyNet's weak prior in place of
its rates, as with SupplyNet's learned rules, and ``review`` gives the
``RuleTruth`` query of such a rule. A branch the statements leave unknown (a
world's ``unknown``) is stated with confidence 0, ``(STV 0.5 0)``: no
evidence, so any rate is consistent with what is stated.
"""

from __future__ import annotations

from types import SimpleNamespace

from supplynet.metta import PRIOR, _certain, _number, query, review  # noqa: F401  (query and review are part of the interface)

from .world import Key, Observation, Period, Var, World


def _atom(var: Var, period: str = "$t") -> str:
    predicate, subject = var
    return f"({predicate} {subject} {period})"


def compound(operator: str, atoms: list[str], nested: bool = False) -> str:
    """(Op a b c), or with ``nested`` (Op a (Op b c)); one atom stands alone."""
    if len(atoms) == 1:
        return atoms[0]
    if nested:
        return f"({operator} {atoms[0]} {compound(operator, atoms[1:], True)})"
    return f"({operator} {' '.join(atoms)})"


def _branch(rate) -> str:
    """A branch's truth value: its rate with confidence 1, or, unknown, confidence 0."""
    return UNKNOWN if rate is None else f"(STV {_number(rate)} 1)"


UNKNOWN = "(STV 0.5 0)"  # a branch the statements leave unknown: no evidence


def _name(var: Var) -> str:
    predicate, subject = var
    return f"{predicate.lower()}-{subject}"


def rules(world: World, rates=None, nested: bool = False, learned: bool = False, *, prior: str = PRIOR) -> list[str]:
    taught = getattr(world, "learned", frozenset())
    lines = []
    for variable in world.variables:
        atom = _atom(variable.var)
        if variable.kind == "root":
            continue
        if variable.kind == "link":
            ctv = (prior if variable.stochastic and (learned or variable.var in taught)
                   else f"(CTV {_branch(variable.given)} {_branch(variable.without)})")
            lines.append(f"(: {_name(variable.var)} (Implication {_atom(variable.parents[0])} {atom}) {ctv})")
        else:
            operator = "And" if variable.kind == "and" else "Or"
            lines.append(_certain(_name(variable.var), compound(operator, [_atom(parent) for parent in variable.parents], nested), atom))
    return lines


def argument_sorts(world: World) -> dict[str, tuple[str, ...]]:
    """For a world whose cases are stages in time (``stages``), each
    predicate's argument sorts: its subject an object, its case a stage. A
    reasoner that tracks how a rule's rate changes over time can tell from
    them which rules range over time. Other worlds declare none."""
    if not getattr(world, "stages", False):
        return {}
    return {predicate: ("Object", "Stage") for predicate in sorted({variable.predicate for variable in world.variables})}


def predicate_times(world: World) -> dict[str, tuple[int, int]]:
    """For a reasoner that proposes its own rules, where each predicate sits in
    time: every fact refers to the case in its last argument, and a world's
    ``layers`` order its predicates within a case, lower layers first. Worlds
    without layers give none."""
    return {predicate: (2, layer) for predicate, layer in getattr(world, "layers", ())}


def complete_predicates(world: World) -> list[str]:
    """The predicates of certain combinations, which hold exactly when their rule says so."""
    return sorted({variable.predicate for variable in world.variables if not variable.stochastic})


def _fact(key: Key, value: bool) -> str:
    predicate, subject, period = key
    return f"(: {predicate.lower()}-{subject}-{period} ({predicate} {subject} {period}) (STV {1 if value else 0} 1))"


def observation_facts(observation: Observation) -> list[str]:
    return [_fact(key, value) for key, value in observation.seen.items()]


def resolution_facts(period: Period, observation: Observation) -> list[str]:
    """The labels of the case's variables that its observation did not show."""
    return [
        _fact((*var, period.name), value) for var, value in period.labels().items() if (*var, period.name) not in observation.seen
    ]


# The same statements with nested binary compounds.
nested = SimpleNamespace(
    rules=lambda world, rates=None, learned=False, prior=PRIOR: rules(world, rates, nested=True, learned=learned, prior=prior),
    review=review,
    argument_sorts=argument_sorts,
    predicate_times=predicate_times,
    complete_predicates=complete_predicates,
    observation_facts=observation_facts,
    resolution_facts=resolution_facts,
    query=query,
)
