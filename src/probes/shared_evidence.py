"""Shared evidence and copies: count each piece of evidence once.

Each hidden fact is a root. Its evidence comes three ways:

- independent reports, each a noisy measurement of the fact;
- a study, itself a noisy measurement of the fact, cited by several papers,
  each citation a noisy copy of the study: the citations agree because they
  share the study, so beyond the study they add little;
- copies of a report: the same report under another identifier, an exact copy
  that adds nothing once the report itself is shown.

Each round is a case. It shows some of the evidence in one of three modes and
asks for the facts. A copy is entailed by its report, so showing it beside the
report must not move the answer; a new independent report may. A reasoner
that revises every shown statement as independent evidence counts copies and
shared citations again, which is the family's broken control.

Kinds, per queried fact: ``copies`` (a report of the fact and at least one of
its copies are shown), ``shared-source`` (two or more citations of one of its
studies are shown) and ``independent`` (neither).
"""

from __future__ import annotations

import random

from .world import Var, Variable, World

NAME = "shared-evidence"
SIZES = {
    "s": {"facts": 1, "reports": 2, "studies": 1, "citations": 3, "copies": 2},
    "m": {"facts": 2, "reports": 3, "studies": 2, "citations": 3, "copies": 2},
    "l": {"facts": 3, "reports": 3, "studies": 2, "citations": 4, "copies": 3},
}
TARGET_KINDS = ("copies", "shared-source")
MODES = ("independent", "copies", "shared-source")


def build(rng: random.Random, size: dict) -> World:
    variables, observable = [], set()
    for f in range(1, size["facts"] + 1):
        fact = ("Fact", f"x{f}")
        variables.append(Variable(*fact, "root", given=round(rng.uniform(0.2, 0.5), 2)))
        for r in range(1, size["reports"] + 1):
            report = ("Report", f"x{f}r{r}")
            variables.append(Variable(*report, "link", (fact,), round(rng.uniform(0.7, 0.9), 2), round(rng.uniform(0.1, 0.3), 2)))
            observable.add(report)
            for k in range(1, size["copies"] + 1):
                copy = ("Copy", f"x{f}r{r}k{k}")
                variables.append(Variable(*copy, "link", (report,), 1.0, 0.0))
                observable.add(copy)
        for s in range(1, size["studies"] + 1):
            study = ("Study", f"x{f}s{s}")
            variables.append(Variable(*study, "link", (fact,), round(rng.uniform(0.75, 0.9), 2), round(rng.uniform(0.1, 0.25), 2)))
            for c in range(1, size["citations"] + 1):
                citation = ("Cite", f"x{f}s{s}c{c}")
                variables.append(Variable(*citation, "link", (study,), 0.95, 0.05))
                observable.add(citation)
    return World(tuple(variables), frozenset(observable))


def _of(world: World) -> dict[str, dict]:
    """Per fact: its reports with their copies, and its studies with their citations."""
    by_var = {variable.var: variable for variable in world.variables}
    facts: dict[str, dict] = {}
    for variable in world.variables:
        if variable.predicate == "Fact":
            facts[variable.subject] = {"reports": {}, "studies": {}}
    for variable in world.variables:
        if variable.predicate == "Report":
            facts[variable.parents[0][1]]["reports"][variable.var] = []
        elif variable.predicate == "Study":
            facts[variable.parents[0][1]]["studies"][variable.var] = []
    for variable in world.variables:
        if variable.predicate == "Copy":
            report = variable.parents[0]
            facts[by_var[report].parents[0][1]]["reports"][report].append(variable.var)
        elif variable.predicate == "Cite":
            study = variable.parents[0]
            facts[by_var[study].parents[0][1]]["studies"][study].append(variable.var)
    return facts


def case(world: World, values: dict[Var, bool], rng: random.Random) -> tuple[dict[Var, bool], list[Var], dict[Var, str]]:
    """The round's mode decides what it shows: some reports (independent); some
    reports and copies of them (copies); or two or more citations of a study
    and some reports (shared-source). Every fact is asked."""
    mode = rng.choice(MODES)
    shown: list[Var] = []
    for fact, parts in _of(world).items():
        reports = list(parts["reports"])
        picked = [report for report in reports if rng.random() < 0.6] or [rng.choice(reports)]
        shown += picked
        if mode == "copies":
            for report in picked:
                copies = parts["reports"][report]
                shown += rng.sample(copies, rng.randint(1, len(copies)))
        elif mode == "shared-source":
            study = rng.choice(list(parts["studies"]))
            citations = parts["studies"][study]
            shown += rng.sample(citations, rng.randint(2, len(citations)))
    evidence = {var: values[var] for var in shown}
    queries = [variable.var for variable in world.variables if variable.predicate == "Fact"]
    kinds = {}
    for fact in queries:
        parts = _of(world)[fact[1]]
        if any(report in evidence and any(copy in evidence for copy in copies) for report, copies in parts["reports"].items()):
            kinds[fact] = "copies"
        elif any(sum(citation in evidence for citation in citations) >= 2 for citations in parts["studies"].values()):
            kinds[fact] = "shared-source"
        else:
            kinds[fact] = "independent"
    return evidence, queries, kinds
