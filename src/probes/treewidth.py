"""A treewidth ladder: the same kind of question on worlds whose treewidth grows.

A world is a square grid of cells, ``rows`` by ``rows``. A cell is a noisy-OR of the cell above it and the cell to
its left, and of its own leak:

    (: hit-up-r2c3 (Implication (Cell r1c3 $t) (Hit up-r2c3 $t)) (CTV (STV 0.7 1) (STV 0 1)))
    (: cell-r2c3 (Implication (Or (Hit up-r2c3 $t) (Hit left-r2c3 $t) (Leak r2c3 $t)) (Cell r2c3 $t)) (CTV (STV 1 1) (STV 0 1)))

The corner cell is a root. Leaks are roots, their base rates learned from the labelled cases. Hits are strong (0.8 to
0.95) and leaks rare (0.01 to 0.05), so evidence carries across the grid. A case shows the cells of the last column
and asks for the cells of the first, so every answer depends on evidence across the whole grid. A k-by-k grid has
treewidth k, so the sizes ``w2`` to ``w10`` are a ladder of treewidth.

The exact posterior is variable elimination (``eliminate``): one pass per case eliminates every variable but the asked
ones, in an order that takes a variable of fewest neighbours first, and each answer is a marginal of what remains. Its
cost grows as two to the elimination width; the tests check it against enumeration on small grids. Kinds: ``first``
(the asked cells). The broken control is the independent one, which combines each shown cell as if it were the only
one.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass

from .world import Var, Variable, World

NAME = "treewidth"
SIZES = {f"w{rows}": {"rows": rows} for rows in (2, 3, 4, 5, 6, 7, 8, 10)}
HITS = (0.8, 0.95)
LEAKS = (0.01, 0.05)
TARGET_KINDS = ("first",)


def _cell(r: int, c: int) -> Var:
    return ("Cell", f"r{r}c{c}")


def _factor(variable: Variable) -> tuple[tuple[Var, ...], dict]:
    """A variable's factor: its scope (itself, then its parents) and P(value | parents) for every assignment."""
    scope = (variable.var, *variable.parents)
    table = {}
    for values in itertools.product((False, True), repeat=len(scope)):
        assignment = dict(zip(scope, values))
        p = variable.p_true(assignment)
        table[values] = p if values[0] else 1.0 - p
    return scope, table


def _multiply(left, right):
    (ls, lt), (rs, rt) = left, right
    scope = ls + tuple(var for var in rs if var not in ls)
    li = [scope.index(var) for var in ls]
    ri = [scope.index(var) for var in rs]
    table = {}
    for values in itertools.product((False, True), repeat=len(scope)):
        p = lt[tuple(values[i] for i in li)]
        if p:
            q = rt[tuple(values[i] for i in ri)]
            if q:
                table[values] = p * q
    return scope, _dense(scope, table)


def _dense(scope, table):
    return {values: table.get(values, 0.0) for values in itertools.product((False, True), repeat=len(scope))}


def _sum_out(factor, var):
    scope, table = factor
    i = scope.index(var)
    rest = scope[:i] + scope[i + 1:]
    out = dict.fromkeys(itertools.product((False, True), repeat=len(rest)), 0.0)
    for values, p in table.items():
        out[values[:i] + values[i + 1:]] += p
    return rest, out


def _restrict(factor, evidence):
    scope, table = factor
    keep = [i for i, var in enumerate(scope) if var not in evidence]
    fixed = {i: evidence[var] for i, var in enumerate(scope) if var in evidence}
    rest = tuple(scope[i] for i in keep)
    out = {}
    for values, p in table.items():
        if all(values[i] == value for i, value in fixed.items()):
            out[tuple(values[i] for i in keep)] = p
    return rest, out


def eliminate(world: World, evidence: dict[Var, bool], targets: list[Var]) -> dict[Var, float]:
    """P(target | evidence) for each target, by one variable elimination over the evidence's and targets' ancestors.
    Raises ``ValueError`` when the evidence is impossible."""
    relevant = world.ancestors([*evidence, *targets])
    factors = [_restrict(_factor(v), evidence) for v in world.variables if v.var in relevant]
    keep = set(targets)
    hidden = {var for var in relevant if var not in evidence and var not in keep}
    while hidden:
        neighbours = {var: set() for var in hidden}
        for scope, _ in factors:
            for var in scope:
                if var in neighbours:
                    neighbours[var].update(scope)
        var = min(hidden, key=lambda v: (len(neighbours[v]), v))  # fewest neighbours first; ties by name
        touching = [f for f in factors if var in f[0]]
        factors = [f for f in factors if var not in f[0]]
        product = touching[0]
        for factor in touching[1:]:
            product = _multiply(product, factor)
        factors.append(_sum_out(product, var))
        hidden.discard(var)
    joint = factors[0]
    for factor in factors[1:]:
        joint = _multiply(joint, factor)
    scope, table = joint
    mass = sum(table.values())
    if mass == 0.0:
        raise ValueError("the evidence has probability zero")
    return {t: sum(p for values, p in table.items() if values[scope.index(t)]) / mass for t in targets}


@dataclass(frozen=True)
class GridWorld(World):
    """A grid world; its exact posterior is by variable elimination."""

    def posterior(self, evidence: dict[Var, bool], targets=None) -> dict[Var, float]:
        wanted = list(self.vars) if targets is None else list(targets)
        return eliminate(self, evidence, wanted)


def build(rng: random.Random, size: dict) -> GridWorld:
    rows = size["rows"]
    columns = size.get("columns", rows)  # square unless a test asks otherwise
    draw = lambda low, high: round(rng.uniform(low, high), 2)  # noqa: E731
    variables: list[Variable] = []
    for c in range(1, columns + 1):
        for r in range(1, rows + 1):
            cell = _cell(r, c)
            if (r, c) == (1, 1):
                variables.append(Variable(*cell, "root", given=draw(0.3, 0.6)))
                continue
            parts = []
            if r > 1:
                variables.append(Variable("Hit", f"up-r{r}c{c}", "link", (_cell(r - 1, c),), draw(*HITS), 0.0))
                parts.append(("Hit", f"up-r{r}c{c}"))
            if c > 1:
                variables.append(Variable("Hit", f"left-r{r}c{c}", "link", (_cell(r, c - 1),), draw(*HITS), 0.0))
                parts.append(("Hit", f"left-r{r}c{c}"))
            variables.append(Variable("Leak", f"r{r}c{c}", "root", given=draw(*LEAKS)))
            parts.append(("Leak", f"r{r}c{c}"))
            variables.append(Variable(*cell, "or", tuple(parts)))
    observable = frozenset(_cell(r, columns) for r in range(1, rows + 1))
    return GridWorld(tuple(variables), observable)


def case(world: GridWorld, values: dict[Var, bool], rng: random.Random):
    """The last column shows; the first column is asked."""
    evidence = {var: values[var] for var in world.vars if var in world.observable}
    rows = sum(1 for var in world.observable)
    queries = [_cell(r, 1) for r in range(1, rows + 1)]
    return evidence, queries, {query: "first" for query in queries}


def elimination_width(world: GridWorld, evidence: dict[Var, bool], targets: list[Var]) -> int:
    """The largest factor scope the elimination builds: its cost is two to this."""
    relevant = world.ancestors([*evidence, *targets])
    scopes = [set(v.var for v in [x]) | set(x.parents) for x in world.variables if x.var in relevant]
    scopes = [scope - set(evidence) for scope in scopes]
    hidden = {var for var in relevant if var not in evidence and var not in set(targets)}
    width = max(len(scope) for scope in scopes)
    while hidden:
        neighbours = {var: set() for var in hidden}
        for scope in scopes:
            for var in scope:
                if var in neighbours:
                    neighbours[var].update(scope)
        var = min(hidden, key=lambda v: (len(neighbours[v]), v))
        merged = set().union(*(scope for scope in scopes if var in scope))
        width = max(width, len(merged))
        scopes = [scope for scope in scopes if var not in scope] + [merged - {var}]
        hidden.discard(var)
    return width
