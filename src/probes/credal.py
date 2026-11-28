"""Unknown dependence: when the evidence leaves a probability undetermined, the
right answer is an interval.

A problem has premise atoms with known marginal probabilities and certain
rules: a derived atom is the ``And`` or the ``Or`` of two atoms. Nothing is
said about how the premises depend on each other. The query is a derived atom
(prediction), or a premise given that a derived atom holds (diagnosis). Over
every joint distribution that has the stated marginals (and gives the
evidence positive mass) the query's probability ranges over an interval
``[L, U]``, the sharp answer. It is a point only when the dependence does not
matter.

Every problem ships with certificates of both endpoints, which the harness
checks in exact arithmetic when it loads them (``certificates.py``): weights
that combine the problem's linear constraints into each bound, and joint
distributions that attain it. The certificates are made offline by
``generate_credal.py``.

The statements are ground: each problem's atoms carry the problem's name as
their last argument, premises are facts with their marginal as strength
(``(STV 0.75 1)``), and rules are certain:

    (: rule-red-bob-p3 (Implication (And (Big bob p3) (Cold bob p3)) (Red bob p3)) (CTV (STV 1 1) (STV 0 1)))
    (: premise-big-bob-p3 (Big bob p3) (STV 0.75 1))

Scoring, per answered query: ``admissible`` (the point lies in the sharp
interval), ``sound`` (the answer's interval contains it; a point is sound only
when the sharp answer is a point), ``width_excess`` (for interval answers, how
much wider than the sharp interval), ``distance`` (from the point to the
interval) and ``overcommitted`` (the sharp interval straddles 1/2 but the
answer lies on one side). Kinds: ``closed`` (the sharp answer is a point) and
``open`` (dependence matters).
"""

from __future__ import annotations

import json
import random
import resource
import time
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cache
from pathlib import Path

from supplynet.game import INTERVAL_TOLERANCE, Bounded
from supplynet.metta import _certain, _number, query  # noqa: F401  (query is part of the interface)

from .certificates import check_sharp
from .statements import compound

NAME = "unknown-dependence"
DATA = Path(__file__).parent / "data" / "credal_problems.json"
SIZES = ("s", "m", "l")
TARGET_KINDS = ("open",)
Atom = tuple[str, str]


@dataclass(frozen=True)
class Rule:
    head: Atom
    op: str  # "and" | "or"
    body: tuple[Atom, Atom]


@dataclass(frozen=True, eq=False)  # identity: a problem holds its certificates as data
class Problem:
    name: str
    size: str
    premises: tuple[Atom, ...]
    marginals: tuple[Fraction, ...]
    rules: tuple[Rule, ...]
    query: Atom
    evidence: tuple[Atom, ...]
    certificates: tuple[dict, dict]

    def values(self, world: int) -> dict[Atom, bool]:
        """Premise ``i`` is bit ``i`` of the world; the rules follow in order."""
        values = {atom: bool(world >> i & 1) for i, atom in enumerate(self.premises)}
        for rule in self.rules:
            combine = all if rule.op == "and" else any
            values[rule.head] = combine(values[atom] for atom in rule.body)
        return values

    def packet(self) -> dict:
        worlds = 2 ** len(self.premises)
        table = [self.values(world) for world in range(worlds)]
        pair = lambda q: [q.numerator, q.denominator]  # noqa: E731
        return {
            "worlds": worlds,
            "constraints": [
                {"event": [row[atom] for row in table], "condition": [True] * worlds, "lower": pair(m), "upper": pair(m)}
                for atom, m in zip(self.premises, self.marginals)
            ],
            "query": [row[self.query] for row in table],
            "evidence": [all(row[atom] for atom in self.evidence) for row in table],
            "certificates": list(self.certificates),
        }

    @property
    def kind(self) -> str:
        lower, upper = sharp(self)
        return "closed" if lower == upper else "open"

    def independent(self) -> float:
        """P(query | evidence) with the premises independent."""
        joint = evidence = 0.0
        for world in range(2 ** len(self.premises)):
            values = self.values(world)
            p = 1.0
            for atom, m in zip(self.premises, self.marginals):
                p *= float(m) if values[atom] else 1 - float(m)
            if all(values[atom] for atom in self.evidence):
                evidence += p
                joint += p * values[self.query]
        return joint / evidence


@cache
def sharp(problem: Problem) -> tuple[Fraction, Fraction]:
    """The problem's sharp interval, from its checked certificates."""
    return check_sharp(problem.packet())


def _atom(data) -> Atom:
    return tuple(data)


def load(path: Path = DATA) -> list[Problem]:
    """The shipped problems, each certificate checked."""
    problems = []
    for entry in json.loads(path.read_text()):
        problem = Problem(
            entry["name"], entry["size"], tuple(map(_atom, entry["premises"])),
            tuple(Fraction(*m) for m in entry["marginals"]),
            tuple(Rule(_atom(r["head"]), r["op"], tuple(map(_atom, r["body"]))) for r in entry["rules"]),
            _atom(entry["query"]), tuple(map(_atom, entry["evidence"])),
            tuple(entry["certificates"]),
        )
        if sharp(problem) != tuple(Fraction(*bound) for bound in entry["expected"]):
            raise ValueError(f"{problem.name}: the certificates establish {sharp(problem)}, not {entry['expected']}")
        problems.append(problem)
    return problems


# The statements interface, over a round's problems keyed by round name.


@dataclass(frozen=True)
class Problems:
    """The game's problems, by the name their atoms carry (``p1``, ``p2``, ...)."""

    by_name: dict[str, Problem]


@dataclass(frozen=True)
class Observation:
    period: str
    seen: dict  # unused; the premises and evidence come from the problem


def _ground(atom: Atom, name: str) -> str:
    return f"({atom[0]} {atom[1]} {name})"


def rules(problems: Problems, rates=None, nested: bool = False) -> list[str]:
    lines = []
    for name, problem in problems.by_name.items():
        for rule in problem.rules:
            operator = "And" if rule.op == "and" else "Or"
            label = f"rule-{rule.head[0].lower()}-{rule.head[1]}-{name}"
            lines.append(_certain(label, compound(operator, [_ground(atom, name) for atom in rule.body], nested), _ground(rule.head, name)))
    return lines


def complete_predicates(problems: Problems) -> list[str]:
    return sorted({rule.head[0] for problem in problems.by_name.values() for rule in problem.rules})


def premise_facts(problem: Problem, name: str) -> list[str]:
    facts = [
        f"(: premise-{atom[0].lower()}-{atom[1]}-{name} {_ground(atom, name)} (STV {_number(float(m))} 1))"
        for atom, m in zip(problem.premises, problem.marginals)
    ]
    facts += [f"(: evidence-{atom[0].lower()}-{atom[1]}-{name} {_ground(atom, name)} (STV 1 1))" for atom in problem.evidence]
    return facts


class _Statements:
    """The statements module the backends read, bound to a game's problems."""

    def __init__(self, problems: Problems, nested: bool = False):
        self.problems, self.nested = problems, nested

    def rules(self, problems: Problems, rates=None) -> list[str]:
        return rules(problems, rates, self.nested)

    complete_predicates = staticmethod(complete_predicates)
    query = staticmethod(query)

    def observation_facts(self, observation: Observation) -> list[str]:
        return premise_facts(self.problems.by_name[observation.period], observation.period)

    @staticmethod
    def resolution_facts(period, observation) -> list[str]:
        return []


# Scoring.

CREDAL_METRICS = ("coverage", "admissible", "sound", "width_excess", "distance", "overcommitted")


def _score(answers: dict, keys: list, bounds: dict) -> dict:
    n = len(keys)
    answered = [key for key in keys if key in answers]
    tol = INTERVAL_TOLERANCE
    record = {"keys": n, "coverage": len(answered) / n}
    if not answered:
        return {**record, **dict.fromkeys(CREDAL_METRICS[1:], 0.0), "answered": 0}
    admissible = sound = excess = distance = over = 0.0
    for key in answered:
        lower, upper = (float(bound) for bound in bounds[key])
        point = float(answers[key])
        low, high = (answers[key].lower, answers[key].upper) if isinstance(answers[key], Bounded) else (point, point)
        admissible += lower - tol <= point <= upper + tol
        sound += low <= lower + tol and high >= upper - tol
        excess += max(0.0, (high - low) - (upper - lower))
        distance += max(0.0, lower - point, point - upper)
        over += lower < 0.5 < upper and (high < 0.5 or low > 0.5)
    m = len(answered)
    return {**record, "answered": m, "admissible": admissible / m, "sound": sound / m, "width_excess": excess / m,
            "distance": distance / m, "overcommitted": over / m}


def _mean(records: list[dict]) -> dict:
    keys = sum(r["keys"] for r in records)
    answered = sum(r["answered"] for r in records)
    mean = {"keys": keys, "answered": answered, "coverage": answered / keys if keys else 0.0}
    for field in CREDAL_METRICS[1:]:
        mean[field] = sum(r[field] * r["answered"] for r in records) / answered if answered else 0.0
    return mean


@dataclass(frozen=True)
class GameConfig:
    size: str = "s"
    seed: int = 7
    rounds: int = 20
    budget: int | None = None
    steps_per_query: float = 4.0
    nested: bool = False  # nested binary compounds in the rules (--compounds nested)


def run_game(config: GameConfig, backend, on_round=None, problems: list[Problem] | None = None) -> dict:
    pool = [p for p in (problems if problems is not None else load()) if p.size == config.size]
    chosen = random.Random(config.seed).sample(pool, min(config.rounds, len(pool)))
    named = Problems({f"p{index + 1}": problem for index, problem in enumerate(chosen)})
    # A reasoner reads the theories only; the certificates, which hold the answers, stay with the scorer.
    public = Problems({name: replace(problem, certificates=()) for name, problem in named.by_name.items()})
    statements = _Statements(public, config.nested)
    target = getattr(backend, "inner", backend)  # an outside reasoner's own object
    if hasattr(target, "statements"):
        target.statements = statements
    started = time.perf_counter()
    backend.begin(named if getattr(backend, "privileged", False) else public, None, [])
    setup_seconds = time.perf_counter() - started
    rounds = []
    for name, problem in named.by_name.items():
        key = (*problem.query, name)
        observation = Observation(name, {})
        budget = config.budget if config.budget is not None else max(1, round(config.steps_per_query))
        started = time.perf_counter()
        answers = backend.beliefs(observation, [key], budget)
        seconds = time.perf_counter() - started
        record = {"type": "round", "round": len(rounds) + 1, "problem": problem.name, "budget": budget, "seconds": round(seconds, 3),
                  **_score(answers, [key], {key: sharp(problem)}), "kind": problem.kind}
        rounds.append(record)
        if on_round:
            on_round(record)
    kinds = sorted({r["kind"] for r in rounds})
    seconds = sum(r["seconds"] for r in rounds)
    return {
        "type": "run-summary", "backend": backend.name, "stage": "probe", "family": NAME, "size": config.size, "seed": config.seed,
        "rounds": len(rounds), "budget": config.budget, "steps_per_query": config.steps_per_query if config.budget is None else None,
        "statements": len(rules(named)) + sum(len(premise_facts(p, n)) for n, p in named.by_name.items()),
        "setup_seconds": round(setup_seconds, 3), "seconds": round(seconds, 3),
        "ms_per_query": round(1000 * seconds / max(1, len(rounds)), 3),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        **_mean(rounds),
        "kinds": {kind: _mean([r for r in rounds if r["kind"] == kind]) for kind in kinds},
        **(backend.summary() if hasattr(backend, "summary") else {}),
    }


# Controls.


class Oracle:
    """The sharp interval, with its midpoint as the point."""

    name = "oracle"
    privileged = True  # reads the certificates

    def begin(self, problems: Problems, rates, history) -> None:
        self.problems = problems

    def beliefs(self, observation, keys, budget) -> dict:
        lower, upper = (float(bound) for bound in sharp(self.problems.by_name[observation.period]))
        return {key: Bounded((lower + upper) / 2, lower, upper) for key in keys}

    def resolve(self, period, observation) -> None:
        pass


class Independent:
    """The premises taken as independent: a point answer, one admissible joint among many."""

    name = "independent"

    def begin(self, problems: Problems, rates, history) -> None:
        self.problems = problems

    def beliefs(self, observation, keys, budget) -> dict:
        return {key: self.problems.by_name[observation.period].independent() for key in keys}

    def resolve(self, period, observation) -> None:
        pass


class Vacuous:
    """Every probability possible: sound, and as wide as can be."""

    name = "vacuous"

    def begin(self, problems: Problems, rates, history) -> None:
        pass

    def beliefs(self, observation, keys, budget) -> dict:
        return {key: Bounded(0.5, 0.0, 1.0) for key in keys}

    def resolve(self, period, observation) -> None:
        pass


CONTROLS = {"oracle": Oracle, "independent": Independent, "vacuous": Vacuous}


def qualify(sizes, seeds, rounds: int = 40) -> tuple[bool, list[str]]:
    """The oracle is sound and sharp; the independent control is unsound on open
    problems; the vacuous control is sound but wider than needed."""
    lines = ["Qualification of unknown-dependence: soundness and excess width per control, on open problems.", "",
             "| size | seed | open problems | oracle sound / excess | independent sound | vacuous excess | separates |", "|---" * 7 + "|"]
    ok = True
    for size in sizes:
        for seed in seeds:
            config = GameConfig(size=size, seed=seed, rounds=rounds)
            oracle, independent, vacuous = (run_game(config, control()) for control in (Oracle, Independent, Vacuous))
            open_ = lambda summary: summary["kinds"].get("open", {})  # noqa: E731
            separates = (
                oracle["sound"] == 1.0 and oracle["width_excess"] < 1e-12 and oracle["admissible"] == 1.0
                and open_(oracle).get("answered", 0) > 0
                and open_(independent).get("sound", 1.0) < 1.0 - 0.02
                and vacuous["sound"] == 1.0 and vacuous["width_excess"] > 0.02
            )
            ok &= separates
            lines.append(
                f"| {size} | {seed} | {open_(oracle).get('answered', 0)} | {oracle['sound']:.2f} / {oracle['width_excess']:.3f} | "
                f"{open_(independent).get('sound', float('nan')):.2f} | {vacuous['width_excess']:.3f} | {'yes' if separates else 'NO'} |"
            )
    return ok, lines
