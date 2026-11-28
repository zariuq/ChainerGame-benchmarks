"""Generate the unknown-dependence problems with certified sharp intervals (offline; needs scipy).

    python -m probes.generate_credal --out src/probes/data/credal_problems.json

Each problem is a small ProofWriter-like theory: premises about one person
with marginals 1/4, 1/2 or 3/4, and certain rules making new attributes from
two earlier ones by ``And`` or ``Or``. The query is the last derived attribute
(prediction), or a premise given that the last derived attribute holds
(diagnosis). For each endpoint a linear program over the worlds finds the
extreme joint distribution. Its dual gives the endpoint's certificate in the
convention of ``certificates.py``. Rationals are read off the solver's floats
and kept only when the exact check passes, so every shipped interval is
certified independently of the solver.
"""

from __future__ import annotations

import argparse
import json
import random
from fractions import Fraction

from .certificates import CertificateError, check_sharp
from .credal import Problem, Rule

ATTRIBUTES = ("Big", "Cold", "Red", "Kind", "Quiet", "Smart", "Round", "Young", "Rough", "Green", "Blue", "Furry", "Nice", "White")
PEOPLE = ("anne", "bob", "charlie", "dave", "erin", "fiona", "gary", "harry")
SIZES = {"s": (3, 2), "m": (4, 3), "l": (6, 4)}  # premises, rules
MARGINALS = (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4))


def theory(rng: random.Random, size: str, index: int) -> dict:
    premises, rules_count = SIZES[size]
    person = rng.choice(PEOPLE)
    names = rng.sample(ATTRIBUTES, premises + rules_count)
    atoms = [(name, person) for name in names[:premises]]
    available = list(atoms)
    rules = []
    for name in names[premises:]:
        head = (name, person)
        body = tuple(rng.sample(available, 2))
        rules.append(Rule(head, rng.choice(("and", "or")), body))
        available.append(head)
    diagnosis = rng.random() < 0.5
    last = rules[-1].head
    if diagnosis:
        # a premise the last derived attribute depends on
        ancestors, frontier = set(), [last]
        by_head = {rule.head: rule for rule in rules}
        while frontier:
            atom = frontier.pop()
            if atom in by_head:
                frontier.extend(by_head[atom].body)
            elif atom not in ancestors:
                ancestors.add(atom)
        query, evidence = rng.choice(sorted(ancestors)), (last,)
    else:
        query, evidence = last, ()
    return {
        "name": f"{size}-{index}-{'diagnosis' if diagnosis else 'prediction'}",
        "size": size, "premises": atoms, "marginals": [rng.choice(MARGINALS) for _ in atoms],
        "rules": rules, "query": query, "evidence": evidence,
    }


def _rows(packet: dict) -> list[list[Fraction]]:
    rows = []
    for constraint in packet["constraints"]:
        lower, upper = Fraction(*constraint["lower"]), Fraction(*constraint["upper"])
        joint = [e and c for e, c in zip(constraint["event"], constraint["condition"])]
        rows.append([lower * c - j for c, j in zip(constraint["condition"], joint)])
        rows.append([j - upper * c for c, j in zip(constraint["condition"], joint)])
    return rows


def _endpoint(packet: dict, rows: list, direction: int, denominator: int) -> dict:
    """The certificate of one endpoint: direction 1 for the lower, -1 for the upper."""
    from scipy.optimize import linprog

    support = packet["evidence"]
    objective = [direction * (q and e) for q, e in zip(packet["query"], support)]
    answer = linprog(objective, A_ub=[[float(x) for x in row] for row in rows] or None, b_ub=[0] * len(rows) if rows else None,
                     A_eq=[list(map(int, support))], b_eq=[1], method="highs")
    if not answer.success:
        raise ValueError(answer.message)

    def rational(value):
        return Fraction(float(value)).limit_denominator(denominator)

    beta = rational(answer.eqlin.marginals[0])
    multipliers = [-rational(value) for value in answer.ineqlin.marginals]
    reduced = [c - beta * s + sum(a * row[i] for a, row in zip(multipliers, rows)) for i, (c, s) in enumerate(zip(objective, support))]
    weights = [*reduced, *multipliers, max(-beta, Fraction(0)), max(beta, Fraction(0)), Fraction(direction < 0), Fraction(direction > 0)]
    pair = lambda q: [q.numerator, q.denominator]  # noqa: E731
    return {"value": pair(direction * beta), "weights": list(map(pair, weights)), "witness": [pair(rational(x)) for x in answer.x]}


def certify(spec: dict) -> dict | None:
    """The problem with checked certificates, or None when the solver's rationals do not check."""
    bare = Problem(spec["name"], spec["size"], tuple(spec["premises"]), tuple(spec["marginals"]), tuple(spec["rules"]),
                   spec["query"], tuple(spec["evidence"]), ({}, {}))
    packet = bare.packet()
    rows = _rows(packet)
    for denominator in (10**6, 10**9):
        try:
            packet["certificates"] = [_endpoint(packet, rows, direction, denominator) for direction in (1, -1)]
            lower, upper = check_sharp(packet)
        except (CertificateError, ValueError):
            continue
        pair = lambda q: [q.numerator, q.denominator]  # noqa: E731
        return {
            "name": spec["name"], "size": spec["size"], "premises": [list(a) for a in spec["premises"]],
            "marginals": [pair(m) for m in spec["marginals"]],
            "rules": [{"head": list(r.head), "op": r.op, "body": [list(a) for a in r.body]} for r in spec["rules"]],
            "query": list(spec["query"]), "evidence": [list(a) for a in spec["evidence"]],
            "certificates": packet["certificates"], "expected": [pair(lower), pair(upper)],
        }
    return None


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="probes.generate_credal")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--per-size", type=int, default=60)
    args = parser.parse_args(argv)
    rng = random.Random(args.seed)
    problems, skipped = [], 0
    for size in SIZES:
        made = attempts = 0
        while made < args.per_size and attempts < args.per_size * 10:
            attempts += 1
            spec = theory(rng, size, attempts)
            # impossible evidence (no joint gives it mass) has no answer; skip it
            try:
                problem = certify(spec)
            except Exception:
                problem = None
            if problem is None:
                skipped += 1
                continue
            problems.append(problem)
            made += 1
    with open(args.out, "w") as out:
        out.write("[\n" + ",\n".join(json.dumps(problem, separators=(",", ":")) for problem in problems) + "\n]\n")
    print(f"{len(problems)} problems written, {skipped} skipped")


if __name__ == "__main__":
    main()
