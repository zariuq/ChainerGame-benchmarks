"""ctv-round of the exact CTV library, run phase by phase in a CeTTa session, with each phase's seconds and the
graph's size: the graph grown from the queries, the walk, the merge of joined parts, the kinds of the queried
parts, the program installed for them, and the answers. Used by the repros; needs only the library and a session."""
from __future__ import annotations

import os
import re
import time

NUMBER = re.compile(r"-?[0-9]+")

HELPERS = r"""
(= (phase-parts) (collapse (match &g (visit $part $i $part) $part)))
(= (phase-kinds $parts) (collapse (let $part (superpose $parts) (if (tree-part? $part) ($part tree) ($part bdd)))))
(= (phase-bdd? $kinds) (if (== (collapse (let ($part bdd) (superpose $kinds) $part)) ()) False True))
(= (phase-answers $kinds $queries)
   (collapse (let ($part $kind) (superpose $kinds)
      (let $answers (if (== $kind tree) (tree-answers $part $queries) (answer-part $part $queries)) (superpose $answers)))))
(= (phase-count-nodes) (length (collapse (match &g (node $x) $x))))
(= (phase-count-edges) (length (collapse (match &g (edge $x $y) $x))))
(= (phase-count-joins) (length (collapse (match &g (joined $a $b) $a))))
(= (phase-count-kb) (length (collapse (match &kb $x $x))))
(= (phase-largest $parts) (phase-max (collapse (let $p (superpose $parts) (length (part-order $p)))) 0))
(= (phase-max $xs $m) (if (== $xs ()) $m (phase-max (cdr-atom $xs) (if (> (car-atom $xs) $m) (car-atom $xs) $m))))
"""


def _forms(source: str) -> list[str]:
    forms, depth, current = [], 0, []
    for line in source.strip().splitlines():
        current.append(line.strip())
        depth += line.count("(") - line.count(")")
        if depth == 0 and current:
            forms.append(" ".join(current))
            current = []
    return forms


def install(session) -> None:
    for form in _forms(HELPERS):
        session.call(f"(add-atom &self {form})")


def _number(session, source: str) -> int:
    found = NUMBER.findall(session.call(source))
    return int(found[-1]) if found else -1


def run(session, queries: str, answer: bool = True) -> tuple[str, dict, dict]:
    """ctv-round on ``queries`` (a MeTTa list of goals), phase by phase: (the answers' reply, phase seconds, sizes).
    With ``answer`` false it stops once the graph is built, its parts known and the program installed."""
    phases: dict = {}

    def timed(name: str, source: str) -> str:
        started = time.perf_counter()
        reply = session.call(source)
        phases[name] = round(time.perf_counter() - started, 4)
        return reply

    timed("reset", "(ctv-reset!)")
    timed("live", "(mark-live-periods!)")
    timed("graph", f"(grow-graph! {queries})")
    timed("walk", "(walk-all (roots) 0)")
    timed("merge", "(merge-joined!)")
    sizes = {"kb": _number(session, "(phase-count-kb)"), "nodes": _number(session, "(phase-count-nodes)"),
             "edges": _number(session, "(phase-count-edges)"), "joins": _number(session, "(phase-count-joins)")}
    timed("kinds", f"(let $k (phase-kinds (queried-parts {queries})) (add-atom &g (phase-kinds-of $k)))")
    kinds = session.call("(match &g (phase-kinds-of $k) $k)")
    sizes["parts"] = kinds.count(" tree)") + kinds.count(" bdd)")
    sizes["bdd_parts"] = kinds.count(" bdd)")
    sizes["largest_part"] = _number(session, "(phase-largest (phase-parts))")
    if sizes["bdd_parts"]:
        timed("facts", "(install-facts!)")
        timed("rules", "(install-rules!)")
    if not answer:
        return "", phases, sizes
    reply = timed("answer", f"(match &g (phase-kinds-of $k) (phase-answers $k {queries}))")
    return reply, phases, sizes


def answer_detail(session, query: str) -> dict:
    """The steps of answer-part for a round with one BDD part, after ``run`` built the graph and installed the
    program, each timed: the walk-order sort, priming each node's BDD in that order, the evidence's BDD, its
    weighted model count, and the query's. Also the BDD store's node count and the apply cache's size."""
    phases: dict = {}

    def timed(name: str, source: str) -> str:
        started = time.perf_counter()
        reply = session.call(source)
        phases[name] = round(time.perf_counter() - started, 4)
        return reply

    timed("order", "(let* (($p (car-atom (phase-parts))) ($o (seconds-of (by-index (part-order $p))))) (add-atom &g (phase-order $o)))")
    timed("prime", "(match &g (phase-order $o) (prime $o))")
    phases["bdd_nodes_after_prime"] = _number(session, "(length (collapse (match &bdd (bdd-node $i $v $l $h) $i)))")
    timed("evidence", "(match &g (phase-order $o) (let $e (?prob-bdd-ev (evidence-of $o)) (add-atom &g (phase-ev $e))))")
    phases["bdd_nodes_after_evidence"] = _number(session, "(length (collapse (match &bdd (bdd-node $i $v $l $h) $i)))")
    phases["apply_cache"] = _number(session, "(length (collapse (match &apply-cache (cached $op $f $g $r) $r)))")
    timed("wmc_evidence", "(match &g (phase-ev $e) (wmc-log $e))")
    timed("query", f"(match &g (phase-ev $e) (let $q (?prob-bdd {query}) (wmc-log (apply-bdd bdd-and $q $e))))")
    return phases


def inversions(xs: list[int]) -> int:
    def go(a):
        if len(a) < 2:
            return a, 0
        m = len(a) // 2
        (left, x), (right, y) = go(a[:m]), go(a[m:])
        out, i, j, c = [], 0, 0, x + y
        while i < len(left) and j < len(right):
            if left[i] <= right[j]:
                out.append(left[i]); i += 1
            else:
                out.append(right[j]); j += 1; c += len(left) - i
        return out + left[i:] + right[j:], c
    return go(xs)[1]


def order_inversions(session) -> tuple[int, int]:
    """The first part's (visit part i x) atoms in the order a match returns them: (their number, its inversions)."""
    idx = [int(x) for x in re.findall(r"\((\d+) \(", session.call("(part-order (car-atom (phase-parts)))"))]
    return len(idx), inversions(idx)


def answer(session, queries: str) -> tuple[str, float]:
    started = time.perf_counter()
    reply = session.call(f"(match &g (phase-kinds-of $k) (phase-answers $k {queries}))")
    return reply, round(time.perf_counter() - started, 4)
