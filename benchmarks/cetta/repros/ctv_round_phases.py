"""ctv-round of the exact CTV library, run phase by phase in a CeTTa session, with each phase's seconds and the
graph's size: the graph grown from the queries, the walk, the merge of joined parts, the kinds of the queried
parts, and the answers. Used by the repros; needs only the library and a session."""
from __future__ import annotations

import os
import re
import time

NUMBER = re.compile(r"-?[0-9]+")

HELPERS = r"""
(= (phase-parts) (collapse (match &g (visit $part $i $part) $part)))
(= (phase-part-order $part) (collapse (match &g (visit $part $i $x) ($i $x))))
(= (phase-kinds $parts) (collapse (let $part (superpose $parts) (if (tree-part? $part) ($part tree) ($part loop)))))
(= (phase-answers $kinds $queries)
   (collapse (let ($part $kind) (superpose $kinds)
      (let* (($qs (part-queries $part))
             ($answers (if (== $kind tree) (tree-answers $part $qs) (loop-answers $part $qs))))
         (superpose $answers)))))
(= (phase-count-nodes) (length (collapse (match &g (node $x) $x))))
(= (phase-count-edges) (length (collapse (match &g (edge $x $y) $x))))
(= (phase-count-joins) (length (collapse (match &g (joined $a $b) $a))))
(= (phase-count-kb) (length (collapse (match &kb $x $x))))
(= (phase-largest $parts) (phase-max (collapse (let $p (superpose $parts) (length (phase-part-order $p)))) 0))
(= (phase-max $xs $m) (if (== $xs ()) $m (phase-max (cdr-atom $xs) (if (> (car-atom $xs) $m) (car-atom $xs) $m))))
(= (phase-loop-part) (once (match &g (phase-kinds-of $k) (let ($p loop) (superpose $k) $p))))
(= (phase-largest-bucket) (phase-max (collapse (match &ve (parent $i $j) (size-atom (scope-union (bucket-tables $i none))))) 0))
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
    sizes["parts"] = kinds.count(" tree)") + kinds.count(" loop)")
    sizes["loop_parts"] = kinds.count(" loop)")
    sizes["largest_part"] = _number(session, "(phase-largest (phase-parts))")
    if not answer:
        return "", phases, sizes
    reply = timed("answer", f"(match &g (phase-kinds-of $k) (phase-answers $k {queries}))")
    return reply, phases, sizes


def answer_detail(session) -> dict:
    """The steps of loop-answers for a round with one part that is not a tree, after ``run`` built the graph and found
    the parts, each timed: the relevant nodes, the check for a cycle, the evidence, the graph's links and degrees,
    the elimination order, the nodes' tables, the pass up, the pass down and the answers. Also the relevant nodes,
    the variables, and the largest bucket's number of variables, on which the passes' cost grows as two to it."""
    phases: dict = {}

    def timed(name: str, source: str) -> str:
        started = time.perf_counter()
        reply = session.call(source)
        phases[name] = round(time.perf_counter() - started, 4)
        return reply

    part = "(phase-loop-part)"
    timed("relevant", f"(let* (($p {part}) ($n (relevant-order $p (part-queries $p)))) (add-atom &g (phase-nodes $n)))")
    acyclic = timed("acyclic", "(match &g (phase-nodes $n) (acyclic? $n))")
    phases["relevant_nodes"] = _number(session, "(match &g (phase-nodes $n) (size-atom $n))")
    if "true" not in acyclic.lower():
        return phases
    timed("evidence", "(match &g (phase-nodes $n) (let* (($_ (remove-atom &g impossible)) ($_ (clear-space! &ve)) "
                      "($_ (mark-evidence! $n)) ($v (unobserved $n))) (add-atom &g (phase-vars $v))))")
    timed("links", "(match &g (phase-nodes $n) (match &g (phase-vars $v) (let $_ (link-families! $n) (set-degrees! $v))))")
    phases["variables"] = _number(session, "(match &g (phase-vars $v) (size-atom $v))")
    timed("order", "(match &g (phase-vars $v) (order! 0 (size-atom $v)))")
    timed("tables", "(match &g (phase-nodes $n) (node-tables! $n))")
    timed("up", "(match &g (phase-vars $v) (up! 0 (size-atom $v)))")
    phases["largest_bucket"] = _number(session, "(phase-largest-bucket)")
    timed("down", f"(match &g (phase-vars $v) (let* (($p {part}) ($_ (collapse (let $q (superpose (part-queries $p)) "
                  "(case (observed-value $q) ((none (want! (rank-of $q))) ($x done))))))) (down! (- (size-atom $v) 1))))")
    timed("answers", f"(let $p {part} (collapse (let $q (superpose (part-queries $p)) ($q (query-posterior $q)))))")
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
    idx = [int(x) for x in re.findall(r"\((\d+) \(", session.call("(phase-part-order (car-atom (phase-parts)))"))]
    return len(idx), inversions(idx)


def answer(session, queries: str) -> tuple[str, float]:
    started = time.perf_counter()
    reply = session.call(f"(match &g (phase-kinds-of $k) (phase-answers $k {queries}))")
    return reply, round(time.perf_counter() - started, 4)
