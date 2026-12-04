"""PLN learns, a world model answers: an outside reasoner for the probe families.

Patrick Hammer's PLN (trueagi-io/PLN lib_pln, as published) learns every rate the statements leave to learning, by its
own revision (../pln/pln_world.metta): each root's base rate, and both branches of each link stated with a weak prior,
one unit of evidence per labelled instance. The exact CTV library (../metta/ctv_exact.metta) answers each case from
those rates: the world model. Both run on CeTTa. Python only moves statements and replies between them.

The library is told every stated rule once. A root's rate and a learned link's rates change as PLN learns, so for each
asked case they are stated as ground rules of that case, with PLN's current strengths (``(STV s 1)``: the world model
reads the strength, the point PLN's evidence supports).
"""
from __future__ import annotations

import json
import random
import re
import sys
import time
from collections import Counter
from dataclasses import replace

from ctv_probes_backend import PAIR, CtvExactProbes
from probes.world import Observation, Variable
from session import WORKSPACE, CettaSession, exact_library, lib_pln

GLUE = str(WORKSPACE / "pln" / "pln_world")
TRUTH = re.compile(r"\(\((root|given|without) (\S+?)(?: (\S+?))?\) ([-+0-9.eE]+) ([-+0-9.eE]+)\)")


def _name(var) -> str:  # the statements' rule name for a variable
    return f"{var[0].lower()}-{var[1]}"


class PLNWorld(CtvExactProbes):
    name = "pln-learns-world-answers"

    def __init__(self):
        super().__init__()
        self.pln = CettaSession(lib_pln(), GLUE)

    def begin(self, world, rates, history) -> None:
        learned = getattr(world, "learned", frozenset())
        unknown = [v.var for v in world.variables if v.kind == "link" and v.var not in learned and (v.given is None or v.without is None)]
        if unknown:
            raise ValueError(f"the statements leave {len(unknown)} link rates unknown, and the world model needs every rate, e.g. {unknown[0]}")
        self.links = [v for v in world.variables if v.kind == "link" and v.given is None and v.without is None]
        self.roots = [v.var for v in world.variables if v.kind == "root"]
        self.root_set = set(self.roots)
        self.true, self.cases, self.truths = {}, {}, {}
        dropped = {_name(v.var) for v in self.links}
        self.base_rules = [rule for rule in self.statements.rules(world) if rule.split()[1] not in dropped]
        self._add("kb-rule", self.base_rules)
        for period, observation in history:
            self.resolve(period, observation)

    def _refresh(self) -> None:
        reply = self.pln.call("(pln-truths)")
        self.truths = {(kind, a, b): float(s) for kind, a, b, s, _c in TRUTH.findall(reply)}

    def _strength(self, kind, a, b="") -> float:
        return self.truths.get((kind, a, b), 0.5)

    def _rate(self, var) -> float:
        return self._strength("root", var[0], var[1])

    def beliefs(self, observation, keys, budget) -> dict:
        self._refresh()
        return self._answer(observation, keys, budget)

    def _answer(self, observation, keys, budget) -> dict:
        t = observation.period
        rules = []
        for v in self.links:
            (pa, sa), name = v.parents[0], _name(v.var)
            given, without = self._strength("given", name), self._strength("without", name)
            rules.append(f"(: learned-{name}-{t} (Implication ({pa} {sa} {t}) ({v.predicate} {v.subject} {t})) "
                         f"(CTV (STV {given!r} 1) (STV {without!r} 1)))")
        self._add("kb-rule", rules)
        return super().beliefs(observation, keys, budget)

    def resolve(self, period, observation) -> None:
        labels = period.labels()
        pairs = [f"((root {p} {s}) {int(labels[(p, s)])})" for p, s in self.roots if (p, s) in labels]
        for v in self.links:
            parent, child = v.parents[0], v.var
            if parent in labels and child in labels:
                branch = "given" if labels[parent] else "without"
                pairs.append(f"(({branch} {_name(child)}) {int(labels[child])})")
        for start in range(0, len(pairs), 300):
            self.pln.call(f"(pln-revise-all ({' '.join(pairs[start:start + 300])}))")
        self.session.call(f"(kb-resolve {period.name})")

    # PLN's revised truth values cannot be un-revised, so this reasoner offers no withdrawal.
    withdraw = property(lambda self: (_ for _ in ()).throw(AttributeError("withdraw")))

    def close(self) -> None:
        super().close()
        self.pln.process.kill()


class PLNWorldEM(PLNWorld):
    """PLN learns by expected counts (EM), the world model answers.

    Some variables are never labelled (a hidden class, a case's kind, which gene mediates). Counting cannot learn a
    rate that touches them. Each EM pass does two things:
    - E-step: the world model, at the current rates, answers each labelled case's posterior of every unlabelled
      variable a learned rate touches; for a learned link whose parent and child are both unlabelled, also the
      posterior that both hold, from a deterministic node (And parent child) stated for the case, which gives the
      child's posterior given each value of the parent. All cases are asked in one exact round.
    - M-step: PLN forgets its truths and revises every rate with that fractional evidence. A share of weight w enters
      as one revision with confidence w / (w + 1), the library's weight-to-confidence chart, so revision adds exactly
      the expected counts.

    One pass is one EM step, stated as world-model revision, and never lowers the likelihood. A case's E-step depends
    only on its labels, so cases with the same labels share one posterior and enter as one revision whose weight is
    their number: revision is additive, so this is the same step. Before the first round, passes repeat from a seeded
    random start (a symmetric start can be a fixed point EM cannot leave) until no strength moves more than
    ``tolerance``, at most ``max_passes``. Each labelled round moves the fixed point a little, so after it passes
    resume from where they stopped, at most ``resolve_passes``: incremental EM, which follows the fixed point as cases
    arrive. Near rates of 0 or 1, EM converges slowly, and a cap can stop it short of the tolerance.
    """

    name = "pln-em-learns-world-answers"

    def __init__(self, tolerance: float = 1e-4, max_passes: int = 200, resolve_passes: int = 20, seed: int = 0):
        super().__init__()
        self.tolerance, self.max_passes, self.seed = float(tolerance), int(max_passes), int(seed)
        self.resolve_passes = int(resolve_passes)
        self.passes: list[int] = []

    def begin(self, world, rates, history) -> None:
        super().begin(world, rates, [])
        self.patterns: Counter = Counter()
        for period, _ in history:
            self.patterns[frozenset(period.labels().items())] += 1
        self.parent = {v.var: v.parents[0] for v in self.links}
        self.model = set(self.roots) | set(self.parent) | set(self.parent.values())
        rng = random.Random(self.seed)
        self.truths = {("root", p, s): rng.uniform(0.3, 0.7) for p, s in self.roots}
        for v in self.links:
            self.truths[("given", _name(v.var), "")] = rng.uniform(0.3, 0.7)
            self.truths[("without", _name(v.var), "")] = rng.uniform(0.3, 0.7)
        self._converge(self.max_passes)

    def _refresh(self) -> None:
        pass  # the E-step reads the truths the last M-step read back; beliefs need no refresh

    def _case(self, labels: dict, tag: str):
        """One labelled case posed to the world model: its unlabelled variables to ask, the (parent, child) pairs
        whose joint it asks, and its statements: each root's and learned link's rule at the current strengths, a
        deterministic node (And parent child) for each pair, the Period fact and the labels as observations."""
        hidden = sorted(var for var in self.model if var not in labels)
        joints = sorted((parent, child) for child, parent in self.parent.items() if parent not in labels and child not in labels)
        rules = [f"(: root-{p.lower()}-{s}-{tag} (Implication (Period {tag}) ({p} {s} {tag})) (CTV (STV {self._rate((p, s))!r} 1) (STV 0 1)))"
                 for p, s in self.roots]
        for v in self.links:
            (pa, sa), name = v.parents[0], _name(v.var)
            rules.append(f"(: learned-{name}-{tag} (Implication ({pa} {sa} {tag}) ({v.predicate} {v.subject} {tag})) "
                         f"(CTV (STV {self._strength('given', name)!r} 1) (STV {self._strength('without', name)!r} 1)))")
        for parent, child in joints:
            rules.append(f"(: em-joint-{_name(parent)}-{_name(child)}-{tag} (Implication (And ({parent[0]} {parent[1]} {tag}) "
                         f"({child[0]} {child[1]} {tag})) (EMJoint {_name(parent)}-{_name(child)} {tag})) (CTV (STV 1 1) (STV 0 1)))")
        observation = Observation(tag, {(*var, tag): value for var, value in labels.items()})
        facts = [f"(: period-{tag} (Period {tag}) (STV 1 1))", *self.statements.observation_facts(observation)]
        return hidden, joints, rules, facts

    def _triples(self, labels: dict, weight: int, post: dict, joint: dict) -> list[str]:
        value = lambda var: float(labels[var]) if var in labels else post[var]  # noqa: E731
        conf = lambda w: w / (w + 1)  # noqa: E731
        triples = [f"((root {p} {s}) {value((p, s))!r} {conf(weight)!r})" for p, s in self.roots]
        for child, parent in self.parent.items():
            name = _name(child)
            if parent in labels:
                triples.append(f"(({'given' if labels[parent] else 'without'} {name}) {value(child)!r} {conf(weight)!r})")
                continue
            on = post[parent]
            for branch, share in (("given", on), ("without", 1 - on)):
                if weight * share <= 1e-12:
                    continue
                if child in labels:
                    v = float(labels[child])
                else:  # P(child | parent) from the joint; P(child | not parent) from the child's marginal minus it
                    j = joint[parent, child]
                    v = j / on if branch == "given" else (post[child] - j) / (1 - on)
                    v = min(1.0, max(0.0, v))
                triples.append(f"(({branch} {name}) {v!r} {conf(weight * share)!r})")
        return triples

    def _restart(self) -> None:
        self.session.process.kill()
        self.session = CettaSession(*exact_library())
        self._add("kb-rule", self.base_rules)

    def _pass(self, k: int) -> float:
        """One EM step; returns the largest change of any strength. Every label pattern is a case of its own, all
        asked in one exact round: the cases share no variable, so each is its own part of the world model's graph."""
        self._restart()
        cases, rules, facts, queries = [], [], [], []
        for n, (pattern, weight) in enumerate(sorted(self.patterns.items(), key=lambda kv: sorted(map(str, kv[0])))):
            labels, tag = dict(pattern), f"em{k}c{n}"
            hidden, joints, case_rules, case_facts = self._case(labels, tag)
            cases.append((labels, weight, tag, hidden, joints))
            if hidden:
                rules += case_rules
                facts += case_facts
                queries += [f"({var[0]} {var[1]} {tag})" for var in hidden]
                queries += [f"(EMJoint {_name(parent)}-{_name(child)} {tag})" for parent, child in joints]
        answers = {}
        if queries:
            self._add("kb-rule", rules)
            self._add("kb-observe", facts)
            reply = self.session.call(f"(ctv-round ({' '.join(queries)}))")
            answers = {m.group(1): float(m.group(2)) for m in PAIR.finditer(reply)}
        triples = []
        for labels, weight, tag, hidden, joints in cases:
            post = {var: answers.get(f"({var[0]} {var[1]} {tag})", 0.5) for var in hidden}
            joint = {(parent, child): answers.get(f"(EMJoint {_name(parent)}-{_name(child)} {tag})", 0.5) for parent, child in joints}
            triples += self._triples(labels, weight, post, joint)
        self.pln.call("(pln-reset)")
        for start in range(0, len(triples), 300):
            self.pln.call(f"(pln-revise-all-weighted ({' '.join(triples[start:start + 300])}))")
        old = dict(self.truths)
        reply = self.pln.call("(pln-truths)")
        self.truths = {(kind, a, b): float(s) for kind, a, b, s, _c in TRUTH.findall(reply)}
        return max((abs(self.truths.get(key, 0.5) - old.get(key, 0.5)) for key in set(old) | set(self.truths)), default=0.0)

    def _converge(self, cap: int) -> None:
        started, done = time.perf_counter(), cap
        for k in range(cap):
            if self._pass(len(self.passes) * self.max_passes + k) < self.tolerance:
                done = k + 1
                break
        self._restart()  # the answering session holds only the stated rules
        self.passes.append(done)
        print(json.dumps({"em_passes": done, "patterns": len(self.patterns), "seconds": round(time.perf_counter() - started, 2)}),
              file=sys.stderr, flush=True)

    def resolve(self, period, observation) -> None:
        self.patterns[frozenset(period.labels().items())] += 1
        self.session.call(f"(kb-resolve {period.name})")
        self._converge(self.resolve_passes)


class PLNWorldEMClasses(PLNWorldEM):
    """EM that posits hidden classes where the statements state no rule but name layers (a lower layer, such as
    indicators, and a higher, such as targets): one hidden binary class per variable of the higher layer, parent of
    it and of the lower variables the labelled cases associate with it. A lower variable joins the class whose
    members it is most correlated with (phi coefficient over the labelled cases; three passes of reassignment, each
    against the members of the previous one). EM then learns every rate of that latent class model: each class's
    base rate and each member's two branches. The structure is this contestant's hypothesis, read from the labelled
    cases, not from names."""

    name = "pln-em-classes-world-answers"

    def begin(self, world, rates, history) -> None:
        layers = dict(getattr(world, "layers", ()))
        if layers and not self.statements.rules(world):
            world = self._posit_classes(world, layers, [period.labels() for period, _ in history])
        super().begin(world, rates, history)

    @staticmethod
    def _phi(cases, a, b) -> float:
        n = {(x, y): 0 for x in (False, True) for y in (False, True)}
        for labels in cases:
            if a in labels and b in labels:
                n[labels[a], labels[b]] += 1
        a1, a0 = n[True, True] + n[True, False], n[False, True] + n[False, False]
        b1, b0 = n[True, True] + n[False, True], n[True, False] + n[False, False]
        denominator = (a1 * a0 * b1 * b0) ** 0.5
        return (n[True, True] * n[False, False] - n[True, False] * n[False, True]) / denominator if denominator else 0.0

    def _posit_classes(self, world, layers, cases):
        lower = [v.var for v in world.variables if v.kind == "root" and layers.get(v.predicate) == 0]
        upper = [v.var for v in world.variables if v.kind == "root" and layers.get(v.predicate, -1) > 0]
        phi = {(a, b): abs(self._phi(cases, a, b)) for a in lower for b in [*lower, *upper] if a != b}
        members = {t: [x for x in lower if max(upper, key=lambda u: (phi[x, u], u)) == t] for t in upper}
        for _ in range(3):
            def score(x, t):
                others = [m for m in members[t] if m != x]
                return sum(phi[x, m] for m in others) / len(others) + phi[x, t] if others else phi[x, t]
            members = {t: [x for x in lower if max(upper, key=lambda u: (score(x, u), u)) == t] for t in upper}
        self.classes = members
        variables = [v for v in world.variables if v.var not in set(lower) | set(upper)]
        learned = set()
        for k, target in enumerate(upper, start=1):
            hidden = ("Hidden", f"h{k}")
            variables.append(Variable(*hidden, "root", given=None))
            for var in [*members[target], target]:
                variables.append(Variable(var[0], var[1], "link", (hidden,), given=None, without=None))
                learned.add(var)
        print(json.dumps({"classes": {f"{t[0]} {t[1]}": [f"{m[0]} {m[1]}" for m in ms] for t, ms in members.items()}}),
              file=sys.stderr, flush=True)
        return replace(world, variables=tuple(variables), learned=frozenset(learned))
