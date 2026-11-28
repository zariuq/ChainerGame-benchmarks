"""Invariances a reasoner's answers must keep, needing no reference answer.

Each check plays a family's game twice, once as it is and once changed in a
way that must not change any answer, and compares the answers key by key:

- ``rerun``: the same game again with a fresh reasoner (answers are a function
  of what the reasoner was told);
- ``shuffled``: every batch of statements (the rules, each case's observed
  facts and each case's labels) in another order. The order of the cases
  themselves is kept, since it is the order of time;
- ``asked-twice``: every round's queries asked twice. Asking must not change
  what the reasoner knows, so the first answers must equal the plain game's.
  The second answers are reported apart (``first_vs_second``): a reasoner that
  continues its search answers the second time as with a larger budget.
- ``told-back``: between the two asks, the reasoner is told its own first
  answers as facts (``tell_back``, with each answer's strength and
  confidence). A conclusion told back is no new evidence, so the second
  answers must equal those of the game asked twice without telling. It
  applies to a reasoner that can be told its answers back.
- ``withdrawn``: the reasoner is also told ``EXTRA`` corrupted labelled cases
  (copies of labelled cases with every root labelled true), which are then
  withdrawn (``withdraw``) before the first round. Withdrawing what was told
  must leave every answer as if it had never been told. It applies to a
  reasoner that can withdraw cases. For every reasoner the record also gives
  how far the corrupted cases move the answers when they stay
  (``told_effect``), which shows whether the check has teeth.

    python -m probes.cli invariance --family explaining-away --backend pettachainer --pettachainer-path BUILD

Answers are compared by their points and, for an interval, its endpoints.
Prints one JSON record per check: the keys compared, the largest and the mean
absolute difference, and how many keys differ by more than ``TOLERANCE``.
"""

from __future__ import annotations

import random

from .game import GameConfig, run_game

TOLERANCE = 1e-9
CHECKS = ("rerun", "shuffled", "asked-twice", "told-back", "withdrawn")
EXTRA = 50  # corrupted labelled cases told, then withdrawn


class Shuffled:
    """A statements interface whose batches come in a seeded random order."""

    def __init__(self, inner, seed: int):
        self.inner, self.rng = inner, random.Random(f"invariance-shuffled-{seed}")

    def _shuffled(self, items):
        items = list(items)
        self.rng.shuffle(items)
        return items

    def rules(self, world, rates=None, *args, **kwargs):
        return self._shuffled(self.inner.rules(world, rates, *args, **kwargs))

    def observation_facts(self, observation):
        return self._shuffled(self.inner.observation_facts(observation))

    def resolution_facts(self, period, observation):
        return self._shuffled(self.inner.resolution_facts(period, observation))

    def __getattr__(self, name):  # complete_predicates, query, review, ...
        return getattr(self.inner, name)


class Recorder:
    """A reasoner whose answers are kept, key by key; with ``twice`` every
    round's queries are asked twice, the first answers kept apart and the
    second ones kept and scored."""

    def __init__(self, inner, twice: bool = False, tell: bool = False, extra: bool = False, withdraw: bool = False):
        self.inner, self.twice, self.tell = inner, twice or tell, tell
        self.extra, self.withdraw = extra or withdraw, withdraw
        self.name = getattr(inner, "name", "reasoner")
        self.answers: dict = {}
        self.first: dict = {}

    def begin(self, world, rates, history):
        if not self.extra:
            self.inner.begin(world, rates, history)
            return
        extras = corrupted(world, history)
        self.inner.begin(world, rates, [*history, *extras])
        if self.withdraw:
            self.inner.withdraw([period.name for period, _ in extras])

    def beliefs(self, observation, keys, budget):
        answers = self.inner.beliefs(observation, keys, budget)
        if self.twice:
            self.first.update(answers)
            if self.tell:
                self.inner.tell_back(keys)
            answers = self.inner.beliefs(observation, keys, budget)
        self.answers.update(answers)
        return answers

    def resolve(self, period, observation):
        self.inner.resolve(period, observation)

    def __getattr__(self, name):  # decisions, summary, ...
        return getattr(self.inner, name)


def corrupted(world, history) -> list:
    """``EXTRA`` copies of the first labelled cases with every root labelled
    true, as a faulty labeller would record them, named ``w1``, ``w2``, ..."""
    from .world import Observation, Period

    roots = [v.var for v in world.variables if v.kind == "root"]
    out = []
    for index, (period, observation) in enumerate(history[:EXTRA], start=1):
        name = f"w{index}"
        values = {**period.values, **{var: True for var in roots if var in period.values}}
        shown = {(*key[:2], name): values[key[:2]] for key in observation.seen}
        out.append((Period(name, values, period.unlabelled), Observation(name, shown)))
    return out


def _offers(reasoner, name: str) -> bool:
    return hasattr(getattr(reasoner, "inner", reasoner), name)


def _gap(a, b) -> float:
    """How far two answers differ: their points, and their interval endpoints when either has one."""
    if (a is None) != (b is None):
        return 1.0
    ends = lambda x: (getattr(x, "lower", x), getattr(x, "upper", x))  # noqa: E731  (a point is its own interval)
    return max(abs(a - b), *(abs(p - q) for p, q in zip(ends(a), ends(b))))


def compare(base: dict, other: dict) -> dict:
    keys = sorted(set(base) | set(other))
    gaps = []
    for key in keys:
        a, b = base.get(key), other.get(key)
        if a is None and b is None:
            continue
        gaps.append(_gap(a, b))
    return {
        "keys": len(gaps),
        "max_difference": round(max(gaps), 6) if gaps else 0.0,
        "mean_difference": round(sum(gaps) / len(gaps), 6) if gaps else 0.0,
        "keys_differing": sum(1 for gap in gaps if gap > TOLERANCE),
    }


def run_checks(make, config: GameConfig, checks=CHECKS) -> list[dict]:
    """``make(shuffle_seed)`` builds a fresh reasoner (``None``: plain statements)."""
    base = Recorder(make(None))
    run_game(config, base)
    records = []
    for check in checks:
        if check == "withdrawn":
            told = Recorder(make(None), extra=True)
            run_game(config, told)
            record = {"type": "invariance", "check": check, "family": config.family, "size": config.size, "seed": config.seed,
                      "backend": base.name, "told_effect": compare(base.answers, told.answers)}
            if _offers(base.inner, "withdraw"):
                withdrawn = Recorder(make(None), withdraw=True)
                run_game(config, withdrawn)
                record.update(compare(base.answers, withdrawn.answers))
            else:
                record["withdraw"] = "not offered"
            records.append(record)
            continue
        if check == "told-back":
            if not hasattr(getattr(base.inner, "inner", base.inner), "tell_back"):
                continue
            asked, told = Recorder(make(None), twice=True), Recorder(make(None), tell=True)
            run_game(config, asked)
            run_game(config, told)
            records.append({"type": "invariance", "check": check, "family": config.family, "size": config.size, "seed": config.seed,
                            "backend": base.name, **compare(asked.answers, told.answers)})
            continue
        if check == "rerun":
            other = Recorder(make(None))
        elif check == "shuffled":
            other = Recorder(make(config.seed))
        else:
            other = Recorder(make(None), twice=True)
        run_game(config, other)
        compared = other.first if check == "asked-twice" else other.answers
        record = {"type": "invariance", "check": check, "family": config.family, "size": config.size, "seed": config.seed,
                  "backend": base.name, **compare(base.answers, compared)}
        if check == "asked-twice":
            record["first_vs_second"] = compare(other.first, other.answers)
        records.append(record)
    return records
