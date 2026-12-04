"""Interval answers from an exact engine, by evaluating it at the corners of the unknown rates.

An outside reasoner for the probe families. Where the statements leave some link branches unknown
(stated with confidence 0), each query's posterior is a ratio of two functions that are each linear in any one rate.
So it is monotone in each unknown rate while the others are fixed, and its extremes over the box of unknown rates lie
at the box's corners. This reasoner runs one copy of an exact engine per corner (every unknown rate at 0 or 1), and
answers each query with the interval between the smallest and the largest corner answer, its midpoint as the point.
That interval is the sharp one when the inner engine is exact. With no unknown rate it is the inner engine itself.
"""
from __future__ import annotations

import itertools
from dataclasses import replace

from supplynet.game import Bounded


def unknown_branches(world) -> list:
    learned = getattr(world, 'learned', frozenset())
    return [(v.var, branch) for v in world.variables if v.kind == 'link' and v.var not in learned
            for branch in ('given', 'without') if getattr(v, branch) is None]


def at_corner(world, branches, corner):
    values = dict(zip(branches, corner))
    variables = tuple(replace(v, **{branch: value for (var, branch), value in values.items() if var == v.var})
                      for v in world.variables)
    return replace(world, variables=variables, **({'unknown': frozenset()} if hasattr(world, 'unknown') else {}))


class Corners:
    """``inner`` builds one exact engine; this runs one per corner of the unknown rates."""

    def __init__(self, inner, name: str):
        self.inner, self.name = inner, name
        self.corner_count = 0

    def begin(self, world, rates, history) -> None:
        branches = unknown_branches(world)
        self.engines = []
        for corner in itertools.product((0.0, 1.0), repeat=len(branches)):
            engine = self.inner()
            engine.begin(at_corner(world, branches, corner), rates, history)
            self.engines.append(engine)
        self.corner_count = len(self.engines)

    def beliefs(self, observation, keys, budget) -> dict:
        answers = [engine.beliefs(observation, keys, budget) for engine in self.engines]
        out = {}
        for key in keys:
            values = [float(answer[key]) for answer in answers if key in answer]
            if len(values) == len(answers):
                lower, upper = min(values), max(values)
                out[key] = values[0] if upper - lower < 1e-12 else Bounded((lower + upper) / 2, lower, upper)
        return out

    def resolve(self, period, observation) -> None:
        for engine in self.engines:
            engine.resolve(period, observation)

    def summary(self) -> dict:
        return {'corners': self.corner_count}

    def close(self) -> None:
        for engine in self.engines:
            if hasattr(engine, 'close'):
                engine.close()


class ProblogCorners(Corners):
    def __init__(self):
        from probes import statements
        from probes.cli import root_priors
        from supplynet.problog_backend import ProblogBackend

        super().__init__(lambda: ProblogBackend(statements, 'ddnnf', 60, priors=root_priors, count=True), 'problog-corners')


class CtvCorners(Corners):
    def __init__(self):
        from ctv_probes_backend import CtvExactProbes

        super().__init__(CtvExactProbes, 'ctv-exact-corners')
