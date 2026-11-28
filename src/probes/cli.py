"""Run a probe family with one reasoner, or qualify a family against its controls.

    python -m probes.cli run --family explaining-away --backend oracle --size s --seed 7
    python -m probes.cli run --family explaining-away --backend pettachainer --pettachainer-path BUILD --steps-per-query 4
    python -m probes.cli qualify --family explaining-away --sizes s,m,l --seeds 1,2
    python -m probes.cli run --family unknown-dependence --backend independent --size m
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from supplynet import outside

from . import credal, invariance, probing, statements
from .backends import Floor, Independent, LearnedOracle, Oracle
from .game import FAMILIES, GameConfig, run_game

CONTROLS = {"oracle": Oracle, "learned-oracle": LearnedOracle, "floor": Floor, "independent": Independent}
SEPARATION = 0.02  # how far a control must fall short of the oracle to count
FAMILY_CONTROLS = {name for family in FAMILIES.values() for name in getattr(family, "CONTROLS", {})}


def _statements(args):
    """The statements a reasoner reads: compounds flat, or nested binary (--compounds nested)."""
    return statements.nested if getattr(args, "compounds", "flat") == "nested" else statements


def _reasoner(args, shuffle_seed):
    """A fresh reasoner; with ``shuffle_seed``, one told its statements in a shuffled order."""
    backend = _backend(args)
    if shuffle_seed is not None:
        target = getattr(backend, "inner", backend)
        target.statements = invariance.Shuffled(target.statements, shuffle_seed)
    return backend


def _backend(args):
    if args.backend_class:
        backend = outside.load(args.backend_class, args.backend_path, args.backend_arg)
        if args.family != credal.NAME:
            setattr(getattr(backend, "inner", backend), "statements", _statements(args))
        return backend
    controls = credal.CONTROLS if args.family == credal.NAME else {**CONTROLS, **getattr(FAMILIES.get(args.family), "CONTROLS", {})}
    if args.backend in controls:
        return controls[args.backend]()
    if args.backend in CONTROLS or args.backend in credal.CONTROLS or args.backend in FAMILY_CONTROLS:
        raise SystemExit(f"--backend {args.backend} is not a control of {args.family}")
    if args.backend == "pettachainer":
        from supplynet.backends import PeTTaChainerBackend

        family = FAMILIES.get(args.family)
        return PeTTaChainerBackend(args.pettachainer_path, args.evidence_k, _statements(args),
                                   learned=bool(getattr(family, "LEARNED", False)), mined=getattr(family, "MINED", None),
                                   rule_change_hazard=args.rule_change_hazard)
    if args.backend == "problog":
        ProbesProblog = _problog_class()
        return ProbesProblog(_statements(args), args.problog_engine, args.problog_timeout, priors=root_priors, count=True)
    if args.backend == "core":
        from supplynet.core_backend import CoreBackend

        return CoreBackend(_statements(args))
    raise ValueError(f"unknown backend {args.backend!r}")


def unknown_branches(world) -> list:
    """The (link, branch) pairs the statements leave unknown: a link's rate masked in the public view while the
    link is not one whose rates are learned."""
    learned = getattr(world, "learned", frozenset())
    return [(v.var, branch) for v in getattr(world, "variables", ()) if v.kind == "link" and v.var not in learned
            for branch in ("given", "without") if getattr(v, branch) is None]


def _problog_class():
    from supplynet.problog_backend import ProblogBackend

    class ProbesProblog(ProblogBackend):
        """ProbLog on a probe world. It needs a rate for every branch, so it declines a world whose statements leave
        one unknown."""

        def begin(self, network, rates, history):
            unknown = unknown_branches(network)
            if unknown:
                raise ValueError(f"the statements leave {len(unknown)} rates unknown, and ProbLog needs every rate, "
                                 f"e.g. {unknown[0]}")
            super().begin(network, rates, history)

        def withdraw(self, names):
            """Forget the labelled cases named: their facts go, and every rate is counted again without them."""
            names = set(names)
            for name in names:
                self.facts.pop(name, None)
            self.resolved = [name for name in self.resolved if name not in names]
            self.last = self.resolved[-1] if self.resolved else None

    return ProbesProblog


def root_priors(world, rates) -> dict:
    """ProbLog's priors in a probe world: every root, since roots have no rule.
    Their rates, like those of links stated with a weak prior, are counted
    from the labelled cases (``count``), as every reasoner here learns them;
    the 0.5 here is never read."""
    return {(v.predicate, (v.subject,)): 0.5 for v in getattr(world, "variables", ()) if v.kind == "root"}


def qualify(family: str, sizes: list[str], seeds: list[int], history: int, rounds: int) -> tuple[bool, list[str]]:
    """Whether the oracle is exact and the floor and the family's broken control
    (the independent one unless the family names another) fall short of it, the
    latter on the family's target kinds, per size and seed."""
    target = FAMILIES[family].TARGET_KINDS
    Broken = getattr(FAMILIES[family], "BROKEN_CONTROL", Independent)
    lines = [f"Qualification of {family}: error to the exact posterior (target kinds: {', '.join(target)}).", "",
             f"| size | seed | oracle | floor | {Broken.name} | {Broken.name} on target kinds | separates |", "|---" * 7 + "|"]
    ok = True
    for size in sizes:
        for seed in seeds:
            config = GameConfig(family=family, size=size, seed=seed, history=history, rounds=rounds)
            oracle, floor, independent = (run_game(config, control()) for control in (Oracle, Floor, Broken))
            on_target = [independent["kinds"][kind] for kind in target if kind in independent["kinds"]]
            target_error = sum(k["posterior_error"] * k["keys"] for k in on_target) / max(1, sum(k["keys"] for k in on_target))
            separates = (
                oracle["posterior_error"] < 1e-12
                and floor["posterior_error"] > SEPARATION
                and bool(on_target) and target_error > SEPARATION
            )
            ok &= separates
            lines.append(
                f"| {size} | {seed} | {oracle['posterior_error']:.3f} | {floor['posterior_error']:.3f} | "
                f"{independent['posterior_error']:.3f} | {target_error:.3f} | {'yes' if separates else 'NO'} |"
            )
    return ok, lines


def add_reasoner_options(run, families) -> None:
    """The options that choose a family's game and the reasoner that plays it."""
    run.add_argument("--family", choices=sorted(families), required=True)
    run.add_argument("--backend", choices=sorted({*CONTROLS, *credal.CONTROLS, *FAMILY_CONTROLS, "pettachainer", "problog", "core"}), default="oracle")
    run.add_argument("--backend-class", metavar="MODULE:CLASS", help="a reasoner from outside the harness; it replaces --backend")
    run.add_argument("--backend-path", action="append", default=[], metavar="DIR")
    run.add_argument("--backend-arg", action="append", default=[], metavar="KEY=VALUE")
    run.add_argument("--size", default="s")
    run.add_argument("--seed", type=int, default=7)
    run.add_argument("--history", type=int, default=200)
    run.add_argument("--rounds", type=int, default=20)
    run.add_argument("--budget", type=int, help="one expansion budget per round (default: --steps-per-query)")
    run.add_argument("--steps-per-query", type=float, default=4.0)
    run.add_argument("--evidence-k", type=float, default=5)
    run.add_argument("--rule-change-hazard", type=float, help="PeTTaChainer's prior that a learned rule's sample starts a new regime of its rate")
    run.add_argument("--pettachainer-path", default=os.environ.get("PETTACHAINER_PYTHONPATH"))
    run.add_argument("--compounds", choices=("flat", "nested"), default="flat",
                     help="state And/Or rules over all parts at once, or as nested binary compounds (a reasoner should answer alike)")
    run.add_argument("--problog-engine", default="ddnnf")
    run.add_argument("--problog-timeout", type=float, default=60)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="probes")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="play rounds of a probe family with one reasoner")
    add_reasoner_options(run, [*FAMILIES, credal.NAME, probing.NAME])
    run.add_argument("--planner", choices=("expectimax", "myopic"), default="expectimax",
                     help="the planner that acts on the reasoner's beliefs (family probing)")
    run.add_argument("--stream", action="store_true", help="print each round as it completes")
    keeps = sub.add_parser("invariance", help="check that a reasoner's answers keep what must not change them")
    add_reasoner_options(keeps, FAMILIES)
    keeps.add_argument("--checks", default=",".join(invariance.CHECKS), help=f"some of {', '.join(invariance.CHECKS)}")
    check = sub.add_parser("qualify", help="check that the controls separate on a family")
    check.add_argument("--family", choices=sorted([*FAMILIES, credal.NAME, probing.NAME]), required=True)
    check.add_argument("--sizes", default="s,m")
    check.add_argument("--seeds", default="1,2")
    check.add_argument("--history", type=int, default=200)
    check.add_argument("--rounds", type=int, default=40)
    args = parser.parse_args(argv)

    seeds = [int(seed) for seed in args.seeds.split(",")] if args.command == "qualify" else None
    if args.command == "qualify":
        if args.family == credal.NAME:
            ok, lines = credal.qualify(args.sizes.split(","), seeds, args.rounds)
        elif args.family == probing.NAME:
            ok, lines = probing.qualify(args.sizes.split(","), seeds, args.history, args.rounds)
        else:
            ok, lines = qualify(args.family, args.sizes.split(","), seeds, args.history, args.rounds)
        print("\n".join(lines))
        raise SystemExit(0 if ok else 1)
    sizes = {credal.NAME: credal.SIZES, probing.NAME: probing.SIZES}.get(args.family) or FAMILIES[args.family].SIZES
    if args.size not in sizes:
        parser.error(f"--size is one of {', '.join(sizes)} for {args.family}")
    if args.command == "invariance":
        config = GameConfig(args.family, args.size, args.seed, args.history, args.rounds, args.budget, args.steps_per_query)
        checks = [check for check in args.checks.split(",") if check]
        probe = _backend(args)
        if "shuffled" in checks and not hasattr(getattr(probe, "inner", probe), "statements"):
            checks.remove("shuffled")
            print(f"{getattr(probe, 'name', 'this reasoner')} reads no statements: the shuffled check does not apply", file=sys.stderr)
        if hasattr(probe, "close"):
            probe.close()
        for record in invariance.run_checks(lambda seed: _reasoner(args, seed), config, checks):
            print(json.dumps(record), flush=True)
        return
    backend = _backend(args)
    on_round = (lambda record: print(json.dumps(record), flush=True)) if args.stream else None
    if args.family == credal.NAME:
        config = credal.GameConfig(args.size, args.seed, args.rounds, args.budget, args.steps_per_query, args.compounds == "nested")
        play = lambda: credal.run_game(config, backend, on_round=on_round)  # noqa: E731
    elif args.family == probing.NAME:
        config = probing.GameConfig(args.size, args.seed, args.history, args.rounds, args.steps_per_query, args.planner)
        play = lambda: probing.run_game(config, backend, on_round=on_round)  # noqa: E731
    else:
        config = GameConfig(args.family, args.size, args.seed, args.history, args.rounds, args.budget, args.steps_per_query)
        play = lambda: run_game(config, backend, on_round=on_round)  # noqa: E731
    try:
        print(json.dumps(play()), flush=True)
    finally:
        if hasattr(backend, "close"):
            backend.close()


if __name__ == "__main__":
    main()
