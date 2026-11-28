"""Active probing: choosing what to look at before acting.

A fault sits at one of four locations, coded by two hidden bits: its side and
its level. Each case asks what to do:

- replace a location, worth ``REWARD`` if the fault is there and a loss of
  ``WRONG`` if it is not;
- or escalate, a sure fix at a cost of ``ESCALATE``.

Before acting, a policy may run up to two probes, each at a cost of ``PROBE``.
A probe reads one bit: the two sharp ones are almost always right, and at
sizes m and l there are weak ones besides. One probe leaves two candidate
locations, where escalating is still best, so no single probe is worth its
cost. Two sharp probes locate the fault. A myopic policy runs a probe only when
that probe alone pays, so it never probes; the best policy probes twice.

The reasoners here answer beliefs; a fixed planner acts on them. For each case
the planner asks the reasoner about the case, and about every outcome of the
probes it may run, each as a case of its own with those outcomes shown. It
then chooses by expectimax over the reasoner's beliefs. Regret is the expected
utility of the best policy minus that of the policy the reasoner's beliefs
choose, both under the exact probabilities: what the beliefs' errors cost where
the choice of what to look at depends on them. A missing belief is read as
uniform: 1/4 for a location, 1/2 for a reading.
"""

from __future__ import annotations

import itertools
import random
import resource
import time
from dataclasses import dataclass

from .world import Key, Observation, Period, Var, Variable, World, public_view

NAME = "probing"
SIZES = {"s": {"weak": 0}, "m": {"weak": 2}, "l": {"weak": 4}}
REWARD, WRONG, ESCALATE, PROBE = 10.0, 40.0, 6.0, 1.5  # replacing pays only above p = 0.68: never after one probe
SHARP, WEAK = (0.95, 0.05), (0.65, 0.35)
DEPTH = 2  # at most this many probes before acting
LOCATIONS = {"a": (True, True), "b": (True, False), "c": (False, True), "d": (False, False)}  # (side, level)


def build(rng: random.Random, size: dict) -> World:
    variables = [
        Variable("Side", "s", "root", given=round(rng.uniform(0.35, 0.65), 2)),
        Variable("Level", "s", "root", given=round(rng.uniform(0.35, 0.65), 2)),
        Variable("Other", "side", "link", (("Side", "s"),), 0.0, 1.0),  # certain: not this side
        Variable("Other", "level", "link", (("Level", "s"),), 0.0, 1.0),
    ]
    literal = {(True, "side"): ("Side", "s"), (False, "side"): ("Other", "side"),
               (True, "level"): ("Level", "s"), (False, "level"): ("Other", "level")}
    for location, (side, level) in LOCATIONS.items():
        variables.append(Variable("Fault", location, "and", (literal[(side, "side")], literal[(level, "level")])))
    readings = [("side1", "Side", SHARP), ("level1", "Level", SHARP)]
    for index in range(size["weak"]):
        readings.append((f"{('side', 'level')[index % 2]}{2 + index // 2}", ("Side", "Level")[index % 2], WEAK))
    for name, bit, (given, without) in readings:
        variables.append(Variable("Reading", name, "link", ((bit, "s"),), given, without))
    return World(tuple(variables), frozenset(v.var for v in variables if v.predicate == "Reading"))


def probes(world: World) -> list[Var]:
    return [v.var for v in world.variables if v.predicate == "Reading"]


def locations(world: World) -> list[Var]:
    return [v.var for v in world.variables if v.predicate == "Fault"]


def act_value(beliefs: dict[Var, float], world: World) -> tuple[float, str]:
    """The best final action's expected utility under ``beliefs`` of the locations."""
    best = (-ESCALATE, "escalate")
    for location in locations(world):
        p = beliefs.get(location, 0.25)
        best = max(best, (REWARD * p - WRONG * (1 - p), location[1]))
    return best


@dataclass
class Node:
    """A policy: run ``probe`` and continue in ``then`` by its outcome, or take ``action``."""

    probe: Var | None = None
    then: dict | None = None
    action: str | None = None


def plan(world: World, belief, myopic: bool = False) -> Node:
    """Expectimax over probe sequences of at most ``DEPTH`` probes, with
    ``belief(shown)`` giving the beliefs of the locations and the unrun
    readings given the shown readings. ``myopic`` runs a probe only when it
    pays with the final action right after it."""

    def best(shown: dict, depth: int) -> tuple[float, Node]:
        beliefs = belief(shown)
        stop_value, action = act_value(beliefs, world)
        choice = (stop_value, Node(action=action))
        if depth >= DEPTH:
            return choice
        for probe in probes(world):
            if probe in shown:
                continue
            p = min(1.0, max(0.0, beliefs.get(probe, 0.5)))
            outcomes, value = {}, -PROBE
            for outcome, weight in ((True, p), (False, 1 - p)):
                after = {**shown, probe: outcome}
                if myopic:
                    sub_value, sub = act_value(belief(after), world)
                    node = Node(action=sub)
                else:
                    sub_value, node = best(after, depth + 1)
                outcomes[outcome] = node
                value += weight * sub_value
            if value > choice[0] + 1e-12:
                choice = (value, Node(probe=probe, then=outcomes))
        if myopic and choice[1].probe is not None:
            # a myopic policy takes the probe that pays alone, then decides again from there
            probe = choice[1].probe
            choice[1].then = {outcome: best({**shown, probe: outcome}, depth + 1)[1] for outcome in (True, False)}
        return choice

    return best({}, 0)[1]


def expected_utility(world: World, node: Node, shown: dict | None = None) -> float:
    """The exact expected utility of a policy."""
    shown = shown or {}
    if node.probe is None:
        exact = world.posterior(shown, targets=locations(world))
        return REWARD * exact[("Fault", node.action)] - WRONG * (1 - exact[("Fault", node.action)]) if node.action != "escalate" else -ESCALATE
    p = world.posterior(shown, targets=[node.probe])[node.probe]
    return -PROBE + sum(weight * expected_utility(world, node.then[outcome], {**shown, node.probe: outcome})
                        for outcome, weight in ((True, p), (False, 1 - p)))


def size_of(node: Node) -> int:
    return 0 if node.probe is None else 1 + max(size_of(child) for child in node.then.values())


@dataclass(frozen=True)
class GameConfig:
    size: str = "s"
    seed: int = 7
    history: int = 200
    rounds: int = 20
    steps_per_query: float = 4.0
    planner: str = "expectimax"  # or "myopic"


def qualify(sizes: list[str], seeds: list[int], history: int, rounds: int) -> tuple[bool, list[str]]:
    """Whether the exact beliefs' policy has no regret while the myopic
    planner on the same beliefs, and the expectimax planner on the floor's
    base rates, fall well short (mean regret above 0.5), per size and seed."""
    from .backends import Floor, Oracle

    lines = ["Qualification of probing: mean regret of the policy chosen.", "",
             "| size | seed | best value | oracle | myopic | floor | separates |", "|---" * 7 + "|"]
    ok = True
    for size in sizes:
        for seed in seeds:
            config = GameConfig(size=size, seed=seed, history=history, rounds=rounds)
            oracle = run_game(config, Oracle())
            myopic = run_game(GameConfig(size=size, seed=seed, history=history, rounds=rounds, planner="myopic"), Oracle())
            floor = run_game(config, Floor())
            separates = oracle["regret"] < 1e-9 and myopic["regret"] > 0.5 and floor["regret"] > 0.5
            ok &= separates
            lines.append(f"| {size} | {seed} | {oracle['best_value']:.3f} | {oracle['regret']:.3f} | {myopic['regret']:.3f} | "
                         f"{floor['regret']:.3f} | {'yes' if separates else 'NO'} |")
    return ok, lines


def run_game(config: GameConfig, backend, on_round=None) -> dict:
    rng = random.Random(config.seed)
    world = build(rng, SIZES[config.size])
    history = []
    for index in range(config.history):
        name = f"h{index + 1}"
        values = world.sample(rng)
        history.append((Period(name, values), Observation(name, {(*var, name): values[var] for var in world.vars if var in world.observable})))
    started = time.perf_counter()
    backend.begin(world if getattr(backend, "privileged", False) else public_view(world), None, history)
    setup_seconds = time.perf_counter() - started
    best_policy = plan(world, lambda shown: world.posterior(shown, targets=[*locations(world), *probes(world)]))
    best_value = expected_utility(world, best_policy)
    rounds, asked, seconds = [], 0, 0.0
    for index in range(config.rounds):
        name = f"t{index + 1}"
        values = world.sample(rng)
        cache: dict = {}

        def belief(shown, name=name, cache=cache):
            nonlocal asked, seconds
            label = frozenset(shown.items())
            if label not in cache:
                case = f"{name}-{len(cache) + 1}"  # each hypothetical a case of its own
                keys = [(*var, case) for var in [*locations(world), *probes(world)] if var not in shown]
                budget = max(1, round(config.steps_per_query * len(keys)))
                started = time.perf_counter()
                answers = backend.beliefs(Observation(case, {(*var, case): value for var, value in shown.items()}), keys, budget)
                seconds += time.perf_counter() - started
                asked += len(keys)
                cache[label] = {key[:2]: value for key, value in answers.items()}
            return cache[label]

        policy = plan(world, belief, myopic=config.planner == "myopic")
        regret = best_value - expected_utility(world, policy)
        backend.resolve(Period(name, values), Observation(name, {}))
        record = {"type": "round", "round": index + 1, "regret": round(regret, 6), "probes": size_of(policy),
                  "hypothetical_cases": len(cache)}
        rounds.append(record)
        if on_round:
            on_round(record)
    return {
        "type": "run-summary", "backend": getattr(backend, "name", "reasoner"), "stage": "probe", "family": NAME,
        "size": config.size, "seed": config.seed, "history": config.history, "rounds": config.rounds,
        "steps_per_query": config.steps_per_query, "planner": config.planner,
        "best_value": round(best_value, 6), "best_probes": size_of(best_policy),
        "regret": sum(r["regret"] for r in rounds) / len(rounds),
        "probes_per_round": sum(r["probes"] for r in rounds) / len(rounds),
        "queries": asked, "setup_seconds": round(setup_seconds, 3), "seconds": round(seconds, 3),
        "ms_per_query": round(1000 * seconds / max(1, asked), 3),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        **(backend.summary() if hasattr(backend, "summary") else {}),
    }
