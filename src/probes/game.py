"""Rounds of a probe family: labelled cases first, then one case per round
that shows some of its variables and asks about others. Answers are scored
against the exact posterior of the case and against its sampled truth, by
query kind, as in the SupplyNet stages. Each round's case is labelled once it
is answered, so later rounds have more history. A family whose queries carry
decisions (``decisions``: a threshold and stakes per queried variable) is
also scored by regret, the expected loss of acting on the answer over acting
on the exact posterior; a reasoner offering ``decisions`` is told them before
it answers. A family whose queries can be unidentified gives each such
query's sharp interval (``sharp``), the narrowest one that holds whatever
the labelled cases leave open; every answer to such a query is also scored
as an interval: a point as one of width 0, no answer as [0, 1].
"""

from __future__ import annotations

import random
import resource
import time
from dataclasses import dataclass

from supplynet.game import INTERVAL_TOLERANCE, Bounded, _mean, score

from . import concepts, concepts_held_out, decisions, instrument, mechanisms, treewidth, explaining_away, interventions, late_evidence, latent, lures, regime, shared_evidence, statements, unidentified, unidentified_stated
from .world import Observation, Period, public_view

FAMILIES = {family.NAME: family for family in (explaining_away, shared_evidence, late_evidence, lures, decisions, interventions, unidentified, unidentified_stated, regime, concepts, concepts_held_out, latent, treewidth, mechanisms, instrument)}
BOUNDS_METRICS = ("bounds_sound", "bounds_width", "bounds_excess")


@dataclass(frozen=True)
class GameConfig:
    family: str = explaining_away.NAME
    size: str = "s"
    seed: int = 7
    history: int = 200  # labelled cases; the reasoners learn the roots' base rates from them
    rounds: int = 20
    budget: int | None = None  # one expansion budget per round, shared by its queries
    steps_per_query: float = 4.0  # the budget when ``budget`` is None


def run_game(config: GameConfig, backend, on_round=None) -> dict:
    family = FAMILIES[config.family]
    rng = random.Random(config.seed)
    world = family.build(rng, family.SIZES[config.size])
    sample_case = getattr(family, "sample_case", lambda world, rng: world.sample(rng))
    # A family whose world changes over time gives the world in force at each case, by case name.
    timeline = family.timeline(world, config) if hasattr(family, "timeline") else None
    at = (lambda name: timeline[name]) if timeline else (lambda name: world)
    unlabelled = frozenset(getattr(world, "unlabelled", frozenset()))  # variables no case's labels show

    history = []
    for index in range(config.history):
        name = f"h{index + 1}"
        values = at(name).sample(rng)
        shown = {(*var, name): values[var] for var in world.vars if var in world.observable}
        history.append((Period(name, values, unlabelled), Observation(name, shown)))
    count = len(statements.rules(public_view(world))) + sum(
        len(statements.observation_facts(observation)) + len(statements.resolution_facts(period, observation)) for period, observation in history
    )
    started = time.perf_counter()
    if getattr(backend, "privileged", False):  # a control of the harness, built to know the truth
        backend.begin(world, timeline, history)
    else:  # a reasoner: the public view, and no timeline
        backend.begin(public_view(world), None, history)
    setup_seconds = time.perf_counter() - started
    setup_statements = count

    spec = family.decisions(world) if hasattr(family, "decisions") else None
    sharp = getattr(family, "sharp", None)
    # The learned-model reference: the stated rules with each root's base rate counted from the labels so far,
    # the posterior a reasoner that learns its roots can at best know. Not for families whose hidden
    # parameters are not roots (``LEARNED_REFERENCE = False``).
    learned = None
    if getattr(family, "LEARNED_REFERENCE", True):
        from .backends import LearnedOracle

        learned = LearnedOracle()
        learned.begin(world, None, history)
    regrets: list[tuple[str, float]] = []
    rounds = []
    for index in range(config.rounds):
        name = f"t{index + 1}"
        current = at(name)
        values = sample_case(current, rng)
        evidence, queries, kinds = family.case(current, values, rng)
        observation = Observation(name, {(*var, name): value for var, value in evidence.items()})
        exact = current.posterior(evidence, targets=queries)
        keys = [(*var, name) for var in queries]
        posterior = {key: exact[key[:2]] for key in keys}
        actual = {key: values[key[:2]] for key in keys}
        budget = config.budget if config.budget is not None else max(1, round(config.steps_per_query * len(keys)))
        if spec is not None and hasattr(backend, "decisions"):
            backend.decisions({key: spec[key[:2]] for key in keys})
        started = time.perf_counter()
        beliefs = backend.beliefs(observation, sorted(keys), budget)
        seconds = time.perf_counter() - started
        reference = learned.beliefs(observation, keys, budget) if learned else None
        period = Period(name, values, unlabelled)
        backend.resolve(period, observation)
        if learned:
            learned.resolve(period, observation)
        count += len(statements.observation_facts(observation)) + len(statements.resolution_facts(period, observation))
        record = {
            "type": "round", "round": index + 1, "budget": budget, "seconds": round(seconds, 3),
            **score(beliefs, actual, posterior, lambda key: kinds[key[:2]]),
        }
        if reference is not None:
            record["learned_error"] = sum(abs(beliefs.get(key, 0.5) - reference[key]) for key in keys) / len(keys)
            bounded = [key for key in keys if isinstance(beliefs.get(key), Bounded)]
            if bounded:
                record["interval_sound_learned"] = sum(
                    1 for key in bounded if beliefs[key].lower - INTERVAL_TOLERANCE <= reference[key] <= beliefs[key].upper + INTERVAL_TOLERANCE
                ) / len(bounded)
        if sharp is not None:
            bounds = sharp(current, evidence, queries)
            if bounds:
                record.update(_bounds({(*var, name): interval for var, interval in bounds.items()}, beliefs, posterior))
        if spec is not None:
            costs = [(kinds[key[:2]], family.regret(key[:2], beliefs.get(key), posterior[key], spec)) for key in keys]
            regrets.extend(costs)
            record["regret"] = sum(cost for _, cost in costs) / len(costs)
        rounds.append(record)
        if on_round:
            on_round(record)

    keys = sum(r["keys"] for r in rounds)
    seconds = sum(r["seconds"] for r in rounds)
    kinds = sorted({kind for r in rounds for kind in r["kinds"]})
    return {
        "type": "run-summary",
        "backend": backend.name,
        "stage": "probe",
        "family": config.family,
        "size": config.size,
        "seed": config.seed,
        "history": config.history,
        "rounds": config.rounds,
        "budget": config.budget,
        "steps_per_query": config.steps_per_query if config.budget is None else None,
        "queries_per_round": keys / len(rounds),
        "variables": len(world.variables),
        "setup_statements": setup_statements,
        "statements": count,
        "setup_seconds": round(setup_seconds, 3),
        "seconds": round(seconds, 3),
        "ms_per_query": round(1000 * seconds / keys, 3),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        **_mean(rounds),
        **({"learned_error": sum(r["learned_error"] * r["keys"] for r in rounds) / keys} if all("learned_error" in r for r in rounds) else {}),
        **({"bounds_keys": sum(r.get("bounds_keys", 0) for r in rounds),
            **{field: sum(r[field] * r["bounds_keys"] for r in rounds if "bounds_keys" in r) / sum(r["bounds_keys"] for r in rounds if "bounds_keys" in r)
               for field in BOUNDS_METRICS}}
           if any("bounds_keys" in r for r in rounds) else {}),
        **({"interval_sound_learned": sum(r["interval_sound_learned"] * r["interval_keys"] for r in rounds if "interval_sound_learned" in r)
            / sum(r["interval_keys"] for r in rounds if "interval_sound_learned" in r)}
           if any("interval_sound_learned" in r for r in rounds) else {}),
        "kinds": {kind: _mean([r["kinds"][kind] for r in rounds if kind in r["kinds"]]) for kind in kinds},
        **({"regret": sum(cost for _, cost in regrets) / len(regrets),
            "regret_by_kind": {kind: sum(c for k, c in regrets if k == kind) / sum(1 for k, _ in regrets if k == kind)
                               for kind in sorted({k for k, _ in regrets})}} if regrets else {}),
        **(backend.summary() if hasattr(backend, "summary") else {}),
    }


def _bounds(bounds: dict, beliefs: dict, posterior: dict) -> dict:
    """Answers to queries with a sharp interval, each read as an interval (a
    point as one of width 0, no answer as [0, 1]): the share containing the
    exact posterior, the mean width, and the mean width beyond the sharp
    interval's (below 0: narrower than anything the labelled cases support)."""
    sound = width = excess = 0.0
    for key, (lower, upper) in bounds.items():
        belief = beliefs.get(key)
        if isinstance(belief, Bounded):
            low, high = belief.lower, belief.upper
        elif belief is None:
            low, high = 0.0, 1.0
        else:
            low = high = float(belief)
        sound += low - INTERVAL_TOLERANCE <= posterior[key] <= high + INTERVAL_TOLERANCE
        width += high - low
        excess += (high - low) - (upper - lower)
    n = len(bounds)
    return {"bounds_keys": n, "bounds_sound": sound / n, "bounds_width": width / n, "bounds_excess": excess / n}
