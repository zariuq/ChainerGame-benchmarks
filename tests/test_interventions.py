import itertools
import random
import unittest
from dataclasses import replace

from probes import interventions, statements
from probes.world import Variable, World


def mutilated(world: World, treatment: str, value: bool) -> World:
    """Graph surgery: the treatment cut from its causes and set."""
    return replace(world, variables=tuple(
        Variable("Treated", treatment, "root", given=1.0 if value else 0.0) if v.var == ("Treated", treatment) else v
        for v in world.variables
    ))


def twin_posterior(world: World, evidence: dict, target_outcome: str, treatment: str) -> float:
    """P(the outcome, had the treatment been prevented | evidence), by enumerating
    the exogenous noise of the structural model: one draw per stochastic root,
    and per stochastic link one draw for each value of its parent. The factual
    and the counterfactual world share every draw."""
    draws = []
    for v in world.variables:
        if v.kind == "root" and v.stochastic:
            draws.append((v.var, None, v.given))
        elif v.kind == "link":
            for branch, p in ((True, v.given), (False, v.without)):
                if p not in (0.0, 1.0):
                    draws.append((v.var, branch, p))

    def evaluate(noise: dict, forced_off: str | None) -> dict:
        values = {}
        for v in world.variables:
            if forced_off is not None and v.var == ("Treated", forced_off):
                values[v.var] = False
            elif v.kind == "root":
                values[v.var] = noise.get((v.var, None), v.given == 1.0)
            elif v.kind == "link":
                branch = values[v.parents[0]]
                p = v.given if branch else v.without
                values[v.var] = noise[(v.var, branch)] if p not in (0.0, 1.0) else p == 1.0
            else:
                combine = all if v.kind == "and" else any
                values[v.var] = combine(values[parent] for parent in v.parents)
        return values

    mass = total = 0.0
    for bits in itertools.product((False, True), repeat=len(draws)):
        noise = {(var, branch): bit for (var, branch, _), bit in zip(draws, bits)}
        weight = 1.0
        for (var, branch, p), bit in zip(draws, bits):
            weight *= p if bit else 1.0 - p
        factual = evaluate(noise, None)
        if any(factual[var] != value for var, value in evidence.items()):
            continue
        mass += weight
        total += weight * evaluate(noise, treatment)[("Outcome", target_outcome)]
    return total / mass


class InterventionTests(unittest.TestCase):
    def test_doing_is_graph_surgery(self):
        for size in ("s", "m"):
            for seed in (1, 2, 3):
                world = interventions.build(random.Random(seed), interventions.SIZES[size])
                for value in (True, False):
                    evidence = {("Forced", "x1"): value, ("Prevented", "x1"): not value, ("Treated", "x1"): value}
                    if size == "m":
                        evidence.update({("Forced", "x2"): False, ("Prevented", "x2"): False, ("Treated", "x2"): True,
                                         ("Proxy", "u1"): True})
                    targets = [("Condition", "u1"), ("Outcome", "y1")]
                    augmented = world.posterior(evidence, targets)
                    rest = {var: v for var, v in evidence.items() if var[1] != "x1"}
                    surgery = mutilated(world, "x1", value).posterior(rest, targets)
                    for target in targets:
                        self.assertAlmostEqual(augmented[target], surgery[target], places=12, msg=(size, seed, value, target))

    def test_seeing_moves_the_condition_and_doing_does_not(self):
        world = interventions.build(random.Random(1), interventions.SIZES["s"])
        prior = next(v.given for v in world.variables if v.var == ("Condition", "u1"))
        natural = {("Forced", "x1"): False, ("Prevented", "x1"): False, ("Treated", "x1"): True}
        forced = {("Forced", "x1"): True, ("Prevented", "x1"): False, ("Treated", "x1"): True}
        seen = world.posterior(natural, [("Condition", "u1")])[("Condition", "u1")]
        done = world.posterior(forced, [("Condition", "u1")])[("Condition", "u1")]
        self.assertGreater(seen, prior + 0.2)
        self.assertAlmostEqual(done, prior, places=12)

    def test_without_is_the_twin_network_counterfactual(self):
        for size in ("s", "m"):
            for seed in (1, 2):
                world = interventions.build(random.Random(seed), interventions.SIZES[size])
                rng = random.Random(seed + 10)
                checked = 0
                for _ in range(40):
                    values = world.sample(rng)
                    evidence, queries, kinds = interventions.case(world, values, rng)
                    for query in queries:
                        if query[0] != "Without":
                            continue
                        x, y = interventions.pair(query[1])
                        twin = twin_posterior(world, evidence, y, x)
                        self.assertAlmostEqual(world.posterior(evidence, [query])[query], twin, places=12, msg=(size, seed, query))
                        checked += 1
                self.assertGreater(checked, 0, (size, seed))

    def test_kinds(self):
        world = interventions.build(random.Random(2), interventions.SIZES["m"])
        rng = random.Random(5)
        for _ in range(60):
            values = world.sample(rng)
            evidence, queries, kinds = interventions.case(world, values, rng)
            regime = "doing" if any(interventions.intervened(values, x) for x in ("x1", "x2")) else "seeing"
            for query in queries:
                self.assertNotIn(query, evidence)
                if query[0] == "Without":
                    x, y = interventions.pair(query[1])
                    self.assertEqual(kinds[query], "counterfactual")
                    self.assertTrue(evidence[("Outcome", y)] and evidence[("Treated", x)])
                else:
                    self.assertEqual(kinds[query], regime)

    def test_controls(self):
        world = interventions.build(random.Random(1), interventions.SIZES["m"])
        seeing, population = interventions.Seeing(), interventions.Population()
        seeing.begin(world, None, [])
        population.begin(world, None, [])
        rng = random.Random(3)
        gaps = {"seeing": [], "doing": [], "counterfactual": []}
        population_gaps = {"seeing": [], "doing": [], "counterfactual": []}
        from probes.world import Observation
        for _ in range(80):
            values = world.sample(rng)
            evidence, queries, kinds = interventions.case(world, values, rng)
            exact = world.posterior(evidence, queries)
            observation = Observation("t1", {(*var, "t1"): value for var, value in evidence.items()})
            keys = [(*query, "t1") for query in queries]
            for answers, into in ((seeing.beliefs(observation, keys, 0), gaps), (population.beliefs(observation, keys, 0), population_gaps)):
                for key in keys:
                    into[kinds[key[:2]]].append(abs(answers[key] - exact[key[:2]]))
        self.assertLess(max(gaps["seeing"]), 1e-12)
        self.assertGreater(sum(gaps["doing"]) / len(gaps["doing"]), 0.05)
        self.assertLess(max(population_gaps["seeing"] + population_gaps["doing"]), 1e-12)
        self.assertGreater(sum(population_gaps["counterfactual"]) / len(population_gaps["counterfactual"]), 0.05)

    def test_statements(self):
        world = interventions.build(random.Random(1), interventions.SIZES["s"])
        rules = statements.rules(world)
        self.assertIn("(: treated-x1 (Implication (Or (Forced x1 $t) (Allowed x1 $t)) (Treated x1 $t)) (CTV (STV 1 1) (STV 0 1)))", rules)
        self.assertIn("(: open-x1 (Implication (Prevented x1 $t) (Open x1 $t)) (CTV (STV 0 1) (STV 1 1)))", rules)
        self.assertIn("(: allowed-x1 (Implication (And (Tendency x1 $t) (Open x1 $t)) (Allowed x1 $t)) (CTV (STV 1 1) (STV 0 1)))", rules)
        self.assertIn("(: without-x1y1 (Implication (Or (Hit u1y1 $t) (Leak y1 $t)) (Without x1y1 $t)) (CTV (STV 1 1) (STV 0 1)))", rules)
        self.assertEqual(statements.complete_predicates(world), ["Allowed", "Open", "Outcome", "Treated", "Without"])


if __name__ == "__main__":
    unittest.main()
