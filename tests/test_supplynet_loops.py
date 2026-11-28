import random
import unittest

from probes.world import Variable, World
from supplynet import scale


def unrolled(network: scale.LoopNetwork, rates: scale.Rates, before: scale.Period, periods: list[str]) -> World:
    """The loop network over ``periods`` as one probes world, the period before them given by its labels."""
    variables = []
    for t, period in enumerate(periods):
        for front in network.fronts:
            previous = (front[0], front[1] + "@" + periods[t - 1]) if t else None
            name = (front[0], front[1] + "@" + period)
            if previous:
                variables.append(Variable(*name, "link", (previous,), rates.front_persist, rates.front_start))
            else:
                variables.append(Variable(*name, "root", given=rates.front_rate(float(before.values[front]))))
        for var, part in network.nodes.items():
            name = (var[0], var[1] + "@" + period)
            parents = tuple((p[0], p[1] + "@" + period) for p in part.parents)
            if part.kind == "or":
                variables.append(Variable(*name, "or", parents))
            elif part.kind == "carry":
                if t:
                    variables.append(Variable(*name, "link", ((part.parent[0], part.parent[1] + "@" + periods[t - 1]),), part.given, 0.0))
                else:
                    variables.append(Variable(*name, "root", given=part.given * float(before.values[part.parent])))
            else:
                variables.append(Variable(*name, "link", parents, part.given, part.without))
    return World(tuple(variables))


class LoopKnowledgeTests(unittest.TestCase):
    def test_matches_enumeration(self):
        rates = scale.Rates()
        size = scale.Size(zones=1, regions=2, routes=1, tiers=1, fanout=1, sensors=1)
        for seed in (1, 2, 3):
            rng = random.Random(seed)
            base = scale.generate_network(rng, size, rates)
            network = scale.loop_network(base, scale.Loops(carry=0.6, legs=(0.5, 0.1)))
            extra = random.Random(seed + 100)
            history = [scale.sample_loop_period(network, rates, rng, extra, "h1", None)]
            for name in ("t1", "t2"):
                history.append(scale.sample_loop_period(network, rates, rng, extra, name, history[-1]))
            knowledge = scale.JointKnowledge(network, rates)
            knowledge.observe(scale.Observation("h1", None, {}))
            knowledge.resolve(history[0])
            seen_all = {}
            for period in history[1:]:
                seen = {(*var, period.name): period.values[var] for var, part in network.nodes.items() if part.seen is not None}
                seen_all.update(seen)
                knowledge.observe(scale.Observation(period.name, period.previous, seen))
            posterior = knowledge.posterior()
            world = unrolled(network, rates, history[0], ["t1", "t2"])
            evidence = {(k[0], k[1] + "@" + k[2]): v for k, v in seen_all.items()}
            targets = [(p, s + "@" + t) for (p, s, t) in posterior]
            exact = world.posterior(evidence, targets)
            for key, value in posterior.items():
                self.assertAlmostEqual(value, exact[(key[0], key[1] + "@" + key[2])], places=10, msg=str(key))


if __name__ == "__main__":
    unittest.main()


class PairedWorldTests(unittest.TestCase):
    def test_zero_rates_give_the_published_posterior(self):
        # With no carry and no delay through a leg the variant is the published stage, draw for draw:
        # every queried posterior equals Knowledge's.
        from supplynet.backends import ReferenceBackend

        for size in ("s", "m"):
            for seed in (1, 2):
                rows = {}
                for loops in (None, scale.Loops(0.0, (0.0, 0.0))):
                    beliefs = []
                    backend = ReferenceBackend(scale.knowledge_for)
                    original = backend.beliefs
                    backend.beliefs = lambda o, k, b, original=original, beliefs=beliefs: beliefs.append(original(o, k, b)) or beliefs[-1]
                    config = scale.GameConfig(seed=seed, size=scale.SIZES[size], rounds=6, loops=loops)
                    summary = scale.run_game(config, backend)
                    rows[loops is None] = (beliefs, summary)
                (base, base_summary), (variant, variant_summary) = rows[True], rows[False]
                self.assertEqual([sorted(b) for b in base], [sorted(b) for b in variant])
                for b, v in zip(base, variant):
                    for key in b:
                        self.assertAlmostEqual(b[key], v[key], places=12)
                self.assertNotIn("variant", base_summary)
                self.assertEqual(variant_summary["variant"], "loops carry 0 legs 0/0")

    def test_variant_statements(self):
        rates = scale.Rates()
        network = scale.loop_network(scale.generate_network(random.Random(1), scale.SIZES["s"], rates), scale.Loops())
        lines = scale.rules(network, rates)
        self.assertIn("(: storm-g1 (Implication (Or (FrontStorm g1 $t) (Carry g1 $t)) (Storm g1 $t)) (CTV (STV 1 1) (STV 0 1)))", lines)
        self.assertIn("(: carry-g1 (Implication (And (NextPeriod $p $t) (Storm g1 $p)) (Carry g1 $t)) (CTV (STV 0.6 1) (STV 0 1)))", lines)
        self.assertTrue(any(line.startswith("(: legs-s1-1 (Implication (Or (Delayed ") for line in lines))
        self.assertEqual(scale.complete_predicates(network), ["Legs", "Storm"])
        with self.assertRaises(ValueError):
            scale.Knowledge(network, rates)
