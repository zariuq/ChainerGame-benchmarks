import os
import random
import unittest
from unittest.mock import patch

from supplynet import metta
from supplynet.core_backend import CoreBackend, CoreSession, EVIDENCE_K, LEARNED_PRIOR, parse
from supplynet.game import stage_rates
from supplynet.world import generate_network


class PlaceholderTests(unittest.TestCase):
    def test_core_prior_is_one_case_per_branch_and_shared_prior_is_unchanged(self):
        self.assertEqual(metta.PRIOR, "(CTV (STV 0.5 0.02) (STV 0.5 0.02))")
        for _, strength, confidence in parse(LEARNED_PRIOR)[1:]:
            self.assertEqual(strength, 0.5)
            self.assertAlmostEqual(EVIDENCE_K * confidence / (1 - confidence), 1)

    def test_backend_selects_prior_only_for_learned_rules(self):
        for stage, cycle in ((1, "timed"), (2, "timed"), (3, "timed"), (3, "untimed")):
            network = generate_network(random.Random(1), 3, 3 if stage >= 2 else 0, cycle if stage == 3 else None)
            rates = stage_rates(stage)
            for learned in (False, True):
                with self.subTest(stage=stage, cycle=cycle, learned=learned), patch(
                    "supplynet.core_backend.CoreSession"
                ) as session:
                    backend = CoreBackend(learned=learned)
                    backend.begin(network, rates, [])
                    original = metta.rules(network, rates, learned=learned)
                    expected = [parse(line.replace(metta.PRIOR, LEARNED_PRIOR)) for line in original]
                    told = session.return_value.tell.call_args_list
                    self.assertEqual(len(told), len(expected))
                    for call, (_, source, _, truth) in zip(told, expected, strict=True):
                        self.assertEqual(call.args[0], source)
                        self.assertEqual(call.args[2], truth)
                    backend.close()

    def test_reviews_match_for_each_backend_prior_and_exclude_certain_rules(self):
        for cycle in ("timed", "untimed"):
            network = generate_network(random.Random(1), 3, 3, cycle)
            rates = stage_rates(3)
            shared = metta.rules(network, rates, learned=True)
            core = metta.rules(network, rates, learned=True, prior=LEARNED_PRIOR)
            self.assertEqual(
                [metta.review(rule) for rule in shared],
                [metta.review(rule, prior=LEARNED_PRIOR) for rule in core],
            )
            for rule in metta.rules(network, rates):
                self.assertIsNone(metta.review(rule))
                self.assertIsNone(metta.review(rule, prior=LEARNED_PRIOR))


@unittest.skipUnless(os.environ.get("PLN_BINARY"), "set PLN_BINARY to the Rust local-model executable")
class RustSessionTests(unittest.TestCase):
    def test_failed_startup_is_reported(self):
        with patch.dict(os.environ, PLN_BINARY="/bin/false"):
            with self.assertRaisesRegex(RuntimeError, "core exited"):
                CoreSession()

    def test_session_tells_queries_and_replays_after_restart(self):
        core = CoreSession()
        try:
            core.tell("fact", ["Known", "h1"], ["STV", 1, 1])
            self.assertEqual(core.ask_many([("known", ["Known", "h1"])], "first"), {"known": 1})
            core.stop()
            core.start()
            self.assertEqual(core.ask_many([("known", ["Known", "h1"])], "replayed"), {"known": 1})
        finally:
            core.close()

    def test_initial_rate_snapshot_and_facts_both_contribute(self):
        core = CoreSession()
        try:
            for i in range(30):
                core.tell(f"case-{i}", ["Example", f"h{i}"], ["STV", int(i < 6), 1])
            before = core.ask_many([("p", ["Example", "new"])], "facts")["p"]
            core.tell("snapshot", ["=>", "True", ["Example", "$t"]], ["STV", 6 / 30, 30 / (30 + 800)])
            after = core.ask_many([("p", ["Example", "new"])], "snapshot-and-facts")["p"]
            self.assertAlmostEqual(before, (6 + 0.5) / 31)
            self.assertAlmostEqual(after, (12 + 0.5) / 61)
        finally:
            core.close()

    def test_round_timeout_discards_partial_answers_and_replays_tells(self):
        core = CoreSession(timeout=1)
        try:
            core.tell("fact", ["Known", "h1"], ["STV", 1, 1])
            call = core.call

            def timeout_one_query(code, timeout):
                if code == "!(ask (Slow new))":
                    raise TimeoutError("simulated stalled query")
                return call(code, timeout)

            with patch.object(core, "call", side_effect=timeout_one_query):
                answers = core.ask_many([("known", ["Known", "h1"]), ("slow", ["Slow", "new"])], "timeout")
            self.assertEqual(answers, {})
            self.assertEqual(core.rounds[-1]["failed"], "1 s round limit")
            self.assertEqual(core.ask_many([("known", ["Known", "h1"])], "recovered"), {"known": 1})
            with self.assertRaisesRegex(ValueError, "open question"):
                core.call("!(ask (Known $x))", 1)
        finally:
            core.close()


if __name__ == "__main__":
    unittest.main()
