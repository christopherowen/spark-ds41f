"""CPU contract checks for the candidate fidelity harness. No private inputs required."""
import copy
import importlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

PROBES = Path(__file__).resolve().parents[1] / "experiments/2026-12-12-c82-fidelity"
with patch.object(sys, "path", [str(PROBES), *sys.path]), patch.dict(sys.modules):
    fidelity = importlib.import_module("fidelity")
    replay = importlib.import_module("replay")


class Coverage(unittest.TestCase):
    def test_pinned_queries_cross_both_selection_stages(self):
        sizes = {p for name, (p, _) in fidelity.SITES.items() if name.startswith("code-20480-0@")}
        for ratio in (1, 2):
            first = (512 + 1) * ratio
            self.assertTrue({first - 1, first} <= sizes)
        for first in (2048 * 8 + 1, 2049 * 8 + 1):
            self.assertTrue({first - 1, first} <= sizes)


class Fidelity(unittest.TestCase):
    def setUp(self):
        self.ids = [4, 8, 1]
        self.cases = {"fixture": self.ids}
        sites = {"fixture": (2, fidelity.digest(self.ids))}
        context = patch.object(fidelity, "SITES", sites)
        context.start()
        self.addCleanup(context.stop)
        self.row = dict(target_lp=-2., top_id=8, top_lp=-.4, second_lp=-1.9)
        self.reply = dict(model=fidelity.MODEL, usage=dict(prompt_tokens=3), choices=[dict(
            prompt_token_ids=self.ids.copy(),
            prompt_logprobs=[None, {"8": {"logprob": -.2}}, {
                "1": {"rank": 17, "logprob": -2.}, "8": {"rank": 1, "logprob": -.4},
                "4": {"rank": 2, "logprob": -1.9}}],
            token_ids=[2])])

    def record(self, source):
        return fidelity.capture(self.cases, source, lambda name, ids: self.row.copy())

    def test_selects_target_even_outside_top_two(self):
        self.assertEqual(fidelity.completion_score("fixture", self.ids, self.reply), self.row)

    def response(self, body):
        response = copy.deepcopy(self.reply)
        prompt = body["prompt"]
        response["usage"]["prompt_tokens"] = len(prompt)
        choice = response["choices"][0]
        choice["prompt_token_ids"] = prompt
        choice["token_ids"] = [8]
        if "prompt_logprobs" in body:
            choice["prompt_logprobs"] += [None] * (len(prompt) - len(self.ids))
        else:
            del choice["prompt_logprobs"]
        return response

    def test_scored_position_keeps_its_prefix_with_two_unseen_suffixes(self):
        prompts = []

        def post(body):
            prompts.append(body["prompt"])
            return self.response(body)

        actual, checks = fidelity.position_checks("fixture", self.ids, post)
        self.assertEqual(actual, self.row)
        self.assertFalse(fidelity.changed(checks))
        first, greedy, a, b, repeat = prompts
        self.assertEqual(first, repeat)
        self.assertEqual(greedy, first[:-1])
        self.assertEqual(len(a), len(b))
        self.assertEqual(a[:3], b[:3])
        self.assertEqual(a[:3], first)
        self.assertNotEqual(a[3:], b[3:])

    def test_discriminates_repeat_length_suffix_and_greedy_drift(self):
        for fault in ("repeat", "longer", "suffix", "greedy"):
            calls = 0

            def post(body):
                nonlocal calls
                calls += 1
                response = self.response(body)
                choice = response["choices"][0]
                if fault == "greedy" and calls == 2:
                    choice["token_ids"] = [1]
                if calls in {"repeat": (5,), "longer": (3, 4), "suffix": (4,), "greedy": ()}[fault]:
                    choice["prompt_logprobs"][2]["1"]["logprob"] -= .5
                return response

            _, controls = fidelity.position_checks("fixture", self.ids, post)
            self.assertTrue(fidelity.changed(controls))
            self.assertEqual(controls["greedy_changed"], fault == "greedy")
            for key in ("repeat", "longer", "suffix"):
                self.assertEqual(controls[key]["max_abs_delta"], .5 if key == fault else 0)

    def test_candidate_uses_the_checked_model_and_forces_the_target(self):
        profile = Path("experiments/2026-10-26-spark-ds41f-candidate/candidate-82/tp4.json")
        study = unittest.mock.Mock(URL="http://127.0.0.1:8000")
        post = study.client.return_value._post
        post.side_effect = lambda url, body, timeout: self.response(body)
        with (patch.dict(sys.modules, study=study),
              patch.object(sys, "path", sys.path.copy()),
              patch.object(fidelity.subprocess, "check_output", return_value="a" * 40),
              patch.object(fidelity.subprocess, "run") as doctor):
            result = fidelity.served(self.cases, profile)
        doctor.assert_called_once()
        self.assertIn("--live", doctor.call_args.args[0])
        self.assertEqual(result["source"], "served")
        self.assertFalse(fidelity.changed(result["controls"]["fixture"]))
        self.assertEqual(post.call_count, 5)
        self.assertEqual(result["commit"], "a" * 40)
        self.assertEqual(len(result["profile_sha256"]), 64)
        self.assertEqual(post.call_args.args[1]["prompt"], self.ids)
        self.assertFalse(post.call_args.args[1]["add_special_tokens"])

    def test_rejects_misaligned_or_missing_prompt(self):
        for mutation in (lambda q: q["prompt_token_ids"].reverse(),
                         lambda q: q["prompt_logprobs"].pop(0),
                         lambda q: q["prompt_logprobs"][-1].pop("1"),
                         lambda q: q["prompt_logprobs"][-1].pop("4"),
                         lambda q: q["prompt_logprobs"][-1].clear()):
            reply = copy.deepcopy(self.reply)
            mutation(reply["choices"][0])
            with self.assertRaises(ValueError):
                fidelity.completion_score("fixture", self.ids, reply)

    def test_changed_input_or_missing_probe(self):
        for cases in ({"fixture": [4, 7, 1]}, {}, {"fixture": self.ids, "extra": self.ids}):
            with self.assertRaises(ValueError):
                fidelity.validate(cases)

    def test_missing_or_unmatched_records(self):
        base = self.record("deepseek")
        for mutation in (lambda b: b.update(revision="dba1be0a"),
                         lambda b: b.update(source="deepseek"),
                         lambda b: b["rows"].clear(),
                         lambda b: b["rows"]["fixture"].update(position=1),
                         lambda b: b["rows"]["fixture"].update(digest="wrong"),
                         lambda b: b["rows"]["fixture"].update(target_lp=float("nan")),
                         lambda b: b["rows"]["fixture"].update(second_lp=float("-inf"))):
            test = self.record("served")
            mutation(test)
            with self.assertRaises(ValueError):
                fidelity.compare(base, test)

    def test_summary_does_not_expose_tokens(self):
        base, cand = self.record("deepseek"), self.record("served")
        self.assertFalse(fidelity.compare(base, cand)["fixture"]["top_changed"])
        cand["rows"]["fixture"].update(top_id=4, target_lp=-3.)
        out = fidelity.compare(base, cand)["fixture"]
        self.assertTrue(out["top_changed"])
        self.assertEqual(out["target_logprob_delta"], -1.)
        self.assertAlmostEqual(out["candidate_gap"], 1.5)
        self.assertNotIn("top_id", out)

    def test_private_output_is_exclusive(self):
        with tempfile.TemporaryDirectory() as td:
            name = Path(td) / "scores.json"
            fidelity.save(name, self.cases)
            self.assertEqual(name.stat().st_mode & 0o077, 0)
            with self.assertRaises(FileExistsError):
                fidelity.save(name, {})

    def test_shared_prefix_stops_before_history_diverges(self):
        def reply(ids, lp):
            return dict(token_ids=ids, finish_reason="stop",
                        logprobs=dict(content=[dict(logprob=x) for x in lp]))
        a = reply([1, 2, 4], [-1, -2, -3])
        for b in (reply([1, 3, 4], [-1.25, -5, -12]), reply([1], [-1.25])):
            report = replay.pair(a, b)
            self.assertEqual(report["first_difference"], 1)
            self.assertEqual(report["max_shared_delta"], .25)

    def test_word_alignment_and_instruction_confusion(self):
        fixture = dict(target=dict(payload="abcd fish keep"), transformation="reverse_words")
        result = replay.transformation("dcba peek", fixture)
        self.assertEqual((result["edits"], result["ordered"]), (1, 1))
        self.assertFalse(result["correct"])
        self.assertEqual(replay.transformation("bcd fsh kp", fixture)["other_rule_only"], 3)
        self.assertTrue(replay.transformation("dcba hsif peek", fixture)["correct"])

    def test_repeating_incorrect_answer_is_still_wrong(self):
        c = dict(finish_reason="repetition", message=dict(content=None))
        self.assertFalse(replay.outcome(c, None)["correct"])
        c.update(finish_reason="stop", message=dict(
            content="ANSWERS\nPAYMENT: $9,979.09\nBALANCE_36: 655863.79\nINTEREST_36: 165110.97"))
        self.assertTrue(replay.outcome(c, None)["correct"])
        c["message"]["content"] += "\nPAYMENT: 9979.09"
        self.assertFalse(replay.outcome(c, None)["correct"])

    def test_incomplete_tool_is_never_an_exact_match(self):
        fixture = dict(target=dict(payload="abc", id=3, revision=2), transformation="reverse_words",
                       submit_key="k")
        call = dict(function=dict(name="submit_result",
                    arguments='{"id":3,"revision":2,"key":"k","text":"cba"}'))
        choice = dict(finish_reason="length", message=dict(tool_calls=[call]))
        self.assertFalse(replay.outcome(choice, fixture)["correct"])
        choice["finish_reason"] = "tool_calls"
        self.assertTrue(replay.outcome(choice, fixture)["correct"])
        call["function"]["arguments"] = "{}"
        self.assertFalse(replay.outcome(choice, fixture)["correct"])


if __name__ == "__main__":
    unittest.main()
