"""CPU contract checks for the candidate fidelity harness. No private inputs required."""
import copy
import importlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

PROBES = Path(__file__).resolve().parents[1] / "experiments/2026-12-12-c82-fidelity"
with patch.object(sys, "path", [str(PROBES), *sys.path]), patch.dict(sys.modules):
    fidelity = importlib.import_module("fidelity")
    context_checks = importlib.import_module("context_checks")
    replay = importlib.import_module("replay")
    retrieval = importlib.import_module("retrieval")
    path_sweep = importlib.import_module("path_sweep")
    mixed = importlib.import_module("mixed_replay")
    compare_replay = importlib.import_module("compare_replay")
    trace = importlib.import_module("spark_prefill_trace")
    hosted = importlib.import_module("hosted")


class HostedReference(unittest.TestCase):
    def test_collection_has_a_small_fixed_input_and_output_budget(self):
        plan = sum(hosted.cost(hosted.allowance(p), hosted.OUTPUT_LIMIT)
                   for _, p in hosted.CASES)
        self.assertLessEqual(plan, hosted.BUDGET)
        self.assertEqual(len(hosted.CASES), 8)
        self.assertEqual(hosted.BUDGET, 50000)
        for _, prompt in hosted.CASES:
            self.assertTrue(prompt.isascii() and prompt.endswith(hosted.QUESTION))
            local, remote = [hosted.body(prompt, m) for m in (hosted.LOCAL, hosted.REMOTE)]
            self.assertEqual(remote["messages"], local["messages"])
            self.assertEqual(remote["thinking"]["type"], "disabled")
            self.assertFalse(local["chat_template_kwargs"]["enable_thinking"])
            self.assertEqual(remote["max_tokens"], 12)
            self.assertNotIn("tools", remote)

    def test_collection_stops_on_first_error_and_cannot_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "official"
            sent = []

            def fail(data):
                sent.append(data)
                raise hosted.Invalid("HTTP 402")

            with self.assertRaisesRegex(hosted.Invalid, "402"):
                hosted.collect(folder, hosted.REMOTE, fail, {})
            with self.assertRaises(FileExistsError):
                hosted.collect(folder, hosted.REMOTE, fail, {})
            self.assertEqual(len(sent), 1)
            self.assertFalse((folder / "run.json").exists())

    def test_comparison_requires_matching_token_boundaries_and_usage(self):
        def answer(body):
            return dict(model=body["model"], usage=dict(prompt_tokens=30, completion_tokens=2,
                                                      total_tokens=32),
                        choices=[dict(finish_reason="stop", message=dict(content="1517"),
                                      logprobs=dict(content=[
                                          dict(token=t, logprob=-.2,
                                               top_logprobs=[dict(token=t, logprob=-.2)])
                                          for t in ("15", "17")]))])

        with tempfile.TemporaryDirectory() as d, patch.object(sys, "stdout", io.StringIO()):
            left, right = Path(d) / "local", Path(d) / "official"
            hosted.collect(left, hosted.LOCAL, answer, {})
            hosted.collect(right, hosted.REMOTE, answer, {})
            self.assertEqual(hosted.compare(left, right), 0)
            output = right / "plain.json"
            row = fidelity.read(output)
            self.assertNotIn(hosted.QUESTION, str(row))
            self.assertNotIn("1517", row.values())
            row["prompt_tokens"] += 1
            output.write_text(hosted.json.dumps(row))
            self.assertEqual(hosted.compare(left, right), 1)
            row["prompt_tokens"] -= 1
            row["rows"][0]["token"] = "different"
            output.write_text(hosted.json.dumps(row))
            self.assertEqual(hosted.compare(left, right), 1)
            data = answer({"model": hosted.REMOTE})
            tokens = data["choices"][0]["logprobs"]["content"]
            tokens.append(dict(token="<｜end▁of▁sentence｜>"))
            data["usage"].update(completion_tokens=3, total_tokens=33)
            parsed = hosted.record("plain", hosted.QUESTION, hosted.REMOTE, data)
            self.assertEqual(len(parsed["rows"]), 2)
            self.assertEqual(parsed["output_tokens"], 3)
            tokens[-1]["token"] = "stray"
            with self.assertRaisesRegex(hosted.Invalid, "misaligned"):
                hosted.record("plain", hosted.QUESTION, hosted.REMOTE, data)
            data["usage"]["completion_tokens"] = 100
            with self.assertRaisesRegex(hosted.Invalid, "usage outside"):
                hosted.record("plain", hosted.QUESTION, hosted.REMOTE, data)


class Coverage(unittest.TestCase):
    def test_index_trace_uses_global_rows_across_rank_local_chunks(self):
        shard = dict(start=1920)
        self.assertEqual([trace.chunk_start(shard, n) for n in (256, 256, 128)],
                         [1920, 2176, 2432])
        self.assertEqual(shard["start"], 1920)
        self.assertEqual(shard["next_index_row"], 2560)
        self.assertEqual(trace.chunk_start(dict(start=0), 256), 0)

    def test_pinned_queries_cross_both_selection_stages(self):
        sizes = {p for name, (p, _) in fidelity.SITES.items() if name.startswith("code-20480-0@")}
        for ratio in (1, 2):
            first = (512 + 1) * ratio
            self.assertTrue({first - 1, first} <= sizes)
        for first in (2048 * 8 + 1, 2049 * 8 + 1):
            self.assertTrue({first - 1, first} <= sizes)


class ReplayPaths(unittest.TestCase):
    def run_sweep(self, fault):
        def post(body):
            prefix, n = body["prompt"], body["max_tokens"]
            warm = n == 1 and "-new-" not in body["cache_salt"]
            hit = int(warm and fault != "no hits")
            token = 2 if fault == "choice" and warm else 1
            second = -3. if fault == "score" and warm else -2.
            scores = {f"token_id:{token}": -.2, "token_id:3": second}
            if fault == "short":
                n -= 1
            return dict(model=fidelity.MODEL, usage=dict(
                prompt_tokens=len(prefix), completion_tokens=n,
                prompt_tokens_details=dict(cached_tokens=hit)),
                choices=[dict(prompt_token_ids=prefix, token_ids=[token] * n,
                              logprobs=dict(top_logprobs=[scores] * n))])

        with (tempfile.TemporaryDirectory() as d, patch.object(path_sweep, "SIZES", (4,)),
              patch.object(sys, "stdout", io.StringIO())):
            return path_sweep.sweep(post, [0] * 4, Path(d))

    def test_detects_cache_only_score_and_choice_drift(self):
        self.assertEqual(self.run_sweep(None), dict(
            positions=4, hits=4, step_cold=0, step_replay=0, cold_replay=0, choices=0))
        self.assertEqual(self.run_sweep("score"), dict(
            positions=4, hits=4, step_cold=0, step_replay=4, cold_replay=4, choices=0))
        self.assertEqual(self.run_sweep("choice")["choices"], 4)

    def test_mixed_aliases_use_their_own_reference_and_require_hits(self):
        def generate(post, prompt, count, salt, *, model):
            return dict(cached=int("-" not in salt), rows=[dict(top_id=model, top_lp=-1.)])

        with patch.object(mixed, "generate", generate):
            runs = mixed.compare(None, lambda group, call, n: list(map(call, group)),
                                 ("stock", "glp", "loop"), [1] * 4096)
        self.assertFalse(mixed.failed(mixed.summary(runs)))
        self.assertEqual(set(runs["after"]), {"stock", "glp"})
        runs["repeat"]["loop"]["rows"][0]["top_lp"] = -2.
        self.assertTrue(mixed.failed(mixed.summary(runs)))
        runs["repeat"]["loop"]["rows"][0]["top_lp"] = -1.
        runs["after"]["stock"]["cached"] = 0
        self.assertTrue(mixed.failed(mixed.summary(runs)))

    def test_compare_two_boots_requires_matching_inputs_and_replay_reserve(self):
        with (tempfile.TemporaryDirectory() as d,
              patch.object(compare_replay, "SIZE", 4), patch.object(compare_replay, "SIZES", (4,))):
            root = Path(d)
            code = [9] * 4
            cfg = dict(commit="a", image="b", profile_sha256="c", max_model_len=64,
                       prompt_replay_tokens=3)
            boots = [(root / f"path{i}", root / f"cold{i}") for i in range(2)]

            def write_boot(boot, second, cached=1):
                paths, cold = boot
                paths.mkdir()
                cold.mkdir()
                fidelity.save(paths / "run.json", cfg)
                fidelity.save(cold / "run.json", dict(**cfg, digest=fidelity.digest(code), trials=2))
                row = dict(top_id=7, target_lp=-0.1, top_lp=-0.1, second_lp=second)
                records = [dict(digest=fidelity.digest(code + [7] * i), step=row,
                                cold=dict(cached=0, rows=[row]), replay=dict(cached=cached, rows=[row]))
                           for i in range(4)]
                fidelity.save(paths / "4.json", records)
                for trial in (1, 2):
                    fidelity.save(cold / f"{trial}.json", dict(cached=0, rows=[row] * 4))

            write_boot(boots[0], -2.)
            write_boot(boots[1], -2.)
            result = compare_replay.compare(code, boots)
            self.assertEqual((result["mismatches"], result["hits"]), (0, [4, 4]))
            with self.assertRaisesRegex(fidelity.InvalidProbe, "same run"):
                compare_replay.compare(code, [boots[0], boots[0]])
            with self.assertRaisesRegex(fidelity.InvalidProbe, "different input"):
                compare_replay.compare([3] * 4, boots)
            # Both boots are internally stable, but their runner-up scores differ.
            different = (root / "paths2", root / "cold2")
            write_boot(different, -2.0000001)
            result = compare_replay.compare(code, [boots[0], different])
            self.assertEqual(result["mismatches"], 20)
            self.assertEqual(result["first"][0]["fields"], ["second_lp"])
            self.assertNotIn("top_id", str(result))
            short = (root / "paths3", root / "cold3")
            write_boot(short, -2., cached=2)
            with self.assertRaisesRegex(fidelity.InvalidProbe, "leaves 2 tokens, need 3"):
                compare_replay.compare(code, [boots[0], short])

    def test_requires_real_hits_and_full_histories(self):
        with self.assertRaisesRegex(fidelity.InvalidProbe, "no cache hit"):
            self.run_sweep("no hits")
        with self.assertRaisesRegex(fidelity.InvalidProbe, "expected 4 tokens"):
            self.run_sweep("short")


class Context(unittest.TestCase):
    def test_retrieval_interventions_keep_the_length_and_change_one_field(self):
        name, prompt, offset = next(p for p in context_checks.probes(262144)
                                    if p[0] == "262143-middle")
        cases = list(retrieval.variants(prompt, offset))
        self.assertEqual(len(cases), 8)
        self.assertEqual(cases[0], ("original", prompt, offset))
        self.assertEqual({ids[offset] for _, ids, _ in cases}, set(context_checks.LETTERS))
        for label, ids, pos in cases[1:]:
            self.assertEqual(len(ids), len(prompt))
            self.assertEqual(ids[-7:-3], ids[pos - 5:pos - 1])
            if label.startswith("neighbor"):
                self.assertEqual(ids[:-7], prompt[:-7])
                self.assertEqual(ids[-3:], prompt[-3:])
                self.assertNotEqual(pos, offset)
            else:
                self.assertEqual(pos, offset)
                self.assertEqual(ids[:pos] + ids[pos+1:], prompt[:pos] + prompt[pos+1:])
                self.assertNotEqual(ids[pos], prompt[pos])

    def test_every_profile_reaches_its_last_prediction(self):
        profiles = Path("experiments/2026-10-26-spark-ds41f-candidate/candidate-82")
        small = {"tp1", "tp2-direct", "tp2-switched", "tp3-triangle-4k"}
        seen = set()
        with (patch.object(sys, "path", sys.path.copy()),
              patch.object(fidelity.subprocess, "check_output", return_value="a" * 40)):
            for profile in profiles.glob("*.json"):
                if not profile.stem.startswith(("tp", "pp")) or profile.stem.endswith("-dev"):
                    continue
                seen.add(profile.stem)
                limit = fidelity.configuration(profile)["max_model_len"]
                self.assertEqual(limit, 262144 if profile.stem in small else 1048576)
                sizes = fidelity.lengths(limit)
                self.assertEqual(sizes[-1] + 1, limit)
                for power in range(15, limit.bit_length() - 1):
                    n = 1 << power
                    self.assertTrue({n - 1, n, n + 1} <= set(sizes))
        self.assertTrue(small | {"tp4", "tp6-switched", "pp2-tp4-switched"} <= seen)
        with self.assertRaises(fidelity.InvalidProbe):
            fidelity.lengths(20000)

    def test_full_size_prompts_have_unique_keys_and_known_answers(self):
        # Check the final queries against an independent scan of the register.
        for limit in (262144, 1048576):
            answers = {}
            totals = set()
            for name, ids, offset in context_checks.probes(limit):
                size, depth = name.split("-")
                self.assertEqual(int(size), len(ids))
                self.assertLess(len(ids), limit)
                totals.add(len(ids))
                self.assertEqual(ids[offset - 5:offset - 1], ids[-7:-3])
                if len(ids) != limit - 1:
                    continue
                answers[depth] = ids[offset]
                if depth == "early":
                    keys = [tuple(ids[i + 1:i + 5])
                            for i in range(len(context_checks.HEADER), len(ids) - 10, 8)
                            if ids[i] == 24694]
                    self.assertEqual(len(keys), len(set(keys)))
                    self.assertLess(offset, 512)
                elif depth == "middle":
                    self.assertLess(abs(offset - limit // 2), 512)
                else:
                    self.assertLess(limit - offset, 512)
            self.assertEqual(totals, set(fidelity.lengths(limit)))
            self.assertEqual(set(answers), set(context_checks.DEPTHS))
            self.assertEqual(len(set(answers.values())), 3)

    @staticmethod
    def reply(body, generated):
        ids = body["prompt"]
        choices = body["logprob_token_ids"]
        probs = {f"token_id:{t}": -3. for t in choices}
        probs[f"token_id:{generated}"] = -.2
        output = [28, generated][-body["max_tokens"]:]
        choice = dict(prompt_token_ids=ids, finish_reason="length", token_ids=output,
                      logprobs=dict(top_logprobs=[{"token_id:28": -.1}, probs][-len(output):],
                                    token_logprobs=[-.1, -.2][-len(output):]))
        return dict(model=fidelity.MODEL, choices=[choice],
                    usage=dict(prompt_tokens=len(ids), completion_tokens=len(output),
                               prompt_tokens_details=dict(cached_tokens=0)))

    def test_context_rejects_truncation_missing_scores_and_wrong_positions(self):
        name, prompt, offset = next(context_checks.probes(262144))
        target = prompt[offset]
        other = next(t for t in context_checks.LETTERS if t != target)
        for generated in (target, other, 17):
            row = context_checks.measure(name, prompt, offset, lambda body: self.reply(body, generated))
            self.assertEqual(row["correct"], generated == target)
        for change in (lambda r: r["usage"].update(prompt_tokens=len(prompt) - 1),
                       lambda r: r["choices"][0].update(prompt_token_ids=prompt[1:]),
                       lambda r: r["choices"][0].update(token_ids=[]),
                       lambda r: r["choices"][0]["logprobs"]["top_logprobs"][0].pop(f"token_id:{other}"),
                       lambda r: r["choices"][0]["logprobs"]["top_logprobs"][0].update(
                           {f"token_id:{other}": float("nan")})):
            def broken(body):
                reply = self.reply(body, target)
                change(reply)
                return reply
            with self.assertRaises(fidelity.InvalidProbe):
                context_checks.measure(name, prompt, offset, broken)

    def test_context_compares_correctness_repeat_and_margin_separately(self):
        def post(body):
            self.assertIn(body["max_tokens"], (1, 2))
            self.assertLessEqual(len(body["prompt"]) + body["max_tokens"], 262144)
            self.assertNotIn("prompt_logprobs", body)
            self.assertNotIn("allowed_token_ids", body)
            self.assertLess(len(body["prompt"]), 262144)
            return self.reply(body, context_checks.LETTERS[0])

        with patch.object(sys, "stderr"):
            rows = context_checks.collect(262144, post)
        previous = dict(revision=fidelity.REVISION, max_model_len=262144, rows=rows)
        current = copy.deepcopy(previous)
        name = next(iter(rows))
        row = current["rows"][name]
        row["repeat"]["cached_tokens"] = 1024
        self.assertEqual(context_checks.summarize(current)[name]["repeat"]["max_abs_delta"], 0)
        row["repeat"]["scores"][1] -= .125
        row["first"]["margin"] -= .5
        result = context_checks.summarize(current, previous)[name]
        self.assertFalse(result["choice_changed"])
        self.assertEqual(result["repeat"]["max_abs_delta"], .125)
        self.assertEqual(result["continuation"]["max_abs_delta"], 0)
        self.assertTrue(context_checks.failed(result))
        self.assertAlmostEqual(result["margin_delta"], -.5)
        row["continuation"]["generated"] = 17
        self.assertTrue(context_checks.summarize(current)[name]["continuation"]["choice_changed"])
        row["continuation"]["prefix_matched"] = False
        self.assertIsNone(context_checks.summarize(current)[name]["continuation"])
        row["digest"] = "wrong"
        with self.assertRaises(fidelity.InvalidProbe):
            context_checks.summarize(current, previous)
        del current["rows"][name]
        with self.assertRaises(fidelity.InvalidProbe):
            context_checks.summarize(current)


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
        if source == "served":
            return fidelity.capture_served(self.cases, self.response)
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

    def test_site_override_is_recorded_in_effective_replay_and_profile(self):
        profile = Path("experiments/2026-10-26-spark-ds41f-candidate/candidate-82/tp4.json")
        with (patch.object(sys, "path", [str(PROBES.parents[1]), *sys.path]),
              patch.object(fidelity.subprocess, "check_output", return_value="a" * 40)):
            from spark_ds41f.config import cluster_recipe
            with patch.object(cluster_recipe, "site_settings", return_value={}):
                normal = fidelity.configuration(profile)
            settings = {"environment": {"VLLM_DS41_CED_REPLAY_WINDOW": "512"}}
            with patch.object(cluster_recipe, "site_settings", return_value=settings):
                other = fidelity.configuration(profile)
        self.assertEqual(normal["prompt_replay_tokens"], 2560)
        self.assertEqual(other["prompt_replay_tokens"], 512)
        self.assertNotEqual(normal["profile_sha256"], other["profile_sha256"])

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
                         lambda b: b.pop("controls"),
                         lambda b: b["controls"]["fixture"].pop("repeat"),
                         lambda b: b["controls"]["fixture"]["longer"].update(max_abs_delta=float("nan")),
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

    def test_reference_agreement_does_not_hide_unstable_inference(self):
        base, cand = self.record("deepseek"), self.record("served")
        cand["controls"]["fixture"]["suffix"]["max_abs_delta"] = .01
        result = fidelity.compare(base, cand)["fixture"]
        self.assertFalse(result["top_changed"])
        self.assertTrue(result["controls_changed"])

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
