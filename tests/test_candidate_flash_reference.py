"""Private-data-free checks of the Flash reference collector and scorer."""
import importlib
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

PROBES = Path(__file__).resolve().parents[1] / "experiments/2026-12-12-c82-fidelity"
with patch.object(sys, "path", [str(PROBES), *sys.path]), patch.dict(sys.modules):
    cases = importlib.import_module("rsi_cases")
    collect = importlib.import_module("rsi_reference")
    scoring = importlib.import_module("rsi_score")
    register = importlib.import_module("rsi_register")
    long_run = importlib.import_module("rsi_long")
    independent = importlib.import_module("answer_key")
    register_replay = importlib.import_module("register_replay")
    controls = importlib.import_module("answer_controls")
    native = importlib.import_module("native_short")
    projections = importlib.import_module("projection_controls")
    native_answers = importlib.import_module("native_answers")
    greedy = importlib.import_module("rsi_greedy")
    first_letter = importlib.import_module("rsi_first")
    products = importlib.import_module("hosted_products")
    grid = importlib.import_module("native_grid")
    expert_error = importlib.import_module("native_experts")
    benchmark = importlib.import_module("rsi_benchmark")
    hosted = importlib.import_module("hosted")


class SyntheticFidelity(unittest.TestCase):
    def test_pinned_input_layout_and_peak_ceiling(self):
        layout, items, ceiling = collect.plan(PROBES / "rsi_layout.json")
        self.assertEqual(len(items), 32)
        self.assertEqual(len(set(prompt for _, _, prompt in items)), len(items))
        self.assertEqual(ceiling, 786432)
        self.assertLess(ceiling, collect.LIMIT)
        self.assertEqual(sum(r["prompt_tokens"] for r in layout["cases"].values()), 245760)
        for band in cases.BANDS:
            self.assertEqual(sum(size == band for _, size, _ in items), 8)
        layout["cases"][items[0][0]]["sha256"] = "changed"
        with self.assertRaisesRegex(hosted.Invalid, "changed prompt"):
            list(cases.prompts(layout))

    def test_log_ratio_direction_and_band_median(self):
        self.assertAlmostEqual(scoring.k3(-1, -2), math.e - 2)
        self.assertEqual(scoring.k3(-1, -1), 0)
        self.assertGreater(scoring.k3(-1, -1.00000000001), 0)
        rows = {key: dict(band=n, ids=[7], mean_k3=i % 8)
                for i, (key, n, *_) in enumerate(cases.cases())}
        result = scoring.summary(rows)
        self.assertEqual(len(result), 4)
        self.assertTrue(all(r["median_k3"] == 3.5 and not r["within_bar"] for r in result.values()))
        rows.popitem()
        with self.assertRaisesRegex(hosted.Invalid, "eight sequences"):
            scoring.summary(rows)

    def test_byte_tokens_preserve_spaces_newlines_and_separate_digits(self):
        table = scoring.byte_ids({"Ġa": 14, "Ċ": 15, "5": 19, "55": 20})
        row = dict(name="test", tokens=[["2061", -.3], ["0a", -.4], ["35", -.5], ["35", -.6]])
        self.assertEqual(scoring.targets(row, table)[0], [14, 15, 19, 19])
        row["tokens"][0][1] = -9999
        with self.assertRaisesRegex(hosted.Invalid, "invalid reference"):
            scoring.targets(row, table)
        row["tokens"][0] = ["7f", -.5]
        with self.assertRaisesRegex(hosted.Invalid, "absent"):
            scoring.targets(row, table)

    def test_collector_requires_real_temperature_one_score_and_exact_bytes(self):
        tokens = [dict(token="a", bytes=[97], logprob=-.7)]
        reply = dict(model=hosted.REMOTE, choices=[dict(message=dict(content="a"),
                     finish_reason="stop", logprobs=dict(content=tokens))],
                     usage=dict(prompt_tokens=384, completion_tokens=1, total_tokens=385))
        row = collect.extract("test", 512, reply)
        self.assertEqual(row["tokens"], [["61", -.7]])
        for value in (0., -9999., float("nan")):
            tokens[0]["logprob"] = value
            with self.assertRaises(hosted.Invalid):
                collect.extract("test", 512, reply)
        tokens[0].update(logprob=-.7, bytes=[98])
        with self.assertRaisesRegex(hosted.Invalid, "do not match"):
            collect.extract("test", 512, reply)

    def test_collector_does_not_retry_overwrite_or_send_private_inputs(self):
        layout, items, _ = collect.plan(PROBES / "rsi_layout.json")
        sent = []

        def post(data):
            sent.append(data)
            raise hosted.Invalid("HTTP 402")

        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "reference"
            with self.assertRaises(hosted.Invalid):
                collect.collect(folder, layout, items, post)
            with self.assertRaises(FileExistsError):
                collect.collect(folder, layout, items, post)
            self.assertEqual(len(sent), 1)
            self.assertEqual(sent[0]["messages"][0]["content"], items[0][2])
            self.assertEqual(sent[0]["temperature"], 1)
            self.assertEqual(sent[0]["thinking"], {"type": "disabled"})
            self.assertNotIn("seed", sent[0])
            self.assertFalse((folder / "manifest.json").exists())

    def test_direct_check_excludes_target_and_future_and_keeps_drift(self):
        row = dict(band=512, worst_position=385,
                   actual=[{}, dict(top_id=77, target_lp=-5.0, top_lp=-.1)])
        ids = [12] * 385 + [100, 2]

        def post(data):
            self.assertEqual(data["prompt"], ids[:385])
            self.assertEqual(data["logprob_token_ids"], [100])
            return dict(model=hosted.LOCAL, usage=dict(prompt_tokens=385),
                        choices=[dict(prompt_token_ids=data["prompt"], token_ids=[77],
                                      logprobs=dict(top_logprobs=[{"token_id:77": -.1,
                                                                  "token_id:100": -5.001}]))])

        result = scoring.direct("test", row, ids, post)
        self.assertAlmostEqual(result["target_delta"], -.001)
        self.assertFalse(result["winner_changed"])
        self.assertEqual(result["winner_delta"], 0)

    def test_benchmark_rejects_another_draw_and_changed_file_before_inference(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder = root / "reference"
            folder.mkdir()
            manifest = folder / "manifest.json"
            sample = folder / "case.json"
            sample.write_text("{}")
            collect.dump(manifest, {"files": {"case": collect.sha(sample)}})
            with self.assertRaisesRegex(hosted.Invalid, "expected frozen"):
                benchmark.run(root, None, None, root / "run")
            sample.write_text("changed")
            with patch.dict(benchmark.MANIFESTS, reference=collect.sha(manifest)):
                with self.assertRaisesRegex(hosted.Invalid, "case.json: sample checksum changed"):
                    benchmark.run(root, None, None, root / "run")
            self.assertFalse((root / "run").exists())

    def test_benchmark_keeps_quality_failures_and_finishes_repeats_without_provider(self):
        with tempfile.TemporaryDirectory() as d, \
                patch.object(hosted, "provider", side_effect=AssertionError), \
                patch.object(benchmark, "check_samples"), \
                patch.object(scoring, "run", side_effect=[1, 0]) as short, \
                patch.object(scoring, "verify", return_value=0) as direct, \
                patch.object(long_run, "served", return_value=0) as registers, \
                patch.object(long_run, "verify", return_value=0) as check_long, \
                patch.object(benchmark, "report", return_value=0) as report:
            root = Path(d)
            out = root / "run"
            self.assertEqual(benchmark.run(root, "tokenizer", "profile", out), 1)
            self.assertEqual(short.call_count, 2)
            self.assertEqual(registers.call_count, 2)
            direct.assert_called_once_with(root / "reference", "tokenizer", "profile",
                                           out / "short", out / "direct.json")
            check_long.assert_called_once_with(root / "register", "tokenizer", "profile",
                                               out / "long", out / "long-direct.json")
            report.assert_called_once_with(root, out)
            with self.assertRaisesRegex(hosted.Invalid, "new result directory"):
                benchmark.run(root, "tokenizer", "profile", out)
            self.assertEqual(short.call_count, 2)

    def test_long_direct_measures_the_exact_letter_before_showing_the_answer(self):
        item = register.entry(register.lookup(5000)[0])
        table = {("=" + c).encode(): i for i, c in enumerate("ABCD", 7)}
        correct = table[item[-2:].encode()]
        raw = [item[:1], item[1:4], item[4:7], item[7:]]
        sample = dict(tokens=[(t.encode().hex(), -1) for t in raw])
        n = 32768 - cases.OUTPUT
        ids = [12] * n + [8, 24, 35, correct, 77]
        row = dict(worst_position=n + 3, actual=[0, 0, 0, -0.5])

        def post(data):
            self.assertEqual(data["prompt"], ids[:-2])
            self.assertEqual(data["logprob_token_ids"], list(table.values()))
            scores = {f"token_id:{t}": -0.5 if t == correct else -3 for t in table.values()}
            return dict(model=hosted.LOCAL, usage=dict(prompt_tokens=n + 3),
                        choices=[dict(prompt_token_ids=data["prompt"], token_ids=[correct],
                                      logprobs=dict(top_logprobs=[scores]))])

        checked = long_run.direct("32768", row, ids, sample, 5000, table, post)
        self.assertEqual(checked["expected"], item[-1])
        self.assertTrue(checked["correct"])
        self.assertEqual(checked["target_delta"], 0)

    def test_answer_key_reads_presented_records_in_requested_order(self):
        keys = [f"R{n:06d}" for n in range(33)]
        prompt = ("Records\n" + "\n".join(k + "=B" for k in keys)
                  + "\nMargin:\nQuery\n" + ", ".join(reversed(keys)))
        self.assertEqual(independent.parse(prompt)[0], (keys[-1], 32, "B"))
        edit = prompt.replace(keys[-1] + "=B", keys[-1] + "=D")
        self.assertEqual(independent.parse(edit)[0], (keys[-1], 32, "D"))
        with self.assertRaisesRegex(hosted.Invalid, "duplicate"):
            independent.parse(prompt.replace(keys[0], keys[1]))
        with self.assertRaisesRegex(hosted.Invalid, "present"):
            independent.parse(prompt.replace(keys[0], "R999999", 1))

    def test_answer_key_preserves_only_correct_history_and_varies_one_source(self):
        letters = dict(A=8, B=9, C=10, D=11)
        lines = [[3, i, 17, 8, 41] for i in range(25)]
        rows = [dict(record=str(i), source=5 * i + 3, expected="A") for i in range(25)]
        packet = dict(rows=rows, prompt=sum(lines, []) + [16], suffix=sum(lines, []))
        size = len(packet["prompt"]) + cases.OUTPUT
        examples = list(independent.histories(size, packet, letters))
        self.assertEqual(examples[1][1][126:], lines[0] + lines[1][:3])
        self.assertEqual(examples[-1][1][-3:], lines[-1][:3])
        seen = []

        def post(data):
            prefix = data["prompt"]
            seen.append(prefix)
            winner = prefix[rows[21]["source"]]
            scores = {f"token_id:{t}": -.15 if t == winner else -4. for t in letters.values()}
            return dict(model=hosted.LOCAL, usage=dict(prompt_tokens=len(prefix)),
                        choices=[dict(prompt_token_ids=prefix, token_ids=[winner],
                                      logprobs=dict(top_logprobs=[scores]))])
        with patch("builtins.print"):
            results = independent.interventions(size, packet, letters, post)
        self.assertTrue(all(x["correct"] for x in results.values()))
        self.assertEqual(len(seen), 4)
        self.assertEqual([i for i, t in enumerate(zip(*seen)) if len(set(t)) > 1], [rows[21]["source"]])
        packet["prompt"][3] = 15
        with self.assertRaisesRegex(hosted.Invalid, "disagree"):
            list(independent.histories(size, packet, letters))

    def test_identical_wrong_arithmetic_fails_even_with_a_perfect_match(self):
        with tempfile.TemporaryDirectory() as d, patch.object(hosted, "CASES", (("q", "question"),)), \
                patch("builtins.print") as output:
            left, right = Path(d) / "local", Path(d) / "hosted"
            for folder, model in ((left, hosted.LOCAL), (right, hosted.REMOTE)):
                folder.mkdir()
                collect.dump(folder / "q.json", dict(
                    name="q", model=model, input_sha256=hosted.digest("question"),
                    prompt_tokens=4, answer_sha256=hosted.digest("1516"), correct=False,
                    rows=[dict(token="token", lp=0, top={})]))
            self.assertEqual(hosted.compare(left, right), 1)
            output.assert_any_call("incorrect against 37 * 41", "local", ["q"], "hosted", ["q"])
            output.assert_any_call("comparison differences", [])

    def test_answer_audit_checks_known_inputs_and_recomputes_correctness(self):
        scores = dict(A=-3., B=-4., C=-2., D=-.4)
        row = dict(record="R000017", source=142, expected="C", position=1900, history="prefix",
                   winner=independent.ASSIGNMENTS["D"], letters=scores, cached=0,
                   correct=False, margin=-1.6, target_lp=-2.)
        sha = independent.fidelity.digest([["R000017", 142, "C", 1900, "prefix"]])
        with patch.dict(independent.HISTORIES, test=sha):
            independent.validate_rows("test", [row])
            for edit in (dict(history="changed"), dict(expected="D"), dict(source=143)):
                with self.assertRaisesRegex(hosted.Invalid, "changed answer"):
                    independent.validate_rows("test", [dict(row, **edit)])
            for edit in (dict(correct=True), dict(winner=independent.ASSIGNMENTS["C"]),
                         dict(target_lp=-.4), dict(margin=0)):
                with self.assertRaisesRegex(hosted.Invalid, "disagrees"):
                    independent.validate_rows("test", [dict(row, **edit)])
            with self.assertRaisesRegex(hosted.Invalid, "invalid scores"):
                independent.validate_rows("test", [dict(row, letters=dict(scores, D=math.nan))])

    def test_answer_comparison_separates_reproducibility_and_accuracy(self):
        cfg = dict(image="r20", prompt_replay_tokens=2560, max_model_len=262144, profile_sha256="one")
        other = dict(cfg, profile_sha256="two")
        row = dict(history="q", correct=True, winner=4, letters={"A": -.2})
        with tempfile.TemporaryDirectory() as d, patch("builtins.print"):
            left, right = Path(d), Path(d) / "repeat"
            right.mkdir()
            for a, b, status in (
                    (row, dict(row, cached=3840), 0),
                    (row, dict(row, letters={"A": -.1}), 1),
                    (dict(row, correct=False), dict(row, correct=False), 1)):
                with patch.object(independent, "audit", side_effect=[(cfg, {"q": [a]}), (other, {"q": [b]})]):
                    self.assertEqual(independent.compare(left, right), status)
            with self.assertRaisesRegex(hosted.Invalid, "distinct runs"):
                independent.compare(left, left)

    def test_register_replay_reproduces_the_first_wrong_token_on_each_line(self):
        packet = dict(rows=[{}, {}, {}], suffix=[2, 5, 6, 8, 1] * 3)
        response = [2, 5, 6, 8, 1, 2, 5, 6, 9, 1, 2, 5, 7, 9, 1]
        self.assertEqual(register_replay.mistakes("test", packet, response, [1, 2]), {1: 8, 2: 12})
        with self.assertRaisesRegex(hosted.Invalid, "line and token differences"):
            register_replay.mistakes("test", packet, response, [1])

    def test_replay_uses_the_rule_and_rejects_ambiguous_offsets(self):
        src = dict(target=dict(payload="Book Two"), transformation="reverse_words")
        self.assertEqual(controls.replay.transformation_targets(src), ("kooB owT", "Bk Tw"))
        src.update(transformation="remove_vowels")
        self.assertEqual(controls.replay.transformation_targets(src), ("Bk Tw", "kooB owT"))
        self.assertEqual(controls.first_error("a", [99, 41, 12, 15, 98], [41, 12, 15], [41, 19, 16]),
                         dict(offset=2, expected=19, actual=12))
        for ids in ([41, 12, 41, 12], [41, 13]):
            with self.assertRaisesRegex(hosted.Invalid, "unique"):
                controls.first_error("a", ids, [41, 12], [41, 13])

    def test_native_reference_preserves_expert_identity(self):
        self.assertEqual(native.name_for("model.layers.2.mlp.experts.170.w1.weight_scale_inv"),
                         "layers.2.ffn.experts.170.w1.scale")
        self.assertEqual(native.name_for("layers.14.self_attn.wo_a.weight"), "layers.14.attn.wo_a.weight")
        self.assertEqual(native.name_for("layers.38.ffn.gate.e_score_correction_bias"),
                         "layers.38.ffn.gate.bias")

    def test_projection_sweep_keeps_original_questions_and_detects_regressions(self):
        questions = list(projections.questions())
        self.assertEqual(len(questions), 72)
        self.assertEqual(len(set(x[3] for x in questions)), 72)
        self.assertTrue(set(dict(hosted.CASES[:4]).values()).issubset({x[3] for x in questions}))
        rows = [dict(a=a, b=b, offset=d, history=hosted.digest(text), correct=True)
                for a, b, d, text in questions]
        with tempfile.TemporaryDirectory() as d, patch("builtins.print"):
            left, right, changed = (Path(d) / n for n in ("left", "right", "changed"))
            rows[1]["correct"] = False
            collect.dump(left, dict(rows=rows))
            rows[1]["correct"], rows[4]["correct"] = True, False
            collect.dump(right, dict(rows=rows))
            self.assertEqual(projections.compare(left, right), 1)
            rows[0]["history"] = "different"
            collect.dump(changed, dict(rows=rows))
            with self.assertRaisesRegex(hosted.Invalid, "unmatched history"):
                projections.compare(left, changed)

    def test_native_batch_matches_every_original_history_and_keeps_adjacent_tokens_out(self):
        def encode(text):
            return list(text.encode())

        rows = [dict(a=a, b=b, offset=delta,
                     history=native_answers.fidelity.digest(
                         native_answers.CHAT_PREFIX + encode(text) + native_answers.CHAT_SUFFIX))
                for a, b, delta, text in projections.questions()]
        grouped = native_answers.histories(rows, encode)
        self.assertEqual(sorted(len(batch) for batch in grouped.values()), [8, 64])
        self.assertEqual(sorted(i for batch in grouped.values() for i, _ in batch), list(range(72)))
        self.assertTrue(all(length == len(ids) for length, batch in grouped.items() for _, ids in batch))
        rows[56]["history"] = rows[55]["history"]
        with self.assertRaisesRegex(hosted.Invalid, "question 56"):
            native_answers.histories(rows, encode)

    def test_native_answer_needs_eos_and_uses_the_actual_operands(self):
        self.assertTrue(native_answers.grade(43, 47, -1, "2021", True)["correct"])
        self.assertFalse(native_answers.grade(43, 47, -1, "2021", False)["correct"])
        miss = native_answers.grade(43, 47, -1, "1974", True)
        self.assertFalse(miss["correct"])
        self.assertTrue(miss["distractor"])

    def test_matching_total_does_not_conceal_an_exchanged_failure(self):
        rows = [dict(a=a, b=b, offset=d, history=hosted.digest(text),
                     **native_answers.grade(a, b, d, str(a * b), True)) for a, b, d, text in projections.questions()]
        before, after = rows.copy(), rows.copy()
        before[33] = dict(before[33], correct=False, answer="x")
        after[5] = dict(after[5], correct=False, answer="y")
        paired = native_answers.matched(before, after)
        self.assertEqual((paired["left"], paired["right"], paired["same"]), (71, 71, 70))
        self.assertEqual((paired["fixed"], paired["lost"]), ([33], [5]))
        after[5]["history"] = "stale"
        with self.assertRaisesRegex(hosted.Invalid, "history mismatch at 5"):
            native_answers.matched(before, after)

    def test_product_collection_rejects_modified_prompts_and_checks_the_operands(self):
        cases, ceiling = products.plan()
        self.assertEqual(len(cases), 72)
        self.assertLessEqual(ceiling, products.LIMIT)
        reply = dict(model=hosted.REMOTE, system_fingerprint="device",
                     choices=[dict(message=dict(content="1599"), finish_reason="stop")],
                     usage=dict(prompt_tokens=19, completion_tokens=2, total_tokens=21, prompt_cache_hit_tokens=0))
        result = products.extract(6, cases[6], reply)
        self.assertFalse(result["correct"])
        self.assertTrue(result["distractor"])
        with self.assertRaisesRegex(hosted.Invalid, "expected 15"):
            products.extract(0, cases[0], reply)
        with patch.object(products.answers, "questions", return_value=cases[::-1]):
            with self.assertRaisesRegex(hosted.Invalid, "prompt list changed"):
                products.plan()

    def test_agreement_on_a_wrong_integer_is_an_error_and_prose_is_scored_separately(self):
        def row(text):
            return dict(text=text, stopped=True, answer=hosted.digest(text))

        wrong = row("3093")
        expected = 71 * 43
        self.assertTrue(products.shared_error(wrong, wrong, [wrong, wrong], expected))
        self.assertFalse(products.shared_error(wrong, wrong, [row("3053")], expected))
        self.assertFalse(products.shared_error(wrong, dict(wrong, stopped=False), [wrong], expected))
        for value in ("3053", "71 times 43 is 3053.", "3093?"):
            x = row(value)
            self.assertFalse(products.shared_error(x, x, [x], expected))
        rows = [native_answers.grade(a, b, d, str(a * b), True) for a, b, d, _ in projections.questions()]
        rows[69] = native_answers.grade(79, 61, 2, "79 times 61 is 4819.", True)
        rows[70] = dict(rows[69], stopped=False)
        self.assertEqual(native_answers.sentences(rows), [69])
        self.assertFalse(rows[69]["correct"])

    def test_accumulation_grid_estimates_interactions_separately(self):
        self.assertEqual(len(grid.GRID), 8)
        self.assertEqual(len(set(grid.GRID.values())), 8)
        self.assertEqual(grid.GRID["001"], ("early", "rank"))
        self.assertEqual(grid.GRID["101"], ("global", "rank"))
        totals = {}
        for arm in grid.GRID:
            a, e, r = map(int, arm)
            totals[arm] = 45 + a - e + 2 * r + 4 * a * e - 2 * e * r + a * e * r
        self.assertEqual(grid.effects(totals), {"001": 2, "010": -1, "100": 1,
                                                "011": -2, "101": 0, "110": 4, "111": 1})
        del totals["010"]
        with self.assertRaisesRegex(hosted.Invalid, "missing accumulation"):
            grid.effects(totals)

    def test_grid_control_checks_products_and_eos_independently_of_grades(self):
        rows = [dict(a=a, b=b, offset=d, history=hosted.digest(text), length=2,
                     target_lp=-.1, top_lp=-.1, first_correct=True,
                     **native_answers.grade(a, b, d, str(a * b), True)) for a, b, d, text in projections.questions()]
        self.assertEqual(grid.verify(rows, rows)["right"], 72)
        self.assertEqual(grid.scores(rows, rows)["first"], 72)
        invalid = rows.copy()
        invalid[6] = dict(rows[6], answer=hosted.digest("1599"))
        with self.assertRaisesRegex(hosted.Invalid, "case 6: grade"):
            grid.verify(invalid, rows)
        invalid[6] = dict(rows[6], stopped=False)
        with self.assertRaisesRegex(hosted.Invalid, "case 6: invalid completion"):
            grid.verify(invalid, rows)
        invalid[6] = dict(rows[6], target_lp=0)
        with self.assertRaisesRegex(hosted.Invalid, "case 6: invalid completion"):
            grid.verify(invalid, rows)

    def test_expert_packing_and_weighted_error_against_dense_sums(self):
        lut = expert_error.table()
        self.assertEqual(lut[0xF5], [3, -6])
        self.assertEqual(lut[0x29], [-.5, 1])

        def row(n, error):
            stats = {arm: dict(squared=error, maximum=3, changed=1)
                     for arm in ("whole", "00", "01", "10", "11")}
            stats["11"] = dict(squared=0, maximum=0, changed=0)
            return dict(width=n, stats=stats, energy=50)

        result = expert_error.summarize([row(3, 9), row(1, 0)])
        self.assertAlmostEqual(result["00"]["rms"], 1.5)
        self.assertAlmostEqual(result["00"]["relative"], .3)
        self.assertEqual(result["11"]["improved"], 1)
        self.assertEqual(result["11"]["changed"], 0)

    def test_rounding_audit_counts_outputs_before_taking_rms(self):
        def row(n, count, squared):
            error = dict(changed=count, squared=squared, maximum=2)
            return dict(width=n, whole=error, bf16=error, fp32=error)

        stats = projections.error_totals([row(1, 1, 4), row(3, 2, 0)])
        self.assertEqual(stats["bf16"], dict(elements=4, changed=3, rms=1, maximum=2))
        with self.assertRaisesRegex(hosted.Invalid, "empty projection"):
            projections.error_totals([])

    def test_rescored_tool_verdict_checks_the_required_token(self):
        choice = dict(token_ids=[50], logprobs=dict(content=[dict(logprob=-0.2)]))
        with tempfile.TemporaryDirectory() as d, patch("builtins.print"), \
                patch.object(controls.fidelity, "configuration", return_value={}), \
                patch.object(controls.fidelity, "live_post", return_value=None), \
                patch.object(controls.replay, "capture", return_value=choice):
            root = Path(d)
            collect.dump(root / "ced-4.json", dict(prompt_token_ids=[10, 20]))
            collect.dump(root / "targets", {"ced-4": dict(offset=0, expected=51, actual=50, lp=-0.2)})
            for winner in (50, 51):
                prediction = winner, {winner: -0.2, 101 - winner: -1.7}, 0
                with patch.object(controls, "predict", return_value=prediction):
                    code = controls.rescore(root / "targets", root, "profile", root / str(winner))
                    self.assertEqual(code, int(winner != 51))

    def test_later_text_cannot_change_a_prediction_or_score(self):
        def response(name, ids, reply, *, position):
            self.assertEqual(ids[:position], [10, 20, 30])
            self.assertEqual(ids[position], 40)
            return dict(top_id=40, target_lp=-0.3 if len(ids) == 1031 else -0.5)

        with tempfile.TemporaryDirectory() as d, patch("builtins.print"), \
                patch.object(projections.fidelity, "configuration", return_value={}), \
                patch.object(projections.fidelity, "live_post", return_value=lambda body: {}), \
                patch.object(projections.fidelity, "completion_score", side_effect=response):
            inputs = Path(d) / "inputs"
            collect.dump(inputs, {name: dict(prompt=[10, 20, 30], winner=40)
                                  for name, _ in hosted.CASES[:4]})
            with patch.dict(sys.modules, rsi_score=scoring), \
                    patch.object(scoring, "predict", return_value=(40, {40: -0.5}, None)):
                out = Path(d) / "results"
                self.assertEqual(projections.suffix(inputs, "profile", out), 1)
                self.assertEqual(len(collect.read(out)["items"]["plain"]["lengths"]), 6)

    def test_first_correct_digit_alone_does_not_pass_native_control(self):
        class Token(int):
            def item(self):
                return int(self)

        class Prompt:
            def size(self, axis):
                return 19

            def new_tensor(self, ids):
                return ids

        class Tokenizer:
            eos_token_id = 99
            decode = staticmethod(lambda ids: "".join(map(str, ids)))

        for suffix, correct in [([7, 99], True), ([9, 99], False), ([7, 8, 9], False)]:
            it = iter(suffix)
            positions = []

            def net(ids, start_pos):
                positions.append(start_pos)
                return Token(next(it)), None, None

            result = native.completion(net, Prompt(), Token(151), Tokenizer())
            self.assertEqual(result["correct"], correct)
            self.assertEqual(positions, list(range(19, 19 + len(suffix))))

    def test_greedy_collector_is_off_peak_bounded_and_never_resamples(self):
        layout, items, ceiling = greedy.register()
        self.assertEqual(len(items) * len(greedy.PASSES), 12)
        self.assertEqual(ceiling * len(greedy.PASSES), 12400128)
        self.assertEqual(layout["cases"]["32768"]["prompt_tokens"], 32640)
        sent = []

        def post(data):
            sent.append(data)
            raise hosted.Invalid("HTTP 402")

        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            with patch.object(greedy, "off_peak", return_value=False):
                with self.assertRaisesRegex(hosted.Invalid, "off-peak"):
                    greedy.collect(folder / "peak", post)
            self.assertFalse(sent)
            with patch.object(greedy, "off_peak", return_value=True):
                with self.assertRaisesRegex(hosted.Invalid, "first 32768: HTTP 402"):
                    greedy.collect(folder / "one", post)
                with self.assertRaises(FileExistsError):
                    greedy.collect(folder / "one", post)
            self.assertEqual(len(sent), 1)
            self.assertEqual(sent[0]["messages"], [{"role": "user", "content": items[0][2]}])
            self.assertEqual(sent[0]["temperature"], 0)
            self.assertEqual(sent[0]["thinking"], {"type": "disabled"})
            self.assertFalse(sent[0]["logprobs"])
            self.assertNotIn("top_logprobs", sent[0])
            self.assertFalse((folder / "one/manifest.json").exists())

    def test_same_grade_can_hide_two_different_wrong_lines(self):
        item = dict(prompt_tokens=32640, sha256="input", count=6486)
        lines = [register.entry(i) for i in register.lookup(item["count"])[:25]]
        self.assertEqual(lines[0], "R003243=C")

        def measured(letter, hits=32384):
            answer = "\n".join([lines[0][:-1] + letter] + lines[1:])
            reply = dict(model=hosted.REMOTE, system_fingerprint="same",
                         choices=[dict(message=dict(content=answer), finish_reason="length")],
                         usage=dict(prompt_tokens=32640, completion_tokens=128, total_tokens=32768,
                                    prompt_cache_hit_tokens=hits, prompt_cache_miss_tokens=256))
            return greedy.extract("32768", item, reply)

        a = measured("A")
        self.assertEqual(greedy.estimate(a), 212352)
        self.assertEqual(greedy.compare([a, measured("D")]),
                         dict(same=False, changed=[0], grade_changes=[], same_backend_id=True))
        self.assertEqual(greedy.compare([a, measured("C")])["grade_changes"], [0])
        with self.assertRaisesRegex(hosted.Invalid, "hits"):
            measured("A", 32768)

    def test_first_decision_scores_the_same_prefix_even_if_the_draw_differs(self):
        rows = [dict(bytes=list(x)) for x in (b"R", b"003", b"243", b"=D")]
        rows[-1]["top_logprobs"] = [dict(bytes=list(token), logprob=math.log(p))
                                    for token, p in ((b"=C", .6), (b"=D", .3))]
        reply = dict(choices=[dict(logprobs=dict(content=rows))])
        scores = first_letter.decision(reply, "R003243=C")
        self.assertGreater(scores["=C"], scores["=D"])
        rows[1]["bytes"] = list(b"023")
        with self.assertRaisesRegex(hosted.Invalid, "boundaries"):
            first_letter.decision(reply, "R003243=C")
        rows[1]["bytes"] = list(b"003")
        rows[-1]["top_logprobs"][0]["logprob"] = -9999
        with self.assertRaisesRegex(hosted.Invalid, "censored"):
            first_letter.decision(reply, "R003243=C")

    def test_register_limits_and_off_peak_budget(self):
        layout, items, ceiling = collect.plan(PROBES / "rsi_register_layout.json")
        self.assertEqual(ceiling, 6200064)
        self.assertLess(ceiling, 2 * collect.REGISTER_LIMIT)
        self.assertEqual([x[1] for x in items], list(register.LENGTHS))
        self.assertEqual(layout["cases"]["1048576"]["prompt_tokens"], 1048448)
        for (_, _, small), (_, _, big) in zip(items, items[1:]):
            self.assertTrue(big.startswith(small.split("Margin:")[0]))
        now = collect.datetime.datetime(2026, 12, 14, tzinfo=collect.datetime.timezone.utc)
        self.assertFalse(collect.off_peak(now.replace(hour=1)))
        self.assertFalse(collect.off_peak(now.replace(hour=9)))
        self.assertTrue(collect.off_peak(now.replace(hour=12)))
        self.assertTrue(collect.off_peak(now.replace(day=12, hour=1)))

    def test_maximum_scores_final_token_without_overflowing_the_profile(self):
        ids = [8, 24, 35, 36, 37]

        def post(data):
            self.assertEqual(len(data["prompt"]) + data["max_tokens"], len(ids))
            self.assertEqual(data["logprob_token_ids"], [37])
            self.assertEqual(data["prompt_logprobs"], 0)
            rows = [None] + [{str(t): dict(logprob=-t)} for t in (24, 35, 36)]
            choice = dict(prompt_token_ids=data["prompt"], prompt_logprobs=rows,
                          finish_reason="length", logprobs=dict(top_logprobs=[{"token_id:37": -37}]))
            return dict(model=hosted.LOCAL, choices=[choice],
                        usage=dict(prompt_tokens=4, completion_tokens=1))

        self.assertEqual(long_run.suffix("test", ids, 2, post), [-35, -36, -37])

        def missing(data):
            d = post(data)
            d["choices"][0]["logprobs"]["top_logprobs"][0].clear()
            return d

        with self.assertRaisesRegex(hosted.Invalid, "missing final score"):
            long_run.suffix("test", ids, 2, missing)

    def test_register_grades_known_answers_independently_of_sampler(self):
        first = [register.entry(i) for i in register.lookup(5000)[:25]]
        self.assertEqual(long_run.grade(5000, "\n".join(first))["correct"], 25)
        first[0] = "incorrect"
        grade = long_run.grade(5000, "\n".join(first[:22]))
        self.assertFalse(grade["middle"])
        self.assertTrue(grade["early"] and grade["late"])
        self.assertEqual(grade["missed"], [0, 22, 23, 24])

    def test_chat_identity_and_score_positions(self):
        prefix = cases.CHAT_PREFIX + [25] + cases.CHAT_SUFFIX
        digest = hosted.digest(",".join(map(str, prefix)))

        def chat(data):
            return dict(model=hosted.LOCAL, prompt_token_ids=prefix,
                        usage=dict(prompt_tokens=len(prefix)))

        ids = scoring.query("test", "7", 5, digest, [35, 36], chat)
        with self.assertRaisesRegex(hosted.Invalid, "template"):
            scoring.query("test", "7", 5, "invalid", [35], chat)

        def post(data):
            self.assertEqual(data["prompt"], ids)
            self.assertFalse(data["add_special_tokens"])
            self.assertEqual(data["max_tokens"], 1)
            rows = [None] * 5 + [{str(t): dict(rank=3, logprob=-t),
                                  "4": dict(rank=1, logprob=-.1),
                                  "5": dict(rank=2, logprob=-.3)} for t in (35, 36)]
            return dict(model=hosted.LOCAL, usage=dict(prompt_tokens=7),
                        choices=[dict(prompt_token_ids=ids, finish_reason="length", prompt_logprobs=rows)])

        result = scoring.score("test", ids, 5, post)
        self.assertEqual([x["target_lp"] for x in result], [-35, -36])


if __name__ == "__main__":
    unittest.main()
