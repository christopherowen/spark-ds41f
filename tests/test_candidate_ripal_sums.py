"""Offline regression and scope checks for TP4 release-only arithmetic sweeps."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
EXP = Path("experiments/2026-12-12-c82-fidelity")
BASE = Path("experiments/2026-10-26-spark-ds41f-candidate/candidate-82")
sys.path[:0] = [str(ROOT), str(ROOT / EXP)]
from spark_ds41f.config import read_cluster
import ripal_sums
import ripal_stable
import ripal_prefix
import ripal_lanes as lanes
import spark_tp4_sums as probe


class Sums(unittest.TestCase):
    def test_grid_refuses_duplicate_arms(self):
        with self.assertRaises(lanes.fidelity.InvalidProbe):
            ripal_sums.grid(ROOT, ["000a"] * 8)

    def test_grid_reads_the_archive(self):
        import tempfile
        with tempfile.TemporaryDirectory() as path:
            with self.assertRaisesRegex(FileNotFoundError, "000a-products.json"):
                ripal_sums.grid(Path(path), [f"{i:03b}a" for i in range(8)])

    def test_all_minimum_alignments(self):
        # Either copy can be dropped, so neither source position is a forced miss.
        self.assertEqual(ripal_stable.possibilities(["a", "a"], ["a"]),
                         [{"a", None}, {"a", None}])
        self.assertEqual(ripal_stable.stable(["a", "a"], [["a"], ["a"]])["unavoidable"], [])
        self.assertEqual(ripal_stable.stable(["a", "b", "c"], [["a", "x", "c"], ["a", "z", "c"]]),
                         dict(unavoidable=[1], same_substitution=[], always_deleted=[]))

    def test_stable_replacements_and_omissions(self):
        self.assertEqual(ripal_stable.stable(["a", "b", "c"], [["x", "b"], ["x", "b"]]),
                         dict(unavoidable=[0, 2], same_substitution=[0], always_deleted=[2]))
        self.assertEqual(ripal_stable.stable(["a"], [["a", "b"], ["a", "c"]])["unavoidable"], [])

    def test_prefix_withholds_word_and_suffix(self):
        encode = lambda x: [ord(c) for c in x]
        before, target = ripal_prefix.span(["old", "new", "after"], 1, encode)
        self.assertEqual(before, encode("old"))
        self.assertEqual(target, encode(" new"))
        with self.assertRaises(lanes.fidelity.InvalidProbe):
            ripal_prefix.span(["old", "new", "after"], 1, lambda x: [len(x)])

    def test_partial_word_is_not_correct(self):
        def post(body):
            self.assertEqual(body["prompt"], [1, 2])
            self.assertEqual(body["temperature"], 0)
            return dict(model=body["model"], choices=[dict(token_ids=[4, 5], text=" abcd ",
                        prompt_token_ids=[1, 2])], usage=dict(prompt_tokens=2, completion_tokens=2))
        result = ripal_prefix.probe(post, [1, 2], dict(word="abc", wanted=[4], cap=2,
                                                      continuation=[4, 5]))
        self.assertTrue(result["token_match"] and result["repeated"])
        self.assertFalse(result["correct"])

    def test_isolation(self):
        ordinary = read_cluster(str(BASE / "tp4.json"))
        for i in range(8):
            arm = f"{i:03b}"
            cfg = read_cluster(str(EXP / f"tp4-sums-{arm}.json"))
            self.assertEqual(cfg["environment"].pop("SPARK_DS41F_RIPAL_SUMS"), arm)
            mounts = cfg["container"]["mounts"]
            hooks = [row for row in mounts if row[1].endswith((".py", ".pth"))]
            self.assertEqual(len(hooks), 3)
            for row in hooks:
                src, dst, mode = row
                self.assertEqual(mode, "ro")
                self.assertEqual(src, "{checkout}/" + str(EXP / Path(dst).name))
                self.assertTrue((ROOT / EXP / Path(dst).name).is_file())
                mounts.remove(row)
            for key in ("container", "environment", "serve_args", "model"):
                self.assertEqual(cfg[key], ordinary[key], (arm, key))

    def test_reject_unknown_factors(self):
        for value in ("", "1111", "011 ", "0x0", "11"):
            with self.assertRaises(RuntimeError):
                probe.install(value)

    def test_changes_keep_kwargs(self):
        old = (object(), (128,), {"out_dtype": "bfloat16", "num_stages": 4})
        new = probe.fp32(old)
        self.assertEqual(new[:2], old[:2])
        self.assertEqual(old[-1]["out_dtype"], "bfloat16")
        self.assertEqual(new[-1], {"out_dtype": "float32", "num_stages": 4})

    def test_draft_isolated_even_at_the_same_shared_width(self):
        from types import SimpleNamespace
        class Layer:
            def __init__(self, experts, topk):
                self.n_routed_experts = experts
                self.n_activated_experts = topk
                self.shared_experts = SimpleNamespace(down_proj=SimpleNamespace())
        probe.mark_shared(SimpleNamespace(DeepseekV4MoE=Layer))
        self.assertTrue(Layer(384, 6).shared_experts.down_proj._sum_probe)
        self.assertFalse(hasattr(Layer(128, 3).shared_experts.down_proj, "_sum_probe"))
        with self.assertRaises(RuntimeError):
            Layer(384, 3)

        class Draft:
            num_experts = 128
            topk = 3

            def kernels(self):
                return {"down": "draft"}

            def run_routed(self, x):
                return x

        probe.routed_projection(Draft, None)
        self.assertEqual(Draft().kernels(), {"down": "draft"})
        self.assertEqual(Draft().run_routed("intact"), "intact")

    def test_all_four_rules_and_word_boundaries(self):
        for rule, expected in zip(lanes.RULES, ("Ln b", "lANe B", "anELay bay", "EnaL b"), strict=True):
            self.assertEqual(lanes.transform("LanE b", rule), expected)

    def test_changed_lane_cannot_score(self):
        rows = {str(i): dict(prompt=str(i), rule="invert_case", level=1,
                             output="one", correct=i == 0) for i in range(48)}
        other = dict(rows)
        other["1"] = dict(other["1"], correct=True, output="two")
        self.assertEqual(lanes.compare(rows, other), dict(fixed=["1"], lost=[], changed=1))
        other["1"]["prompt"] = "0"
        with self.assertRaises(lanes.fidelity.InvalidProbe):
            lanes.compare(rows, other)

    def test_uppercase_diagnostic_never_overrides_the_grade(self):
        fixture = {"submit_key": "test", "target": {"id": 13, "revision": 1, "payload": "Ab cD"},
                   "transformation": "invert_case"}
        args = dict(key="test", id=13, revision=1, text="AB Cd")
        fn = dict(name="submit_result", arguments=json.dumps(args))
        choice = dict(finish_reason="tool_calls", message={"tool_calls": [{"function": fn}]})
        row = lanes.grade(choice, fixture)
        self.assertEqual(row, dict(correct=False, edits=1, folded_exact=True, folded_edits=0))
        data = {f"c1-l1-t{i}": row for i in range(1, 17)}
        data.update({str(i): row for i in range(32)})
        self.assertEqual(lanes.outside_screen(data),
                         dict(count=41, exact=0, edits=41, invalid=[], folded_exact=41, folded_edits=0))
        data.pop("c1-l1-t4")
        with self.assertRaises(lanes.fidelity.InvalidProbe):
            lanes.outside_screen(data)

    def test_shared_failures_separate_identical_and_different_answers(self):
        wrong = dict(correct=False, answer="a")
        other = dict(correct=False, answer="b")
        right = dict(correct=True, answer="c")
        records = [[right, wrong, wrong, right], [wrong, wrong, other, right]]
        self.assertEqual(ripal_sums.shared_errors(records),
                         dict(missed_by_all=[1, 2], same_wrong_answer=[1]))
        with self.assertRaises(ValueError):
            ripal_sums.shared_errors([records[0], records[1][:-1]])

    def test_strict_call(self):
        fixture = {"submit_key": "test", "target": {"id": 13, "revision": 1, "payload": "turn"},
                   "transformation": "reverse_words"}
        def call(**kw):
            args = dict(key="test", id=13, revision=1, text="nrut")
            args.update(kw)
            f = dict(name="submit_result", arguments=json.dumps(args))
            return ripal_sums.grade(dict(finish_reason="tool_calls",
                                         message={"tool_calls": [{"function": f}]}), fixture)
        self.assertTrue(call()["correct"])
        for args in (dict(revision=True), dict(extra=0), dict(key="other"), dict(text="trn")):
            self.assertFalse(call(**args)["correct"])

    def test_tradeoff(self):
        def row(before, after):
            return dict(before=dict(correct=before), after=dict(correct=after, edits=int(not after)),
                        first_difference=0 if before != after else None, identical_scores=False)
        summary = ripal_sums.summarize({"ced-9": row(True, False), "ced-13": row(False, True),
                                       "ced-1": row(True, True)})
        self.assertEqual(summary["passed"], ["13", "1"])
        self.assertEqual(summary["fixed"], ["13"])
        self.assertEqual(summary["broken"], ["9"])
        self.assertEqual(summary["changed_ids"], ["9", "13"])
        self.assertEqual(summary["changed_scores"], ["9", "13", "1"])


if __name__ == "__main__":
    unittest.main()
