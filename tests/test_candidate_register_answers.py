"""Check register answers from retained text and generated token IDs."""
import importlib
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

PROBES = Path(__file__).resolve().parents[1] / "experiments/2026-12-12-c82-fidelity"
with patch.object(sys, "path", [str(PROBES), *sys.path]), patch.dict(sys.modules):
    answers = importlib.import_module("rsi_answers")


class RegisterAnswers(unittest.TestCase):
    def test_validate_visible_bytes_without_logprobs(self):
        item = dict(count=6400, sha256="test", prompt_tokens=2,
                    ids_sha256=answers.digest("7,9"))
        text = answers.entry(3200)
        choice = dict(token_ids=[3, 5], finish_reason="length", message=dict(content=text))
        reply = dict(model=answers.LOCAL, prompt_token_ids=[7, 9], choices=[choice],
                     usage=dict(prompt_tokens=2, completion_tokens=2))
        row = answers.extract(item, reply)
        self.assertEqual(row["grade"]["correct"], 1)
        table = {3: text[:3].encode(), 5: text[3:].encode()}
        answers.verify(row, item, table)
        with self.assertRaises(answers.Invalid):
            answers.verify(dict(row, token_ids=[5, 3]), item, table)
        with self.assertRaises(answers.Invalid):
            answers.extract(item, dict(reply, prompt_token_ids=[9, 7]))
        with self.assertRaises(answers.Invalid):
            answers.extract(item, dict(reply, choices=[dict(choice, token_ids=[3])]))

    def test_only_complete_correct_records_count(self):
        expected = [answers.entry(i) for i in answers.lookup(6400)[:25]]
        partial = "\n".join(expected)[:-1]
        cases = list(answers.rows(6400, [partial, "\n".join(expected + ["extra"])]))
        self.assertEqual(len(cases), 25)
        self.assertEqual([sum(row["expected"] == row["actual"][i] for row in cases)
                          for i in range(2)], [24, 25])


if __name__ == "__main__":
    unittest.main()
