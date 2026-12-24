import os, unittest
from unittest import mock

from qorgpt import benchmarks as b
from qorgpt.utils import model_id


class Tok:
    bos_id = 1

    def encode(self, s):
        return [ord(c) for c in s]


class ReleaseTest(unittest.TestCase):
    def test_model_id(self):
        with mock.patch.dict(os.environ, {"QORGPT_MODEL_NAME": "Sol", "QORGPT_MODEL_VERSION": "1.1"}):
            self.assertEqual(model_id(), "sol-1.1")
        with mock.patch.dict(os.environ, {"QORGPT_MODEL_VERSION": "1; rm"}):
            with self.assertRaises(ValueError):
                model_id()

    def test_encode_pair(self):
        ids, cont = b.encode_pair(Tok(), "abc", " de", 100)
        self.assertEqual(len(cont), 3)
        self.assertEqual(ids[1:] + cont[-1:], Tok().encode("abc de"))
        ids, cont = b.encode_pair(Tok(), "a" * 50, "bb", 10)
        self.assertEqual((len(ids), len(cont)), (10, 2))

    def test_table(self):
        raw = {t: {f"{m},none": 0.5, f"{m}_stderr,none": 0.01} for t, (m, _) in b.TASKS.items()}
        text = b.markdown_table({"tasks": b.parse_results(raw), "limit": None})
        self.assertIn("| piqa | acc_norm | 50.00% | ±1.00% | ~50% |", text)
        self.assertIn("Не измерены", b.markdown_table({"error": "x"}))
