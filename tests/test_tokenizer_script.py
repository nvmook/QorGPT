import os, runpy, tempfile, unittest
from unittest import mock

from qorgpt import dataset as ds
from qorgpt.utils import ROOT


class FakeTok:
    vocab_size = 2048

    def __init__(self, *a, **k):
        pass

    def encode(self, s):
        return list(s.encode())

    def decode(self, ids):
        return bytes(ids).decode()


class TokenizerScriptTest(unittest.TestCase):
    def test_local_sources_do_not_hit_hugging_face(self):
        seen = {}

        def rows(path, *a, **k):
            assert path != "local", "локальный источник ушёл на Hugging Face"
            for i in range(3):
                yield {"text": "word " * 60 + str(i), "instruction": f"q{i}", "output": f"a{i}"}

        def fake_train(corpus, out_dir, *a, **k):
            seen["corpus"] = open(corpus, encoding="utf-8").read()

        with tempfile.TemporaryDirectory() as d, mock.patch.dict(
                os.environ, {"QORGPT_WORK": d, "QORGPT_SMOKE": "1"}), \
                mock.patch.object(ds, "iter_rows", rows), \
                mock.patch("qorgpt.tokenizer.train_tokenizer", fake_train), \
                mock.patch("qorgpt.tokenizer.Tokenizer", FakeTok), \
                mock.patch("sys.argv", ["t"]):
            runpy.run_path(str(ROOT / "scripts" / "train_tokenizer.py"), run_name="__main__")
        self.assertIn("kondr", seen["corpus"])  # текст мини-датасета попал в корпус
