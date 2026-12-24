import tempfile, unittest
from pathlib import Path
from unittest import mock

import numpy as np

from qorgpt import dataset as ds
from qorgpt.utils import load_config


class FakeTok:
    bos_id, eos_id = 1, 2

    def encode(self, text):
        return [10] * (len(text) // 10)


class DataTest(unittest.TestCase):
    def test_formats(self):
        a = ds.to_messages({"instruction": "q", "input": "<noinput>", "output": "a"})
        self.assertEqual([m["content"] for m in a], ["q", "a"])
        b = ds.to_messages({"messages": [{"role": "user", "content": "q"}, {"role": "bot", "content": "a"}]})
        self.assertEqual(b[1]["role"], "assistant")
        self.assertIsNone(ds.to_messages({"messages": [{"role": "user", "content": "q"}]}))
        self.assertIsNone(ds.to_messages({"instruction": "q", "output": "a", "label": "bad"}))

    def test_token_share_dedup_resume(self):
        cfg = load_config(smoke=False)
        cfg["pretraining"]["data"].update(train_tokens=10000, shard_tokens=2000,
                                          val_fraction=0.05, min_chars=20)

        def rows(path, *a, **k):
            step = 3 if "wiki" in path else 1
            for i in range(5000):
                yield {"text": f"{path} {i // 2} " + "x" * (500 * step)}  # каждая строка дважды

        with tempfile.TemporaryDirectory() as d, mock.patch.object(ds, "iter_rows", rows), \
                mock.patch.object(ds, "log", lambda *a: None):
            s = ds.prepare_pretrain(cfg, FakeTok(), d)
            self.assertEqual(s["train_tokens"], 10000)
            self.assertEqual(s["sources"]["fineweb"]["tokens"], 6000)
            self.assertEqual(s["sources"]["wiki_ru"]["tokens"], 4000)
            size = sum(f.stat().st_size for f in Path(d).glob("train_*.bin")) // 2
            self.assertEqual(size, 10000)
            hashes = np.concatenate([np.load(f) for f in Path(d).glob("*.hashes.npy")])
            self.assertEqual(len(hashes), len(set(hashes.tolist())))
            self.assertEqual(ds.prepare_pretrain(cfg, FakeTok(), d)["train_tokens"], 10000)

    def test_exhausted_source_is_an_error(self):
        cfg = load_config(smoke=False)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(ds, "iter_rows", lambda *a, **k: iter([])):
            with self.assertRaises(ds.DatasetUnavailable):
                ds.prepare_pretrain(cfg, FakeTok(), d)

    def test_sft_batches(self):
        with tempfile.TemporaryDirectory() as d:
            lens = np.arange(5, 25)
            np.save(Path(d) / "train_ids.npy", np.zeros(lens.sum(), np.uint16))
            np.save(Path(d) / "train_labels.npy", np.ones(lens.sum(), np.int32))
            np.save(Path(d) / "train_len.npy", lens)
            x = ds.SftData(d, "train")
            steps = [x.step_indices(s, 4, 7) for s in range(5)]
            self.assertEqual(sorted(sum(steps, [])), list(range(20)))
            self.assertEqual(ds.SftData(d, "train").step_indices(3, 4, 7), steps[3])  # resume
