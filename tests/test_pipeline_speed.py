"""Regression checks for ordered batching, resume and delayed loss reporting."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from qorgpt import dataset as ds
from qorgpt.tokenizer import normalize


class Tokenizer:
    bos_id, eos_id = 1, 2

    def encode(self, text):
        return [int(text.split()[-1]) + 3]

    def encode_batch(self, texts):
        return [self.encode(t) for t in texts]


class PipelineTest(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(normalize("и\u0306\x00\r\n\t\x7f\x9f\ud800"), "й\n\t")

    def test_bpe_read_ahead_and_cross_source_dedup(self):
        # The first source reaches its quota before consuming its encoded batch.
        sources = [dict(name=p, path=p, share=0.5, field="text") for p in ("a", "b")]
        cfg = {"pretraining": {"data": dict(train_tokens=12, shard_tokens=3,
                sources=sources, min_chars=1, max_chars=500, val_fraction=0)}}

        def rows(path, config, skip):
            values = [1, 1, 2, 3, 4] if path == "a" else [2, 3, 4]
            return iter({"text": f"doc {n}"} for n in values[skip:])

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(ds, "iter_rows", rows):
            summary = ds.prepare_pretrain(cfg, Tokenizer(), folder)
            self.assertEqual(summary["sources"]["a"]["rows"], 3)
            files = sorted(Path(folder).glob("train_*.bin"))
            self.assertEqual([np.fromfile(f, np.uint16).tolist() for f in files],
                             [[1, n, 2] for n in (4, 5, 6, 7)])

    def test_interrupted_batch_resume(self):
        src = dict(name="test", field="text", path="test", share=1)
        cfg = {"pretraining": {"data": dict(train_tokens=450, shard_tokens=30,
                sources=[src], min_chars=1, max_chars=100, val_fraction=0)}}
        skips = []

        def rows(path, config, skip):
            skips.append(skip)
            for i in range(skip, 160):
                if i == 130 and len(skips) == 1:
                    raise ConnectionError
                yield {"text": f"doc {i}"}

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(ds, "iter_rows", rows):
            with self.assertRaises(ConnectionError):
                ds.prepare_pretrain(cfg, Tokenizer(), folder)
            ds.prepare_pretrain(cfg, Tokenizer(), folder)
            self.assertEqual(skips, [0, 120])
            files = sorted(Path(folder).glob("train_*.bin"))
            actual = np.concatenate([np.fromfile(f, np.uint16) for f in files])
            np.testing.assert_array_equal(actual[1::3], np.arange(3, 153))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "нет torch")
    def test_validation_weights_ignore_padding(self):
        import torch
        from qorgpt.training import validate

        model = torch.nn.Embedding(8, 8)
        x = torch.tensor([1, 2, 3, 4])
        y = torch.tensor([-100, 3, 4, 5])
        data = [(x, y), (x[:2], y[:2]), (x[:3], y[:3])]
        expected = torch.nn.functional.cross_entropy(
            model(torch.cat([a for a, _ in data])), torch.cat([b for _, b in data]))
        loss = validate(model, data, 2, 2, 0, 1, torch.device("cpu"), False)
        self.assertAlmostEqual(loss, expected.item(), places=5)
        self.assertTrue(model.training)
