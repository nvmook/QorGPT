import importlib.util
import tempfile
import unittest
from unittest.mock import patch

from qorgpt import dataset as ds
from qorgpt.dialogues import turn_examples
from qorgpt.utils import load_config

HAS_TORCH = importlib.util.find_spec("torch") is not None


class DialoguesTest(unittest.TestCase):
    def test_paired_conversations(self):
        rows = list(turn_examples(1337))
        self.assertEqual(rows, list(turn_examples(1337)))
        self.assertGreater(len(rows), 1000)
        for i in range(0, len(rows), 5):
            follow, contrast, switch, reverse, memory = rows[i:i + 5]
            a, b, c, d = [ds.to_messages(r) for r in (follow, switch, reverse, memory)]
            alt = ds.to_messages(contrast)
            self.assertEqual(a[::2], alt[::2])
            self.assertNotEqual(a[1], alt[1])
            if "Сколько" not in a[2]["content"]:
                self.assertNotEqual(a[3], alt[3])
            self.assertEqual(a[:2], b[:2])
            self.assertNotEqual(a[2], b[2])
            self.assertEqual(b[2:] + b[:2], c)
            items = d[0]["content"].removeprefix("Запомни эти слова: ").rstrip(".").split(", ")
            self.assertIn(d[3]["content"], items)
            question = a[0]["content"].lower().rstrip(".")
            self.assertNotEqual(question, "перечисли три фрукта через запятую")
            words = a[1]["content"].replace(",", "").split()
            self.assertEqual(len(words), len(set(words)))
            self.assertEqual(len(words), {"два": 2, "три": 3, "четыре": 4,
                                          "2": 2, "3": 3, "4": 4}[question.split()[1]])

    def test_practice_only_in_new_training_data(self):
        class Tokenizer:
            def chat_example(self, messages):
                token = 9 if messages[-1]["content"] == "validation" else 7
                return [1, token], [-100, token]

        cfg = load_config(smoke=True)
        data = cfg["sft"]["data"]
        data.update(sources=[dict(name="test", path="test", lang="ru", max_examples=1)],
                    val_fraction=1.0, max_examples_override=8, balance_languages=False,
                    turn_practice_repeats=2)
        with tempfile.TemporaryDirectory() as folder, patch.object(
                ds, "iter_rows", return_value=iter([dict(instruction="q", output="validation")])):
            summary = ds.prepare_sft(cfg, Tokenizer(), folder)
            self.assertEqual(summary["examples"], {"train": 16, "val": 1})
            self.assertEqual(ds.SftData(folder, "val").labels.tolist(), [-100, 9])
            data["turn_practice_repeats"] = 0
            self.assertEqual(ds.prepare_sft(cfg, Tokenizer(), folder), summary)


@unittest.skipUnless(HAS_TORCH, "нет torch")
class ChatTest(unittest.TestCase):
    def test_format_and_topic_switch(self):
        from qorgpt import evaluation as ev
        self.assertTrue(ev.three_fruits("Яблоко, груша, банан."))
        for bad in ["яблоко, яблоки, груша", "1. яблоко, 2. груша, 3. банан",
                    "соль, перец, яблоко", "груша, манго", "яблоко, груша, манго, банан"]:
            self.assertFalse(ev.three_fruits(bad))
        first = {"prompt": "фрукты", "answer": "Овощное рагу"}
        with patch.object(ev, "chat_probe", side_effect=[
                {"answer": "Яблоки хорошо растут."}, {"answer": "туман"}, {"answer": "туман"}]) as probe:
            rows = list(ev.follow_up_probes(None, None, first))
        self.assertEqual(probe.call_args_list[0].args[-1][-1]["content"], first["answer"])
        self.assertEqual([r["auto_check_passed"] for r in rows], [False, True, False])

    def test_penalty_applies_to_reply_only(self):
        import torch
        from qorgpt.generation import generate

        class Model(torch.nn.Module):
            cfg = {"max_seq_len": 16}

            def __init__(self):
                super().__init__()
                self.logits = torch.nn.Parameter(torch.tensor([[[0., 10., 9.5]]]))

            def forward(self, *args, **kwargs):
                return self.logits, None

        # Token 1 can be copied from the question. After that it is penalized.
        self.assertEqual(generate(Model(), [1], max_new_tokens=2, temperature=0), [1, 2])
