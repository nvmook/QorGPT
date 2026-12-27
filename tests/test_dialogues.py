import importlib.util
import random
import tempfile
import unittest
from unittest.mock import patch

from qorgpt import dataset as ds
from qorgpt.dialogues import oasst_dialogues
from qorgpt.probes import calculator_structure, reserved_question
from qorgpt.utils import load_config

HAS_TORCH = importlib.util.find_spec("torch") is not None


class DialoguesTest(unittest.TestCase):
    def test_reviewed_path_not_siblings(self):
        def row(key, parent, role, **kw):
            return dict(dict(message_id=key, parent_id=parent, text=key, lang="ru",
                             role=role, rank=None, deleted=False, review_result=True,
                             synthetic=False, labels={"name": ["quality"], "value": [0.8]}), **kw)
        data = [row("q", None, "prompter"), row("a", "q", "assistant", rank=0),
                row("wrong", "q", "assistant", rank=1), row("follow", "a", "prompter"),
                row("reply", "follow", "assistant", labels=[dict(name="quality", value=0.8)]),
                row("missing", "unknown", "assistant"), row("low", None, "prompter", review_result=False),
                row("deleted", None, "prompter", deleted=True), row("orphan", "deleted", "assistant"),
                row("generated", None, "prompter", synthetic=True), row("other", None, "prompter", lang="en")]
        result, = oasst_dialogues(reversed(data))
        self.assertEqual([m["content"] for m in ds.to_messages(result)], ["q", "a", "follow", "reply"])

    def test_filter_and_truncate_at_turn_boundary(self):
        class Tokenizer:
            def chat_example(self, messages):
                n = len(messages) * 2
                return [1] * n, [-100, 2] * (n // 2)

        cfg = load_config(smoke=True)
        cfg["model"]["max_seq_len"] = 4
        data = cfg["sft"]["data"]
        data.update(sources=[dict(name="remote", path="test", lang="ru"),
                             dict(name="mini", local="examples", lang="mixed")],
                    val_fraction=1.0, system_prob=0, balance_languages=False)
        long = {"messages": [dict(role=role, content=text) for role, text in
                             zip(["user", "assistant"] * 2, ["a", "b", "c", "d"])]}
        local = [dict(instruction=str(i), output="тот же ответ") for i in range(5)]
        local.append(dict(instruction="привет, как дела? напиши калькулятор на python", output="test"))
        local.append(dict(instruction="python", output="```python\nif :\n```"))
        with tempfile.TemporaryDirectory() as folder, patch.object(
                ds, "iter_rows", return_value=iter([long])), patch.object(ds, "iter_local", return_value=local):
            summary = ds.prepare_sft(cfg, Tokenizer(), folder)
            self.assertEqual(summary["examples"], {"train": 2, "val": 1})
            self.assertEqual(summary["sources"]["mini"]["reserved"], 1)
            self.assertEqual(summary["sources"]["mini"]["repeated_answer"], 3)
            self.assertEqual(summary["sources"]["mini"]["invalid_python"], 1)
            self.assertEqual(ds.SftData(folder, "val").len.tolist(), [4])
            self.assertEqual(ds.prepare_sft(cfg, Tokenizer(), folder), summary)

    def test_salutations_do_not_replace_the_request_or_answer(self):
        openings = []
        rng = random.Random(7)
        src = dict(lang="ru", format="oasst")
        source = ds.to_messages(dict(instruction="Добрый день! Помогите разобраться.", output="Чем помочь?"))
        self.assertIsNone(ds.with_salutation(source, src, openings, rng, 1))
        self.assertEqual(openings, ["Добрый день!"])
        task = ds.to_messages(dict(instruction="Объясни разницу между списком и строкой.", output="Ответ"))
        history = [dict(role="system", content="Инструкция"), *task]
        variant = ds.with_salutation(history, src, openings, rng, 1)
        self.assertEqual(variant[0], history[0])
        self.assertEqual(variant[1]["content"], "Добрый день! " + task[0]["content"])
        self.assertEqual(variant[2:], history[2:])
        self.assertIsNone(ds.with_salutation(history, src, openings, rng, 0))

    def test_static_check_does_not_accept_hello_world(self):
        self.assertFalse(calculator_structure('Привет!\n```python\nprint("Hello, world!")\n```\nВыведет 0, 1 и 2.'))
        self.assertFalse(calculator_structure('print("+ - * /")'))
        self.assertTrue(calculator_structure('def ops(a,b): return a+b, a-b, a*b, a/b'))
        self.assertTrue(reserved_question("Назови три фрукта через запятую."))
        self.assertFalse(reserved_question("Что такое фруктоза?"))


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
