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
        cfg["pretraining"]["data"]["sources"] = [
            {"name": "fineweb", "path": "HuggingFaceFW/fineweb-edu", "field": "text", "share": 0.45},
            {"name": "wiki_ru", "path": "wikimedia/wikipedia", "field": "text", "share": 0.30},
            {"name": "web_ru", "path": "HuggingFaceFW/fineweb-2", "field": "text", "share": 0.15},
            {"name": "python", "path": "Nan-Do/code-search-net-python", "field": "code", "share": 0.10}]

        def rows(path, *a, **k):
            step = 3 if "wiki" in path else 2 if "fineweb-2" in path else 1
            for i in range(5000):
                text = f"{path} {i // 2} " + "x" * (500 * step)  # каждая строка дважды
                yield {"text": text, "code": text}

        with tempfile.TemporaryDirectory() as d, mock.patch.object(ds, "iter_rows", rows), \
                mock.patch.object(ds, "log", lambda *a: None):
            s = ds.prepare_pretrain(cfg, FakeTok(), d)
            self.assertEqual(s["train_tokens"], 10000)
            self.assertEqual(s["sources"]["fineweb"]["tokens"], 4500)
            self.assertEqual(s["sources"]["wiki_ru"]["tokens"] + s["sources"]["web_ru"]["tokens"], 4500)
            self.assertEqual(s["sources"]["python"]["tokens"], 1000)
            size = sum(f.stat().st_size for f in Path(d).glob("train_*.bin")) // 2
            self.assertEqual(size, 10000)
            hashes = np.concatenate([np.load(f) for f in Path(d).glob("*.hashes.npy")])
            self.assertEqual(len(hashes), len(set(hashes.tolist())))
            self.assertEqual(ds.prepare_pretrain(cfg, FakeTok(), d)["train_tokens"], 10000)

    def test_real_pretraining_config(self):
        cfg = load_config(smoke=False)["pretraining"]["data"]
        quotas = dict(zip([s["name"] for s in cfg["sources"]], ds.token_quotas(cfg["train_tokens"], cfg["sources"])))
        self.assertEqual(sum(quotas.values()), 2_000_000_000)
        self.assertEqual(quotas["fineweb"], 500_000_000)
        self.assertEqual(quotas["web_ru"] + quotas["wiki_ru"], 550_000_000)
        self.assertEqual(quotas["code_csn"] + quotas["code_gh"], 250_000_000)
        self.assertEqual(quotas["math_web"], 250_000_000)
        self.assertEqual(sum(v for k, v in quotas.items() if k.startswith("edu_")), 200_000_000)
        self.assertEqual(quotas["chat_en"] + quotas["chat_ru"], 150_000_000)
        self.assertEqual(quotas["logic_en"] + quotas["logic_ru"], 100_000_000)
        for s in cfg["sources"]:
            self.assertTrue(s.get("field") or s.get("format") == "chat", s["name"])

    def test_chat_documents(self):
        src = {"format": "chat"}
        d = {"min_chars": 20, "max_chars": 20000}
        ok = {"conversation": [{"role": "user", "content": "Сколько будет 2+2?"},
                               {"role": "assistant", "content": "2+2 = 4."}]}
        self.assertEqual([m["role"] for m in ds.pretrain_doc(src, ok, d)], ["user", "assistant"])
        with_system = {"conversation": [{"role": "system", "content": "Ты — Claude."}] + ok["conversation"]}
        self.assertIsNone(ds.pretrain_doc(src, with_system, d))
        self.assertIsNone(ds.pretrain_doc(src, {**ok, "has_reasoning": True}, d))
        who = {"messages": [{"role": "user", "content": "кто ты?"},
                            {"role": "assistant", "content": "Я — ChatGPT от OpenAI."}]}
        self.assertIsNone(ds.pretrain_doc(src, who, d))
        self.assertIsNotNone(ds.pretrain_doc(src, {"query": "1+1?", "response": "Ответ: 2"}, d))
        self.assertIsNotNone(ds.pretrain_doc({**src, "topics": ["math"]}, {**ok, "topic": "math"}, d))
        self.assertIsNone(ds.pretrain_doc({**src, "topics": ["math"]}, {**ok, "topic": "cooking"}, d))
        self.assertIsNone(ds.pretrain_doc({**src, "skip_topics": ["math"]}, {**ok, "topic": "math"}, d))

        class Tok:
            bos_id, eos_id = 1, 2

            def chat_example(self, msgs):
                return [1, 9, 9], [-100] * 3

        ids = ds.encode_doc(Tok(), ds.pretrain_doc(src, ok, d))
        self.assertEqual((ids[0], ids[-1]), (1, 2))

    def test_exhausted_source_is_an_error(self):
        cfg = load_config(smoke=False)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(ds, "iter_rows", lambda *a, **k: iter([])):
            with self.assertRaises(ds.DatasetUnavailable):
                ds.prepare_pretrain(cfg, FakeTok(), d)

    def test_intro_input_goes_to_answer(self):
        m = ds.to_messages({"instruction": "q", "input": "Sure:", "output": "code"}, intro_input=True)
        self.assertEqual([x["content"] for x in m], ["q", "Sure:\ncode"])

    def test_language_balance(self):
        langs = ["en"] * 10 + ["ru"] * 3 + ["code"]
        targets = [100] * 10 + [50, 60, 70, 40]
        extra, info = ds.balance_indices(langs, targets, 1)
        self.assertTrue(all(langs[i] == "ru" for i in extra))  # английский не трогается
        self.assertEqual((info["after"]["en"], info["after"]["code"]), (1000, 40))
        self.assertTrue(1000 <= info["after"]["ru"] < 1070)

    def test_prepare_sft_balanced(self):
        class Tok:
            def chat_example(self, msgs):
                n = len(msgs[-1]["content"])
                return [1] * (n + 2), [-100, -100] + [5] * n

        def rows(path, *a, **k):
            if path == "OpenAssistant/oasst2":
                for role, k, parent in [("prompter", "q", None), ("assistant", "a", "q")]:
                    yield dict(message_id=k, parent_id=parent, text=k, role=role, lang="ru",
                               rank=0, deleted=False, synthetic=False, review_result=True,
                               labels={"name": ["quality"], "value": [1]})
                return
            count = 300 if "smoltalk" in path else 40
            for i in range(count):
                yield {"instruction": f"{path} {i}", "output": f"{path[:5]}{i:04d}" * 3}

        cfg = load_config(smoke=False)
        cfg["sft"]["data"]["val_fraction"] = 0.1
        with tempfile.TemporaryDirectory() as d, mock.patch.object(ds, "iter_rows", rows), \
                mock.patch.object(ds, "log", lambda *a: None):
            s = ds.prepare_sft(cfg, Tok(), d)
            after = s["language_balance"]["after"]
            self.assertLess(abs(after["en"] - after["ru"]), 100)
            data = ds.SftData(d, "train")
            self.assertEqual(int(data.ntargets.sum()), sum(after.values()))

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
