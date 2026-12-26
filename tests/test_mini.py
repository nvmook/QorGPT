import ast, importlib.util, re, unittest

from qorgpt import dataset as ds
from qorgpt.utils import ROOT


class MiniDatasetTest(unittest.TestCase):
    """Каждый, кто дополняет data/mini/*.jsonl, получает проверку формата и кода."""

    def rows(self):
        return list(ds.iter_local("data/mini/*.jsonl"))

    def test_format_and_code(self):
        rows = self.rows()
        self.assertGreater(len(rows), 100)
        for r in rows:
            msgs = ds.to_messages(r)
            self.assertIsNotNone(msgs, r)
            for m in msgs:
                if m["role"] == "assistant":
                    self.assertFalse(ds.is_repetitive(m["content"]), m["content"][:60])
                    for code in re.findall(r"```python\n(.*?)```", m["content"], re.S):
                        ast.parse(code)

    def test_lowllm_facts(self):
        text = " ".join(m["content"] for r in self.rows() for m in r["messages"] if m["role"] == "assistant")
        for fact in ("kondr", "https://t.me/lowllm", "offline", "CPU"):
            self.assertIn(fact, text)

    def test_explanations_start_with_words(self):
        for r in ds.iter_local("data/mini/python_explain.jsonl"):
            first = r["messages"][1]["content"]
            self.assertFalse(first.startswith("```"))
            self.assertIn("```python", first)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "нет torch")
    def test_find_loop(self):
        from qorgpt.generation import find_loop
        self.assertEqual(find_loop([1, 2, 3] + [7, 8] * 4), 2)
        self.assertEqual(find_loop(list(range(50))), 0)

    def test_loop_helpers(self):
        self.assertTrue(ds.is_repetitive("# Initialize the main circuit board\n" * 20))
        self.assertTrue(ds.is_repetitive("the same four words " * 40))
        self.assertFalse(ds.is_repetitive("This is a normal paragraph. " * 3))

    def test_kernel_ships_data(self):
        self.assertIn('"data"', (ROOT / "scripts" / "kaggle_remote.py").read_text())
