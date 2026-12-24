import importlib.util, unittest

HAS = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS, "нет torch")
class GenerationTest(unittest.TestCase):
    def test_filters(self):
        import torch
        from qorgpt.generation import filter_logits
        x = torch.tensor([4.0, 3.0, 2.0, 1.0])
        self.assertEqual(torch.isfinite(filter_logits(x, top_k=2)).sum(), 2)
        self.assertEqual(torch.isfinite(filter_logits(x, top_p=0.01)).sum(), 1)
        self.assertLess(filter_logits(x, repetition_penalty=2, seen=[0])[0], 4)
        self.assertEqual(int(filter_logits(x, temperature=0).argmax()), 0)

    def test_eos_and_cache(self):
        import torch
        from qorgpt.generation import generate
        from qorgpt.model import Luna
        from test_model import TINY
        torch.manual_seed(0)
        m = Luna(TINY)
        a = generate(m, [1, 2, 3], 8, temperature=0, use_cache=True)
        self.assertEqual(a, generate(m, [1, 2, 3], 8, temperature=0, use_cache=False))
        self.assertEqual(generate(m, [1, 2, 3], 8, eos_ids=(a[0],), temperature=0), [])
