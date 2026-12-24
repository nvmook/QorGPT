import importlib.util, unittest
from qorgpt.utils import load_config

HAS = importlib.util.find_spec("torch") is not None
TINY = dict(vocab_size=64, dim=32, layers=2, heads=4, kv_heads=2, ffn_dim=64, max_seq_len=32,
            rope_theta=10000.0, norm_eps=1e-5, tie_weights=True)


@unittest.skipUnless(HAS, "нет torch")
class ModelTest(unittest.TestCase):
    def test_forward_backward(self):
        import torch
        from qorgpt.model import Luna
        m = Luna(TINY)
        y = m(torch.randint(0, 64, (2, 8)))
        self.assertEqual(tuple(y.shape), (2, 8, 64))
        y.sum().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))

    def test_causal(self):
        import torch
        from qorgpt.model import Luna
        m = Luna(TINY).eval()
        a = torch.randint(0, 64, (1, 10))
        b = a.clone()
        b[0, 6:] = (b[0, 6:] + 1) % 64
        torch.testing.assert_close(m(a)[:, :6], m(b)[:, :6])

    def test_kv_cache(self):
        import torch
        from qorgpt.model import Luna
        m = Luna(TINY).eval()
        x = torch.randint(0, 64, (1, 12))
        full = m(x)
        _, cache = m(x[:, :5], use_cache=True)
        mid, cache = m(x[:, 5:9], cache=cache, use_cache=True)
        torch.testing.assert_close(mid, full[:, 5:9], atol=1e-4, rtol=1e-4)
        last, _ = m(x[:, 9:10], cache=cache, use_cache=True)
        torch.testing.assert_close(last, full[:, 9:10], atol=1e-4, rtol=1e-4)

    def test_full_size_parameters(self):
        import torch  # noqa: F401
        from qorgpt.model import Luna
        cfg = load_config(smoke=False)["model"]
        self.assertEqual(Luna(cfg).num_parameters(), 100_685_568)


class ParameterFormulaTest(unittest.TestCase):
    def test_formula(self):
        c = load_config(smoke=False)["model"]
        hd = c["dim"] // c["heads"]
        layer = 2 * c["dim"] * c["dim"] + 2 * c["dim"] * c["kv_heads"] * hd \
            + 3 * c["dim"] * c["ffn_dim"] + 2 * c["dim"]
        self.assertEqual(c["vocab_size"] * c["dim"] + c["layers"] * layer + c["dim"], 100_685_568)
