import importlib.util, tempfile, unittest
from pathlib import Path

HAS = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS, "нет torch")
class CheckpointTest(unittest.TestCase):
    def test_save_load_fallback(self):
        import torch
        from qorgpt import checkpoint as c
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "last.pt"
            self.assertIsNone(c.load(p))
            c.save({"step": 1, "rng": c.rng_state()}, p)
            a = torch.rand(3)
            c.set_rng_state(c.load(p)["rng"])
            torch.testing.assert_close(a, torch.rand(3))
            c.save({"step": 2}, p)
            p.write_bytes(b"broken")
            self.assertEqual(c.load(p)["step"], 1)
            p.with_suffix(".prev.pt").write_bytes(b"broken")
            with self.assertRaises(RuntimeError):
                c.load(p)
