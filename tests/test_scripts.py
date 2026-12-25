import os, runpy, sys, tempfile, unittest
from pathlib import Path
from unittest import mock

from qorgpt import github as g
from qorgpt.utils import ROOT, write_json
from test_publish import FakeGitHub


class ScriptsTest(unittest.TestCase):
    def test_all_files_compile(self):
        for folder in ("qorgpt", "scripts", "kaggle", "tests"):
            for f in (ROOT / folder).glob("*.py"):
                compile(f.read_text(encoding="utf-8"), str(f), "exec")

    def test_publish_release_script(self):
        api = FakeGitHub()
        real = g.GitHub
        with tempfile.TemporaryDirectory() as d:
            dist = Path(d) / "dist"
            dist.mkdir()
            for n in ("sol-1.1.pt", "sol-1.1.safetensors", "sol-1.1-f16.gguf", "sol-1.1-q8_0.gguf",
                      "tokenizer.model", "tokenizer_config.json", "config.json", "evaluation.txt"):
                (dist / n).write_bytes(n.encode())
            write_json(dist / "gguf_report.json", {"files": {"f16": {"ok": True}, "q8_0": {"ok": True}}})
            write_json(dist / "evaluation.json", {"parameters": 100685568, "pretraining": {"val_loss": 3.0},
                                                  "sft": {"best_val_loss": 2.0}})
            write_json(dist / "benchmarks.json", {"tasks": {"piqa": {
                "metric": "acc_norm", "value": 52.72, "stderr": 1.16, "chance": 50}}})
            env = {"QORGPT_WORK": d, "QORGPT_SMOKE": "0", "QORGPT_MODEL_NAME": "Sol",
                   "QORGPT_MODEL_VERSION": "1.1", "QORGPT_RELEASE_TYPE": "prerelease",
                   "GITHUB_TOKEN": "x", "GITHUB_ACTIONS": "true"}
            with mock.patch.dict(os.environ, env), mock.patch.object(sys, "argv", ["p", "--repo", "o/r"]), \
                    mock.patch.object(g, "GitHub", lambda t, r: real(t, r, api)):
                runpy.run_path(str(ROOT / "scripts" / "publish_release.py"), run_name="__main__")
        rel = api.releases[0]
        self.assertEqual((rel["tag_name"], rel["prerelease"], rel["draft"]), ("sol-v1.1", True, False))
        self.assertIn("| piqa | acc_norm | 52.72% |", rel["body"])
