import ast, json, sys, tempfile, unittest
from pathlib import Path

from qorgpt import benchmarks as b
from qorgpt import codeeval as c
from qorgpt import github as g
from qorgpt.utils import ROOT
from test_publish import FakeGitHub, Resp


class Api(FakeGitHub):
    """Добавляет ID, удаление и переименование asset и редактирование релиза."""
    def request(self, method, url, **kw):
        if "/releases/assets/" in url:
            name = url.rsplit("/", 1)[1]
            if method == "DELETE":
                del self.blobs[name]
                return Resp(204)
            self.blobs[kw["json"]["name"]] = self.blobs.pop(name)
            return Resp(200, {})
        if "upload" in url:
            r = super().request(method, url, **kw)
            r.data["id"] = r.data["name"]
            return r
        if url.startswith("blob:"):
            r = super().request(method, url, **kw)
            r.content = r.raw
            return r
        if "/assets" in url:
            return Resp(200, [{"name": n, "id": n, "url": "blob:" + n} for n in self.blobs])
        if method == "PATCH":
            self.releases[0].update(kw["json"])
            return Resp(200, self.releases[0])
        return super().request(method, url, **kw)


def row(v):
    return {"metric": "acc", "value": v, "stderr": 1.0, "chance": 25}


class BenchTest(unittest.TestCase):
    def test_code_execution(self):
        self.assertTrue(c.run_program("def f(x):\n    return x\nassert f(1) == 1"))
        self.assertFalse(c.run_program("assert False"))
        self.assertFalse(c.run_program("import sys\nsys.exit(0)\nassert False"))  # не засчитывается
        self.assertFalse(c.run_program("while True: pass", timeout=1))
        self.assertFalse(c.run_program("def broken(:"))
        self.assertEqual(c.truncate_completion("    return 1\n\ndef g():\n    pass"), "    return 1\n")
        self.assertEqual(c.extract_code("Sure:\n```python\nx = 1\n```\ndone"), "x = 1\n")

    def test_mmlu_file_selection(self):
        for layout in ("{}/mmlu_ru-test.parquet", "{}/test/0000.parquet"):
            files = [layout.format(x) for x in ("anatomy", "virology")]
            extra = ["README.md", "anatomy/mmlu_ru-val.parquet", "anatomy/val/0000.parquet"]
            self.assertEqual(b.select_test_files(files + extra, subjects=2), files)
        with self.assertRaises(RuntimeError):
            b.select_test_files(["anatomy/test/0000.parquet"], subjects=2)

    def test_update_release(self):
        api = Api()
        api.releases = [{"id": 1, "tag_name": "luna-v0.2", "draft": False, "html_url": "page",
                         "upload_url": "upload{?name}",
                         "body": "intro\n\n## Бенчмарки\nold\n\nЭкспериментальная модель"}]
        api.blobs = {"benchmarks.json": json.dumps({"tasks": {"piqa": row(50)}}).encode(),
                     "manifest.json": json.dumps({"files": {}}).encode(), "luna-0.2.pt": b"weights"}
        gh = g.GitHub("t", "o/r", api)
        with tempfile.TemporaryDirectory() as d:
            g.update_benchmarks(gh, "luna-v0.2", {"tasks": {"mbpp": row(1)}, "errors": {}}, d)
            with self.assertRaises(g.PublishError):
                g.update_benchmarks(gh, "luna-v0.2", {"tasks": {}, "errors": {"x": "y"}}, d)
        body = api.releases[0]["body"]
        self.assertTrue(body.startswith("intro\n\n## Бенчмарки") and body.endswith("Экспериментальная модель"))
        self.assertIn("| piqa |", body)
        self.assertIn("| mbpp |", body)
        self.assertNotIn("old", body)
        self.assertEqual(sorted(api.blobs), ["benchmarks.json", "luna-0.2.pt", "manifest.json"])
        self.assertIn("benchmarks.json", json.loads(api.blobs["manifest.json"])["files"])

    def test_kernels_are_valid_python(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import kaggle_remote as k
        with tempfile.TemporaryDirectory() as d:
            for repo in (None, "o/r"):
                meta = k.build_kernel(Path(d), "u", "full", 1, "t", repo)
                ast.parse((Path(d) / "train.py").read_text())
            self.assertTrue(meta["id"].endswith("-bench"))

    def test_table_keeps_partial_results(self):
        text = b.markdown_table({"tasks": {"mbpp": {**row(0), "chance": None}}, "errors": {"mmlu_ru": "boom"}})
        self.assertIn("| mbpp |", text)
        self.assertIn("Не измерены (mmlu_ru): boom", text)
