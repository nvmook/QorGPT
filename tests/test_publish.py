import hashlib, os, tempfile, unittest
from unittest import mock
from pathlib import Path

from qorgpt import github as g


class Resp:
    def __init__(self, code, data=None, raw=b""):
        self.status_code, self.data, self.raw, self.text = code, data, raw, str(data)

    def json(self):
        return self.data

    def iter_content(self, n):
        yield self.raw


class FakeGitHub:
    """Минимальная имитация Releases API в памяти."""
    def __init__(self, push=True):
        self.headers, self.push, self.releases, self.blobs, self.calls = {}, push, [], {}, []

    def request(self, method, url, **kw):
        self.calls.append((method, url))
        if url.endswith("/repos/o/r"):
            return Resp(200, {"permissions": {"push": self.push}})
        if url.startswith("blob:"):
            return Resp(200, raw=self.blobs[url[5:]])
        if "upload" in url:
            name = url.split("name=")[1]
            self.blobs[name] = kw["data"].read()
            return Resp(201, {"name": name, "url": "blob:" + name, "state": "uploaded"})
        if "/assets" in url:
            return Resp(200, [{"name": n, "url": "blob:" + n} for n in self.blobs])
        if method == "POST":
            self.releases.append({**kw["json"], "id": 1, "html_url": "page", "upload_url": "upload{?name}"})
            return Resp(201, self.releases[-1])
        if method == "PATCH":
            self.releases[0]["draft"] = False
            return Resp(200, self.releases[0])
        return Resp(200, self.releases)


class PublishTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.f = Path(self.d.name) / "model.bin"
        self.f.write_bytes(bytes(range(256)) * 10)
        self.api = FakeGitHub()
        self.gh = g.GitHub("secret-token", "o/r", self.api)

    def tearDown(self):
        self.d.cleanup()

    def test_split_publish_and_rerun(self):
        self.assertEqual(g.publish(self.gh, [self.f], self.d.name, limit=1000), "page")
        self.assertFalse(self.api.releases[0]["draft"])
        joined = b"".join(self.api.blobs[f"model.bin.part{i:03d}"] for i in range(3))
        self.assertEqual(hashlib.sha256(joined).digest(), hashlib.sha256(self.f.read_bytes()).digest())
        posts = sum(m == "POST" for m, _ in self.api.calls)
        g.publish(self.gh, [self.f], self.d.name, limit=1000)
        self.assertEqual(posts, sum(m == "POST" for m, _ in self.api.calls))

    def test_published_release_not_overwritten(self):
        g.publish(self.gh, [self.f], self.d.name)
        old = dict(self.api.blobs)
        self.f.write_bytes(b"other")
        with self.assertRaises(g.PublishError):
            g.publish(self.gh, [self.f], self.d.name)
        self.assertEqual(old, self.api.blobs)

    @mock.patch.dict(os.environ, {"GITHUB_ACTIONS": ""})
    def test_no_push_and_bad_repo(self):
        with self.assertRaises(g.PublishError):
            g.GitHub("t", "o/r", FakeGitHub(push=False)).check_access()
        with self.assertRaises(g.PublishError):
            g.GitHub("t", "../x/y", FakeGitHub())

    def test_corrupt_upload_stays_draft(self):
        self.gh.remote_sha256 = lambda a: "0" * 64
        with self.assertRaises(g.PublishError):
            g.publish(self.gh, [self.f], self.d.name)
        self.assertTrue(self.api.releases[0]["draft"])
