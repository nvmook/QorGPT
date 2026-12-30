import unittest
from unittest.mock import patch

from qorgpt import colab_store
from scripts import colab_remote


class ResumeSourceTest(unittest.TestCase):
    def find(self, present, platform="kaggle", session=3):
        with patch.object(colab_store, "available", lambda kind, ref: (kind, ref.split("/")[1]) in present), \
                patch.object(colab_remote, "model_id", lambda: "luna-0.4"):
            kind, ref = colab_remote.find_source("u", "full", session, "gpu", platform)
        return kind, ref.split("/")[1]

    def test_requested_kernel(self):
        kernel = ("kernel", "luna-0-4-full-b")
        self.assertEqual(self.find({kernel, ("dataset", "luna-0-4-full-colab")}), kernel)

    def test_missing_kernel_falls_back_to_colab_dataset(self):
        dataset = ("dataset", "luna-0-4-full-colab")
        self.assertEqual(self.find({dataset}), dataset)

    def test_nothing_to_resume(self):
        with self.assertRaisesRegex(SystemExit, "session=1"):
            self.find(set())


class AvailableTest(unittest.TestCase):
    def check(self, code, text):
        with patch.object(colab_store, "_kaggle", lambda *a, **k: (code, text)):
            return colab_store.available("kernel", "u/k")

    def test_status(self):
        self.assertTrue(self.check(0, 'has status "complete"'))
        self.assertFalse(self.check(1, "Cannot access kernel 'u/k' (Permission 'kernels.get' was denied)"))
        self.assertFalse(self.check(1, "403 Client Error: Forbidden"))
        self.assertTrue(self.check(1, "Connection reset by peer"))


if __name__ == "__main__":
    unittest.main()
