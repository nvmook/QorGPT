import io
import os
import sys
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts import kaggle_remote

# Avoid importing the unrelated Kaggle CLI package.
with patch.object(sys, "path", [str(kaggle_remote.ROOT / "kaggle"), *sys.path]):
    import kaggle_setup


class KaggleHubAuthTest(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.client = Mock()
        self.client.get_secret.return_value = "  dummy-secret  "
        self.whoami = Mock()
        modules = patch.dict(sys.modules, {
            "kaggle_secrets": SimpleNamespace(UserSecretsClient=lambda: self.client),
            "huggingface_hub": SimpleNamespace(whoami=self.whoami),
        })
        modules.start()
        self.addCleanup(modules.stop)

    def run_setup(self):
        with redirect_stdout(io.StringIO()) as output:
            kaggle_setup.setup_hf_auth()
        self.assertNotIn("dummy-secret", output.getvalue())
        return output.getvalue()

    def test_secret_is_available_to_workers(self):
        self.run_setup()
        self.client.get_secret.assert_called_once_with("HF_TOKEN")
        self.whoami.assert_called_once_with(token="dummy-secret")
        self.assertEqual(os.environ["HF_TOKEN"], "dummy-secret")

    def test_unattached_secret_does_not_block_training(self):
        self.client.get_secret.side_effect = RuntimeError("unavailable")
        self.run_setup()
        self.whoami.assert_not_called()
        self.assertNotIn("HF_TOKEN", os.environ)

    def test_rejected_token_is_removed(self):
        error = RuntimeError("dummy-secret")
        error.response = SimpleNamespace(status_code=401)
        self.whoami.side_effect = error
        self.assertIn("401", self.run_setup())
        self.assertNotIn("HF_TOKEN", os.environ)

    def test_network_failure_keeps_existing_token(self):
        os.environ["HF_TOKEN"] = "dummy-secret"
        self.whoami.side_effect = TimeoutError("dummy-secret")
        self.run_setup()
        self.client.get_secret.assert_not_called()
        self.assertEqual(os.environ["HF_TOKEN"], "dummy-secret")

    def test_auth_precedes_workers_in_both_kernels(self):
        for kernel, worker in [(kaggle_remote.KERNEL, "train_tokenizer.py"),
                               (kaggle_remote.BENCH_KERNEL, "scripts/benchmark.py")]:
            compile(kernel, "train.py", "exec")
            self.assertLess(kernel.index("ks.setup_hf_auth()"), kernel.index(worker))
