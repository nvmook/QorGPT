"""Offline regression checks for GitHub Actions progress while Kaggle is queued."""
from contextlib import redirect_stdout
import io
import os
import subprocess
import sys
import threading
import time
import unittest
from unittest.mock import patch

from qorgpt import hf_transfer
from scripts import kaggle_remote as remote


class ProgressTests(unittest.TestCase):
    def test_queue_and_running_without_raw_output(self):
        log = io.StringIO()
        states = iter(["KernelWorkerStatus.QUEUED", "queued", "running", "complete"])
        with redirect_stdout(log), patch.object(hf_transfer, "_logs", return_value="secret"), \
                patch.object(hf_transfer.time, "sleep"):
            hf_transfer._wait_key("owner/kernel/1", "handle",
                                  lambda *args: (0, "private " + next(states)), time.monotonic() + 30)
        self.assertEqual(log.getvalue().count("QUEUED"), 1)
        self.assertIn("RUNNING", log.getvalue())
        self.assertIn("COMPLETE", log.getvalue())
        self.assertNotIn("private", log.getvalue())
        self.assertNotIn("secret", log.getvalue())

    def test_heartbeat_stops_on_exception(self):
        tick = threading.Event()
        def report(message, *, flush):
            if "ожидание" in message and flush:
                tick.set()

        with patch("builtins.print", side_effect=report) as log:
            with self.assertRaises(RuntimeError):
                with remote.progress("test", interval=0.01):
                    self.assertTrue(tick.wait(2))
                    raise RuntimeError("failed")
            count = log.call_count
            time.sleep(0.03)
            self.assertEqual(log.call_count, count)

    def test_status_timeout_is_retryable(self):
        with patch.object(remote.subprocess, "run", side_effect=subprocess.TimeoutExpired("cli", 45)):
            code, text = remote.kaggle("kernels", "status", "owner/kernel")
            self.assertNotEqual(code, 0)
            self.assertIn("45", text)

    def test_recover_shows_push_before_handoff(self):
        log = io.StringIO()

        before_handoff = []

        def handoff(*args):
            before_handoff.append(log.getvalue())
            return False

        args = ["remote", "recover", "--mode", "full", "--session", "4", "--token", "run123"]
        with redirect_stdout(log), patch.dict(os.environ, HF_TOKEN="secret", QORGPT_MODEL_VERSION="0.4",
                                              QORGPT_MODEL_NAME="Luna"), patch.object(sys, "argv", args), \
                patch.object(remote, "credentials", return_value="owner"), patch.object(remote, "build_kernel"), \
                patch.object(remote, "kaggle", side_effect=[(0, "Kernel version 1 successfully pushed."),
                                                           (0, "running"), (0, "queued"), (0, "complete"),
                                                           RuntimeError("stop before download")]), \
                patch.object(hf_transfer, "send", side_effect=handoff), patch.object(remote.time, "sleep") as sleep:
            with self.assertRaisesRegex(RuntimeError, "stop before download"):
                remote.main()
            self.assertEqual([c.args[0] for c in sleep.call_args_list[1:]], [60, 60])
        self.assertNotIn("secret", log.getvalue())
        self.assertIn("successfully pushed", before_handoff[0])
        self.assertIn("luna-0-4-full-b-recover", before_handoff[0])
        self.assertIn("Скачивание", log.getvalue())
