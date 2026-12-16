"""Idle gate checks. Run from tools/gb10 with the host's psutil."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parent), *sys.path]):
    from check_uma import activity, busy, quiet


class IdleTests(unittest.TestCase):
    def test_new_launcher_child_is_not_an_external_model(self):
        launched = []
        def sample(_):
            launched.append(Mock(pid=42))
            return ["42", "43"]
        procs = [Mock(pid=i, info=dict(cpu_times=Mock(user=1., system=2.), memory_info=Mock(rss=512)))
                 for i in (42, 43)]
        with patch("check_uma.psutil.Process") as process, patch("check_uma.smi", side_effect=sample), \
             patch("check_uma.psutil.process_iter", return_value=procs):
            process.return_value.children.side_effect = lambda **_: list(launched)
            self.assertEqual(activity(), {43: (3., 512)})

    def test_activity(self):
        for seconds in (1, 2, 4, 8):
            for pid in range(1, 65):
                old = {pid: (0., 1024)}
                self.assertFalse(busy(old, {}, seconds))
                self.assertTrue(busy(old, {pid+1: (0., 0)}, seconds))
                self.assertFalse(busy(old, {pid: (.3 * seconds, 1024 + (256 << 20))}, seconds))
                self.assertTrue(busy(old, {pid: (.30001 * seconds, 1024)}, seconds))
                self.assertTrue(busy(old, {pid: (0., 1025 + (256 << 20))}, seconds))

    def test_quiet_restarts_window_after_single_busy_sample(self):
        for n in range(1, 5):
            with patch("check_uma.time.sleep"), patch("check_uma.activity", return_value={}), \
                 patch("check_uma.Path.read_text", return_value="full avg10=1.00"), \
                 patch("check_uma.psutil.cpu_percent", return_value=20), \
                 patch("check_uma.psutil.virtual_memory") as memory, \
                 patch("check_uma.smi", side_effect=[["0"]]*n + [["11"]] + [["10"]]*5):
                memory.return_value.available = 52 << 30
                self.assertEqual(quiet()[0], [[10, 20, 1., 52 << 10]] * 5)


if __name__ == "__main__":
    unittest.main()
