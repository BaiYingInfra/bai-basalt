"""Run with the unpacked package's python and the unpacked directory as argument."""

import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(sys.argv.pop(1)).resolve()))
from serve import gb10


class Conversion(unittest.TestCase):
    def test_first_conversion_is_atomic_and_reused(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, HOME=root, BAI_BASALT_DEEPSEEK_PACK=""):
            directory = Path(root) / "model files"
            directory.mkdir()
            shards = [directory / f"weights-{i:05}-of-00006.gguf" for i in range(1, 7)]
            draft = directory / "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"
            for item in shards + [draft]:
                item.touch()
            kv = {
                "general.architecture": "deepseek41",
                "general.name": "1214",
                "general.file_type": 7,
                "deepseek41.expert_used_count": 6,
            }

            def convert(command, check):
                self.assertTrue(check)
                self.assertIn("--external-engram", command)
                self.assertEqual(command[command.index("--dspark") + 1], draft)
                target = command[command.index("--out") + 1]
                self.assertTrue(Path(str(target) + ".engram.gguf").samefile(shards[-1]))
                target.write_bytes(b"pack")

            def pack():
                return gb10.ds_pack(shards[0], kv)

            with patch("shutil.disk_usage", return_value=SimpleNamespace(free=0)):
                with self.assertRaisesRegex(ValueError, "166 GiB"):
                    pack()
            with (
                patch("shutil.disk_usage", return_value=SimpleNamespace(free=200 * 2**30)),
                patch.object(gb10, "metadata", return_value={"gguf_kv": kv}),
                patch.object(gb10.subprocess, "run") as run,
            ):
                run.side_effect = RuntimeError("failed conversion")
                with self.assertRaisesRegex(RuntimeError, "failed conversion"):
                    pack()
                self.assertFalse(list(Path(root).rglob("*.basalt*")))
                run.side_effect = convert
                result = pack()
                self.assertEqual(result.read_bytes(), b"pack")
                self.assertEqual(result, pack())
                self.assertEqual(run.call_count, 2)
                for index, item in enumerate(shards + [draft], start=3):
                    item.write_bytes(b"new")
                    updated = pack()
                    self.assertNotEqual(result, updated)
                    self.assertEqual(updated, pack())
                    self.assertEqual(run.call_count, index)
                    result = updated


if __name__ == "__main__":
    unittest.main()
