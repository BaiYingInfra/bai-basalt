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



class TestMtpProperty(unittest.TestCase):
    def test_prop_split_projection_matches_fused(self):
        import numpy as np
        from nextn_gguf import split_eh

        rng = np.random.default_rng(42)
        for width in (1, 2, 7, 32, 64):
            eh = rng.integers(-32, 32, (width, 2 * width))
            e, h = split_eh(eh)
            x, y = rng.integers(-8, 8, (2, width))
            np.testing.assert_array_equal(e @ x + h @ y, eh @ np.concatenate((x, y)))
            with self.assertRaises(ValueError):
                split_eh(eh[:, :-1])

    def test_prop_windows_preserve_backend_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, HOME=tmp):
            first, second = [Path(tmp) / f"main-{i:05}-of-00002.gguf" for i in (1, 2)]
            first.touch()
            second.touch()
            kv = {"general.architecture": "qwen4exp", "qwen4exp.nextn_predict_layers": 1,
                  "tokenizer.chat_template": "test"}
            sections = ["mtp/dense", "mtp/dense.index", "mtp/experts"]

            def convert(cmd, check):
                self.assertTrue(check)
                if "--mtp-source" in cmd:
                    self.assertTrue(Path(cmd[cmd.index("--mtp-source") + 1]).is_dir())
                Path(cmd[cmd.index("--out") + 1]).touch()

            with (
                patch.object(gb10, "GGUFFile", return_value=SimpleNamespace(metadata=kv)),
                patch.object(gb10, "Tokenizer"), patch.object(gb10, "dialect_for"),
                patch.object(gb10, "chat_protocol"), patch.object(gb10, "Service"),
                patch.object(gb10, "ProcessEngine") as engine,
                patch("nextn_gguf.export_nextn") as export,
                patch.object(gb10.subprocess, "run", side_effect=convert) as run,
                patch("model_file.ModelFile") as model,
            ):
                model.return_value.names.return_value = sections
                for spec in (None, *range(9)):
                    with self.subTest(spec=spec):
                        gb10.load(first, 8192, 18098, spec)
                        args = engine.call_args.args[1]
                        active = (spec or 0) >= 2
                        key = gb10.cache_key(first, first if active else None)
                        self.assertEqual(Path(args[1]).stem, key)
                        self.assertEqual(args[args.index("--spec") + 1], str(spec if active else 0))
                        self.assertEqual("--suffix-draft" in args, active)
                self.assertEqual(run.call_count, 2)
                self.assertNotIn("--mtp-source", run.call_args_list[0].args[0])
                self.assertIn("--mtp-source", run.call_args_list[1].args[0])
                export.assert_called_once()
                for item in (first, second):
                    item.write_bytes(b"update")
                    self.assertNotEqual(gb10.cache_key(first, first), key)
                    key = gb10.cache_key(first, first)
                for missing in sections:
                    model.return_value.names.return_value = set(sections) - {missing}
                    with patch.object(gb10, "metadata", return_value={"gguf_kv": kv}):
                        with self.assertRaisesRegex(ValueError, "missing MTP"):
                            gb10.load(first.with_suffix(".basalt"), 8192, 18098, 6)

    def test_prop_mtp_source_and_sidecar_invalidation(self):
        import nextn_gguf

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "main.gguf"
            path.touch()
            draft = path.with_name("mtp-Qwen4-35B-A3B-Q8_0.gguf")
            kv = {"general.architecture": "qwen4exp", "general.name": "Qwen4-35B-A3B",
                  "qwen4exp.block_count": 40, **{k: 16 for k in nextn_gguf.GEOMETRY}}
            with self.assertRaisesRegex(ValueError, "embedded"):
                nextn_gguf.draft_source(path, kv)
            draft.touch()
            meta = {**kv, "qwen4exp.block_count": 41, "qwen4exp.nextn_predict_layers": 1}
            with patch.object(nextn_gguf, "GGUFFile", return_value=SimpleNamespace(metadata=meta)):
                self.assertEqual(nextn_gguf.draft_source(path, kv), draft)
                self.assertEqual(nextn_gguf.draft_source(path, meta), path)
                for field in meta:
                    with self.subTest(field=field), patch.dict(meta, {field: -1}):
                        with self.assertRaisesRegex(ValueError, "incompatible"):
                            nextn_gguf.draft_source(path, kv)
            keys = [gb10.cache_key(path, src) for src in (None, path, draft)]
            self.assertEqual(len(set(keys)), 3)
            draft.write_bytes(b"changed")
            self.assertEqual(keys[:2], [gb10.cache_key(path, src) for src in (None, path)])
            self.assertNotEqual(keys[2], gb10.cache_key(path, draft))

    def test_prop_incompatible_models_fail_before_conversion(self):
        for arch in ("qwen35moe", "minicpm5_moe", "qwen4exp", "deepseek41"):
            kv = {"general.architecture": arch, "qwen4exp.nextn_predict_layers": 2}
            with self.subTest(arch=arch), patch.object(gb10, "GGUFFile", return_value=SimpleNamespace(metadata=kv)):
                with self.assertRaisesRegex(ValueError, "MTP|DSpark"):
                    gb10.load(Path("main.gguf"), 8192, 18098, 4)
        for spec in (None, 6):
            kv = {"general.architecture": "deepseek41"}
            with (patch.object(gb10, "GGUFFile", return_value=SimpleNamespace(metadata=kv)),
                  patch.object(gb10, "ds_pack", return_value="pack"),
                  patch.object(gb10, "deepseek", side_effect=SystemExit) as launch):
                with self.assertRaises(SystemExit):
                    gb10.load(Path("main.gguf"), 8192, 18098, spec)
                launch.assert_called_once_with("pack", 8192, 18098)


if __name__ == "__main__":
    unittest.main()
