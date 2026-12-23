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

            cache = Path(root) / "磁盘 cache" / "deepseek"

            def pack():
                return gb10.ds_pack(shards[0], kv, cache_dir=cache)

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
                self.assertEqual(result.parent.parent, cache)
                self.assertTrue((cache / (result.parent.name + ".lock")).exists())
                self.assertFalse((Path(root) / ".cache").exists())
                with patch.dict(os.environ, BAI_BASALT_DEEPSEEK_PACK=str(result)):
                    self.assertEqual(gb10.ds_pack(shards[0], kv, cache_dir=shards[0]), result)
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



class TestCacheDirProperty(unittest.TestCase):
    def test_prop_cli_selects_conversion_directory(self):
        from contextlib import chdir

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, HOME=tmp), chdir(tmp):
            first = Path(tmp) / "model.gguf"
            first.touch()
            default = Path(tmp) / ".cache/BaiStudio/basalt-models"
            custom = Path(tmp) / "缓存 files" / "nested"
            key = gb10.cache_key(first)

            def convert(command, check):
                Path(command[command.index("--out") + 1]).touch()

            kv = {"general.architecture": "qwen4exp", "general.name": "Qwen4-test"}
            with (
                patch.object(gb10, "configure_log"),
                patch.object(gb10, "GGUFFile", return_value=SimpleNamespace(metadata=kv)),
                patch.object(gb10.subprocess, "run", side_effect=convert) as run,
                patch.object(gb10.os, "execve", side_effect=SystemExit) as launch,
            ):
                for arg, expected, count in (
                    (None, default, 1), ("缓存 files/nested", custom, 2),
                    ("~/缓存 files/nested", custom, 2), (str(custom), custom, 2), (None, default, 2),
                ):
                    argv = ["bai-basalt", "--model", str(first), "--max-running", "1"]
                    if arg is not None:
                        argv.extend(["--cache-dir", arg])
                    with self.subTest(arg=arg), patch.object(sys, "argv", argv):
                        with self.assertRaises(SystemExit):
                            gb10.main()
                        args = launch.call_args.args[1]
                        self.assertNotIn("--cache-dir", args)
                        self.assertEqual(args[args.index("--model") + 1], expected / (key + ".basalt"))
                        self.assertTrue((expected / (key + ".lock")).is_file())
                        self.assertEqual(run.call_count, count)

    def test_prop_direct_load_skips_conversion_cache(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(gb10, "Tokenizer"), patch.object(gb10, "dialect_for"),
            patch.object(gb10, "chat_protocol"), patch.object(gb10, "Service"),
            patch.object(gb10, "GgufEngine"), patch.object(gb10, "ProcessEngine"),
            patch("model_file.ModelFile"),
        ):
            cache = Path(tmp) / "unused"
            for arch in ("qwen35moe", "minicpm5_moe", "qwen4exp"):
                kv = {"general.architecture": arch, "tokenizer.chat_template": "test"}
                model = Path(tmp) / ("model.basalt" if arch == "qwen4exp" else "model.gguf")
                model.touch()
                with (
                    self.subTest(arch=arch),
                    patch.object(gb10, "GGUFFile", return_value=SimpleNamespace(metadata=kv)),
                    patch.object(gb10, "metadata", return_value={"gguf_kv": kv}),
                ):
                    gb10.load(model, None, 18098, cache_dir=cache)
                    self.assertFalse(cache.exists())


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
                  patch.object(gb10, "ds_pack", return_value="pack") as pack,
                  patch.object(gb10, "deepseek", side_effect=SystemExit) as launch):
                with self.assertRaises(SystemExit):
                    gb10.load(Path("main.gguf"), 8192, 18098, spec, cache_dir=Path("cache"))
                pack.assert_called_once_with(Path("main.gguf"), kv, cache_dir=Path("cache"))
                launch.assert_called_once_with("pack", 8192, 18098)


class TestVisionProperty(unittest.TestCase):
    def test_prop_projector_selection_and_identity(self):
        kv = {"general.name": "Qwen4-test", "qwen4exp.embedding_length": 2048}
        meta = {"general.name": "Qwen4-test", "general.architecture": "clip", "clip.has_vision_encoder": True,
                "clip.projector_type": "qwen3vl_merger", "clip.vision.projection_dim": 2048}
        tensor = SimpleNamespace(offset=0, expected_bytes=lambda: 1)
        header = SimpleNamespace(metadata=meta, data_start=0, tensors=[tensor])
        with tempfile.TemporaryDirectory() as tmp, patch.object(gb10, "GGUFFile", return_value=header):
            first = Path(tmp) / "main.gguf"
            first.touch()
            bf, fp = [first.with_name(f"mmproj-{t}.gguf") for t in ("BF16", "F16")]
            self.assertIsNone(gb10.projector_source(first, kv, None, False))
            with self.assertRaisesRegex(ValueError, "mmproj"):
                gb10.projector_source(first, kv, None, True)
            for candidate in (fp, bf):
                candidate.write_bytes(b"data")
                self.assertEqual(gb10.projector_source(first, kv, None, True), candidate)
            self.assertEqual(gb10.projector_source(first, kv, fp, True), fp)
            for field in meta:
                with self.subTest(field=field), patch.dict(meta, {field: None}):
                    with self.assertRaisesRegex(ValueError, "mmproj"):
                        gb10.projector_source(first, kv, fp, False)
            bf.write_bytes(b"")
            self.assertEqual(gb10.projector_source(first, kv, None, True), fp)
            keys = {(d, v): gb10.cache_key(first, d, v) for d in (None, first) for v in (None, fp, bf)}
            self.assertEqual(len(set(keys.values())), len(keys))
            fp.write_bytes(b"updated")
            for (d, v), key in keys.items():
                self.assertEqual(key != gb10.cache_key(first, d, v), v == fp)

    def test_prop_vision_and_mtp_are_independent(self):
        kv = {"general.architecture": "qwen4exp", "general.name": "Qwen4-test"}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, HOME=tmp):
            first, proj = Path(tmp) / "first.gguf", Path(tmp) / "mmproj.gguf"
            first.touch()
            proj.touch()

            def convert(cmd, check):
                self.assertEqual(cmd[cmd.index("--mmproj") + 1], proj)
                self.assertNotIn("--no-vision", cmd)
                Path(cmd[cmd.index("--out") + 1]).touch()

            with (
                patch.object(gb10, "GGUFFile", return_value=SimpleNamespace(metadata=kv)),
                patch.object(gb10, "projector_source", return_value=proj),
                patch.object(gb10.subprocess, "run", side_effect=convert) as run,
                patch("nextn_gguf.export_nextn") as export,
                patch("model_file.ModelFile") as model,
                patch.object(gb10.os, "execve", side_effect=SystemExit) as launch,
            ):
                model.return_value.names.return_value = {"vision/mmproj"}
                with self.assertRaises(SystemExit):
                    gb10.load(first, None, 18098)
                with self.assertRaisesRegex(ValueError, "MTP"):
                    gb10.load(first, None, 18098, 6)
                kv["qwen4exp.nextn_predict_layers"] = 1
                with self.assertRaisesRegex(ValueError, "missing MTP"):
                    gb10.load(first, None, 18098)
                model.return_value.names.return_value = gb10.MTP | {"vision/mmproj"}
                for spec in (None, *range(9)):
                    with self.subTest(spec=spec), self.assertRaises(SystemExit):
                        gb10.load(first, None, 18098, spec)
                    argv = launch.call_args.args[1]
                    flags = dict(zip(argv[3::2], argv[4::2]))
                    self.assertEqual(len(flags) * 2, len(argv) - 3)
                    self.assertEqual(flags["--spec"], str(6 if spec is None else spec if spec >= 2 else 0))
                    self.assertEqual(flags["--suffix-draft"], "0")
                    self.assertEqual(flags["--max-context"], "262144")
                    self.assertEqual(flags["--max-running"], "8")
                    self.assertEqual(flags["--vision"], "dynamic")
                    self.assertEqual(flags["--health-loading"], "503")
                self.assertEqual(run.call_count, 2)
                export.assert_called_once()
                with self.assertRaises(SystemExit):
                    gb10.load(first, 4096, 18098, 6, options={"max-running": 2, "kv-pool": "on"})
                argv = launch.call_args.args[1]
                for flag, value in (("--max-running", "2"), ("--max-context", "4096"), ("--kv-pool", "on")):
                    self.assertEqual(argv.count(flag), 1)
                    self.assertEqual(argv[argv.index(flag) + 1], value)

    def test_prop_incompatible_options_never_reach_pack(self):
        with patch.object(gb10, "pack") as pack:
            for arch in ("qwen35moe", "minicpm5_moe", "deepseek41", "qwen4exp"):
                meta = {"general.architecture": arch, "general.name": "Flash-Next"}
                with patch.object(gb10, "GGUFFile", return_value=SimpleNamespace(metadata=meta)):
                    for option in (dict(vision="dynamic"), dict(mmproj=Path("mm.gguf")), dict(options={"kv": "int8"})):
                        with self.subTest(arch=arch, option=option), self.assertRaisesRegex(ValueError, "Qwen4"):
                            gb10.load(Path("main.gguf"), None, 18098, **option)
            pack.assert_not_called()


if __name__ == "__main__":
    unittest.main()
