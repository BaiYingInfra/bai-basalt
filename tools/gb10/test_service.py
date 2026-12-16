"""CPU-only properties of the GGUF service boundary."""
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from serve.gb10 import GgufEngine, cache_key, dialect_for, expert_options, load
from serve.engine.errors import EngineError
from model_sections import ConvertError


class ServiceProperties(unittest.TestCase):
    def test_shared_memory_budget(self):
        for layers, experts, active in [(40, 256, 8), (48, 512, 10)]:
            kv = {"qwen4exp.block_count": layers, "qwen4exp.expert_count": experts,
                  "qwen4exp.expert_used_count": active}
            for packed in [33 << 30, 80 << 30]:
                previous = 0
                for available in [0, 1 << 30, packed // 2, packed, 2 * packed - 1]:
                    mmap, cache, count = expert_options(kv, packed, available)
                    self.assertEqual([mmap, cache], ["--mmap-experts", "--expert-cache"])
                    self.assertLessEqual(max(previous, layers * active), int(count))
                    self.assertLessEqual(int(count), layers * experts // 2)
                    previous = int(count)
                self.assertEqual(expert_options(kv, packed, 2 * packed), [])

    def test_slot_limit_can_only_reduce_the_mapped_budget(self):
        for layers, experts, active, gib in [(40, 256, 8, 33), (48, 512, 10, 80)]:
            kv = {"qwen4exp.block_count": layers, "qwen4exp.expert_count": experts,
                  "qwen4exp.expert_used_count": active}
            floor, total = layers * active, layers * experts
            packed = gib << 30
            for limit in [-1, 0, floor - 1]:
                with self.assertRaises(ValueError):
                    expert_options(kv, packed, 2 * packed, limit)
            for limit in [floor, 2048, 4096, total, 2 * total]:
                previous = 0
                for available in [0, *(i << 30 for i in range(1, 401))]:
                    mmap, cache, count = expert_options(kv, packed, available, limit)
                    self.assertEqual([mmap, cache], ["--mmap-experts", "--expert-cache"])
                    self.assertLessEqual(max(previous, floor), int(count))
                    self.assertLessEqual(int(count), min(limit, total))
                    if available < 2 * packed:
                        default = expert_options(kv, packed, available)
                        self.assertEqual(int(count), min(limit, int(default[-1])))
                    previous = int(count)

    def test_invalid_limit_rejected_before_conversion(self):
        with patch("serve.gb10.GGUFFile") as gguf, patch("serve.gb10.pack") as pack:
            gguf.return_value.metadata = {"general.architecture": "qwen4exp", "qwen4exp.block_count": 40,
                                          "qwen4exp.expert_used_count": 8}
            with self.assertRaisesRegex(ValueError, "320"):
                load("model", 8192, 319)
            pack.assert_not_called()

    def test_slot_limit_does_not_silently_change_gguf_adapters(self):
        for arch in ("minicpm5_moe", "qwen35moe"):
            with patch("serve.gb10.GGUFFile") as gguf:
                gguf.return_value.metadata = {"general.architecture": arch}
                with self.assertRaisesRegex(ValueError, "qwen4exp"):
                    load("model", 8192, 2048)
                with self.assertRaisesRegex(ValueError, "qwen4exp"):
                    load("model", 8192, pool_affinity="p-cores")

    def test_all_shards_participate_in_cache_identity(self):
        with TemporaryDirectory() as root:
            for count in range(1, 6):
                parts = [Path(root) / f"model with spaces-{i+1:05d}-of-{count:05d}.gguf" for i in range(count)]
                for part in parts:
                    part.write_bytes(b"GGUF")
                for part in parts:
                    before = cache_key(parts[0])
                    self.assertEqual(before, cache_key(parts[0]))
                    part.write_bytes(b"GGUF-new")
                    self.assertNotEqual(before, cache_key(parts[0]))
                    part.unlink()
                    with self.assertRaises(ConvertError):
                        cache_key(parts[0])
                    part.write_bytes(b"GGUF")

    def test_prefill_is_bounded_and_resets_each_request(self):
        lib = Mock()
        lib.gguf_step.return_value = lib.gguf_decode.return_value = 42
        with patch("serve.engine.gguf.library", return_value=lib):
            engine = GgufEngine("weights", 4096)
        cancel = threading.Event()
        for length in [1, 511, 512, 513, 1024, 1025, 4093]:
            lib.reset_mock()
            prompt = list(range(length))
            self.assertEqual(list(engine.generate(prompt, 3, {}, cancel)), [42] * 3)
            lib.gguf_begin.assert_called_once()
            calls = lib.gguf_step.call_args_list
            self.assertTrue(all(1 <= c.args[2] <= 512 for c in calls))
            self.assertEqual([i for c in calls for i in c.args[1]], prompt)
            self.assertEqual(sum(c.args[-1] for c in calls), 1)
            self.assertEqual([c.args[1:] for c in lib.gguf_decode.call_args_list], [(42, False), (42, False)])
        with self.assertRaises(EngineError):
            list(engine.generate(prompt, 4, {}, cancel))
        cancel.set()
        lib.reset_mock()
        self.assertEqual(list(engine.generate(prompt, 1, {}, cancel)), [])
        lib.gguf_step.assert_not_called()
        engine.close()
        engine.close()
        lib.gguf_close.assert_called_once()

    def test_gguf_prefill_batches_preserve_tokens_and_only_sample_last_chunk(self):
        for batch in [512, 1024, 2048]:
            for context in [512, 768, 1024, 8192]:
                lib = Mock()
                lib.gguf_step.return_value = lib.gguf_decode.return_value = 17
                with patch("serve.engine.gguf.library", return_value=lib):
                    engine = GgufEngine("model", context, batch)
                width = min(batch, context)
                lib.gguf_open.assert_called_once_with(b"model", context, width)
                for n in [1, width - 1, width, width + 1, 2 * width, context - 2]:
                    if n + 2 > context:
                        continue
                    lib.reset_mock()
                    ids = list(range(n))
                    self.assertEqual(list(engine.generate(ids, 2, {}, threading.Event())), [17, 17])
                    chunks = [c.args for c in lib.gguf_step.call_args_list]
                    self.assertEqual([i for c in chunks for i in c[1]], ids)
                    self.assertTrue(all(0 < c[2] <= width for c in chunks))
                    self.assertEqual([c[3] for c in chunks], [False] * ((n-1) // width) + [True])
                    lib.gguf_decode.assert_called_once_with(engine.handle, 17, False)
                engine.close()

    def test_batch_option_rejects_invalid_sizes_and_native_backend(self):
        for size in [-1, 0, 513, 2049]:
            with self.assertRaisesRegex(ValueError, "batch size"):
                GgufEngine("model", 8192, size)
        with patch("serve.gb10.GGUFFile") as gguf:
            gguf.return_value.metadata = {"general.architecture": "qwen4exp"}
            with self.assertRaisesRegex(ValueError, "libllama"):
                load("model", 8192, gguf_batch=2048)
            with self.assertRaisesRegex(ValueError, "libllama"):
                load("model", 8192, pipeline=True)

    def test_native_pool_setting_preserves_placement_and_auto_calibration(self):
        with patch("serve.gb10.GGUFFile") as gguf, patch("serve.gb10.pack") as pack, \
                patch("serve.gb10.Tokenizer"), patch("serve.gb10.dialect_for"), \
                patch("serve.gb10.chat_protocol"), patch("serve.gb10.ProcessEngine") as proc, \
                patch("serve.gb10.Service"), patch("serve.gb10.psutil.virtual_memory") as mem:
            gguf.return_value.metadata = {"general.architecture": "qwen4exp", "tokenizer.chat_template": "",
                                          "qwen4exp.block_count": 40, "qwen4exp.expert_count": 256,
                                          "qwen4exp.expert_used_count": 8}
            mem.return_value.available = 60 << 30
            pack.return_value.stat.return_value.st_size = 33 << 30
            for mode in [None, "auto", "p-cores"]:
                load("model", 8192, 4096, pool_affinity=mode)
                args = proc.call_args.args[1]
                self.assertEqual(args[args.index("--expert-cache") + 1], "4096")
                self.assertEqual("--pool-affinity" in args, mode == "p-cores")
                if mode == "p-cores":
                    self.assertEqual(args[-2:], ["--pool-affinity", mode])

    def test_kv_pool_boundary_before_conversion(self):
        with patch("serve.gb10.GGUFFile") as gguf, patch("serve.gb10.pack") as pack:
            for arch in ("qwen4exp", "minicpm5_moe", "qwen35moe"):
                gguf.return_value.metadata = {"general.architecture": arch}
                for context in (512, 8192, 262144):
                    for floor in (-1, 0, 1, context, context + 1):
                        if arch == "qwen4exp" and 1 <= floor <= context:
                            continue
                        with self.assertRaisesRegex(ValueError, "kv-pool"):
                            load("model", context, kv_pool=floor)
            pack.assert_not_called()

    def test_native_floor_does_not_change_reported_expert_slots(self):
        with patch("serve.gb10.GGUFFile") as gguf, patch("serve.gb10.pack"), \
                patch("serve.gb10.Tokenizer"), patch("serve.gb10.dialect_for"), \
                patch("serve.gb10.chat_protocol"), patch("serve.gb10.ProcessEngine") as proc, \
                patch("serve.gb10.Service"), patch("serve.gb10.expert_options") as placement:
            gguf.return_value.metadata = {"general.architecture": "qwen4exp", "tokenizer.chat_template": ""}
            for floor in (None, 1, 8192):
                for trailing in ([], ["--adapt-every", "1"], ["--pool-affinity", "p-cores"]):
                    placement.return_value = ["--mmap-experts", "--expert-cache", "4096", *trailing]
                    with self.assertLogs("basalt", "INFO") as logs:
                        load("model", 8192, kv_pool=floor)
                    self.assertIn("requested_slots=4096", logs.output[-1])
                    args = proc.call_args.args[1]
                    self.assertEqual(args.count("--kv-pool"), int(floor is not None))
                    if floor is not None:
                        self.assertEqual(args[args.index("--kv-pool") + 1], str(floor))

    def test_short_park_control_is_explicit_and_does_not_change_placement(self):
        import ast
        from tools.gb10.check_startup import launch_code

        def options(code):
            fn, = (node for node in ast.walk(ast.parse(code)) if isinstance(node, ast.Lambda))
            return ast.literal_eval(fn.body)

        for n in (2048, 4096):
            for adapt in (0, 1):
                for affinity in (None, "p-cores"):
                    ordinary = options(launch_code(n, adapt, affinity))
                    limited = options(launch_code(n, adapt, affinity, skip_short_park=True))
                    key = "--conversation-cache-min-tokens"
                    self.assertNotIn(key, ordinary)
                    self.assertEqual(limited.count(key), 1)
                    index = limited.index(key)
                    self.assertEqual(limited[index + 1], "1024")
                    self.assertEqual(limited[:index] + limited[index + 2:], ordinary)

    def test_experiment_flags_reach_both_launchers_exactly_once(self):
        from tools.gb10.check_startup import command_for, launch_code
        for code in (None, launch_code()):
            for flags in ([], ["--spec", "4"], ["--gguf-batch-size", "512"]):
                cmd = command_for(code, flags)
                base = ["./bai-basalt"] if code is None else ["./python/bin/python3", "-IBu", "-c", code]
                self.assertEqual(cmd, base + flags)

    def test_decode_pipeline_stops_at_budget_or_cancellation(self):
        lib = Mock()
        lib.gguf_step.return_value = 7
        lib.gguf_decode.side_effect = lambda handle, token, more: token + 1
        with patch("serve.engine.gguf.library", return_value=lib):
            engine = GgufEngine("model", 512, pipeline=True)
        for budget in (1, 2, 3, 17):
            for stop in range(1, budget + 1):
                lib.reset_mock()
                cancel = threading.Event()
                actual = []
                for token in engine.generate([42], budget, {}, cancel):
                    actual.append(token)
                    if len(actual) == stop:
                        cancel.set()
                self.assertEqual(actual, list(range(7, 7 + stop)))
                self.assertEqual([c.args[1:] for c in lib.gguf_decode.call_args_list],
                                 [(7+i, i+2 < budget) for i in range(stop-1)])
                lib.gguf_begin.assert_called_once()
        engine.close()

    def test_nextn_requires_one_native_layer_and_separate_cache(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "a.gguf"
            path.write_bytes(b"x")
            self.assertEqual(cache_key(path), cache_key(path, False))
            self.assertNotEqual(cache_key(path), cache_key(path, True))
        with patch("serve.gb10.GGUFFile") as gguf:
            for arch in ("minicpm5_moe", "qwen35moe", "qwen4exp"):
                for layers in (0, 1, 2):
                    for width in (1, 2, 8, 9):
                        if arch == "qwen4exp" and layers == 1 and width in (2, 8):
                            continue
                        gguf.return_value.metadata = {"general.architecture": arch, "qwen4exp.nextn_predict_layers": layers}
                        with self.assertRaisesRegex(ValueError, "embedded"):
                            load("model", 8192, spec=width)

    def test_eh_projection_splits_columns_and_preserves_matmul(self):
        import numpy as np
        from nextn_gguf import split_eh
        rng = np.random.default_rng(42)
        for width in (1, 2, 7, 32, 64):
            eh = rng.integers(-32, 32, (width, 2*width))
            e, h = split_eh(eh)
            x, y = rng.integers(-8, 8, (2, width))
            np.testing.assert_array_equal(e @ x + h @ y, eh @ np.concatenate((x, y)))
            with self.assertRaises(ValueError):
                split_eh(eh[:, :-1])

    def test_dialects_and_end_tokens(self):
        self.assertEqual(dialect_for("qwen4exp", protocol="qwen4").name, "qwen4")
        for arch in ("qwen4exp", "qwen35moe", "minicpm5_moe"):
            self.assertIn("<|im_end|>", dialect_for(arch).stop_texts)
        self.assertIn("</s>", dialect_for("minicpm5_moe").stop_texts)


if __name__ == "__main__":
    unittest.main()
