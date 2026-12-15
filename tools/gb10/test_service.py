"""CPU-only properties of the GGUF service boundary."""
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from serve.gb10 import GgufEngine, cache_key, dialect_for, expert_options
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
        lib.gguf_step.return_value = 42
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
            self.assertEqual([i for c in calls for i in c.args[1]], prompt + [42, 42])
            self.assertEqual(sum(c.args[-1] for c in calls), 3)
        with self.assertRaises(EngineError):
            list(engine.generate(prompt, 4, {}, cancel))
        cancel.set()
        lib.reset_mock()
        self.assertEqual(list(engine.generate(prompt, 1, {}, cancel)), [])
        lib.gguf_step.assert_not_called()
        engine.close()
        engine.close()
        lib.gguf_close.assert_called_once()

    def test_dialects_and_end_tokens(self):
        self.assertEqual(dialect_for("qwen4exp", protocol="qwen4").name, "qwen4")
        for arch in ("qwen4exp", "qwen35moe", "minicpm5_moe"):
            self.assertIn("<|im_end|>", dialect_for(arch).stop_texts)
        self.assertIn("</s>", dialect_for("minicpm5_moe").stop_texts)


if __name__ == "__main__":
    unittest.main()
