"""MiniCPM5 text ChatML with its own embedded Jinja template and end tokens."""
from serve.models.qwen import Qwen


class MiniCPM5(Qwen):
    name = "minicpm5"
    stop_texts = ("<|im_end|>", "</s>")
    caps = {"supports_system_role": True, "supports_tool_calls": False, "supports_parallel_tool_calls": False,
            "supports_reasoning_effort": False, "supports_preserve_reasoning": False}
    video_pad = video_marker = ""
