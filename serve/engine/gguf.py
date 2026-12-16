"""One CUDA GGUF context behind the Basalt Engine protocol. Service owns admission."""
from __future__ import annotations

import ctypes as C
import os
import time
from pathlib import Path

from serve.engine.errors import EngineError, EngineStartError
from serve.prompt import PromptText


def library():
    lib = C.CDLL(str(Path(__file__).resolve().parents[2] / "bin/libbasalt_gguf.so"))
    ptr, i, f = C.c_void_p, C.c_int, C.c_float
    lib.gguf_open.argtypes = [C.c_char_p, C.c_uint32, C.c_uint32]
    lib.gguf_open.restype = ptr
    lib.gguf_close.argtypes = [ptr]
    lib.gguf_close.restype = None
    lib.gguf_begin.argtypes = [ptr, f, i, f, f, f, f, f, C.c_uint32]
    lib.gguf_begin.restype = C.c_bool
    lib.gguf_step.argtypes = [ptr, C.POINTER(C.c_int32), i, C.c_bool]
    lib.gguf_step.restype = i
    lib.gguf_decode.argtypes = [ptr, C.c_int32, C.c_bool]
    lib.gguf_decode.restype = i
    return lib


class GgufEngine:
    batch = 0

    def __init__(self, path, context, batch_size=512, *, pipeline=False):
        if batch_size not in (512, 1024, 2048):
            raise ValueError("invalid GGUF prefill batch size")
        self.pipeline = pipeline
        self.prefill_batch = min(batch_size, context)
        self.model_path, self.max_context = str(path), context
        self.last, self.info = {}, {"backend": "libllama-cuda"}
        self.lib = library()
        self.handle = self.lib.gguf_open(os.fsencode(path), context, self.prefill_batch)
        if not self.handle:
            raise EngineStartError("GGUF CUDA model or context initialization failed")

    def close(self):
        if self.handle:
            self.lib.gguf_close(self.handle)
            self.handle = None

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stamps=None):
        if embeddings:
            raise EngineError("this GGUF backend accepts text only")
        if isinstance(ids, PromptText):
            ids, max_new = ids.resolve(max_new, self.max_context)
        if not ids or len(ids) + max_new > self.max_context:
            raise EngineError("invalid prompt length or generation limit")
        if stamps is not None:
            stamps.setdefault("admitted", time.time())
        start = time.monotonic()
        get = (sampling or {}).get
        if not self.lib.gguf_begin(self.handle, get("temperature", 0), get("top_k", 0), get("top_p", 1),
                                   get("min_p", 0), get("repetition_penalty", 1), get("frequency_penalty", 0),
                                   get("presence_penalty", 0), get("seed", -1)):
            raise EngineError("GGUF sampler initialization failed")

        def step(tokens, sample=True):
            array = (C.c_int32 * len(tokens))(*tokens)
            token = self.lib.gguf_step(self.handle, array, len(tokens), sample)
            if token < 0:
                raise EngineError("GGUF decode failed")
            return token

        count, first = 0, None
        try:
            batch = self.prefill_batch
            for offset in range(0, len(ids), batch):
                if cancel.is_set():
                    return
                token = step(ids[offset:offset + batch], offset + batch >= len(ids))
            first = time.monotonic()
            while count < max_new and not cancel.is_set():
                count += 1
                yield token
                if count < max_new and not cancel.is_set():
                    token = self.lib.gguf_decode(self.handle, token, self.pipeline and count + 1 < max_new)
                    if token < 0:
                        raise EngineError("GGUF decode failed")
        finally:
            end = time.monotonic()
            self.last = {"prompt_tokens": len(ids), "generated": count,
                         "prompt_ms": ((first or end) - start) * 1000, "decode_ms": (end - (first or end)) * 1000}
