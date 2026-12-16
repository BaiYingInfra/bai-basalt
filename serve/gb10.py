"""BaiStudio single-model, loopback-only Basalt service for Linux ARM64."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "tools/convert")]

from gguf_reader import GGUFFile
from model_sections import expand_shards
from tokenizer import Tokenizer
from serve.engine.gguf import GgufEngine, library
from serve.engine.process import ProcessEngine
from serve.handler import serve
from serve.models import chat_protocol, dialect_for
from serve.router import Router
from serve.service import Service

LOG = logging.getLogger("basalt")
BINARY = ROOT / "bin/basalt"


def configure_log():
    LOG.setLevel(logging.INFO)
    sinks = [logging.StreamHandler()]
    path = os.environ.get("BAISTUDIO_ENGINE_LOG")
    if path:
        try:
            if not os.path.isabs(path):
                raise ValueError("relative log path")
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND, 0o600)
            sink = logging.StreamHandler(os.fdopen(fd, "a", encoding="utf-8", buffering=1))
            sinks.append(sink)
        except (ValueError, OSError):
            print("WARN engine log unavailable, using stderr", file=sys.stderr)
    for sink in sinks:
        sink.setFormatter(logging.Formatter("%(asctime)s %(levelname)s run=%(process)d %(message)s"))
        LOG.addHandler(sink)


@contextmanager
def audit(handler):
    request_id = uuid.uuid4().hex[:12]
    start = time.monotonic()
    LOG.info("request=%s start", request_id)
    try:
        yield
    except Exception:
        LOG.error("request=%s interrupted", request_id)
        raise
    finally:
        status = handler.response_code
        LOG.log(logging.INFO if status < 400 else logging.WARNING,
                "request=%s status=%s elapsed_ms=%.0f", request_id, status, 1000 * (time.monotonic() - start))


@contextmanager
def loading():
    start, done = time.monotonic(), threading.Event()

    def heartbeat():
        while not done.wait(5):
            LOG.info("loading elapsed_s=%.0f", time.monotonic() - start)

    threading.Thread(target=heartbeat, daemon=True).start()
    try:
        yield
    finally:
        done.set()


def cache_key(path, mtp=False):
    files = []
    for shard in expand_shards(path):
        st = shard.stat()
        files.append((str(shard.resolve()), st.st_size, st.st_mtime_ns, st.st_ino, st.st_ctime_ns))
    return hashlib.sha256(json.dumps(["nextn-v1" if mtp else "text-v1", files]).encode()).hexdigest()


def pack(path, mtp=False):
    cache = Path.home() / ".cache/BaiStudio/basalt-models"
    cache.mkdir(parents=True, exist_ok=True)
    key = cache_key(path, mtp)
    target = cache / (key + ".basalt")
    with target.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.exists():
            LOG.info("converting GGUF shards to Basalt format")
            cmd = [sys.executable, "-I", "-B", ROOT / "tools/convert/convert.py",
                   "--gguf", path, "--no-vision", "--compat-bf16", "--name", path.stem, "--out", target]
            if mtp:
                from nextn_gguf import export_nextn
                # Scratch lives alongside the cache, never in tmpfs on unified memory.
                with tempfile.TemporaryDirectory(dir=cache) as source:
                    export_nextn(path, Path(source))
                    subprocess.run([*cmd, "--mtp-source", source], check=True)
            else:
                subprocess.run(cmd, check=True)
            if cache_key(path, mtp) != key:
                target.unlink()
                raise RuntimeError("input changed during conversion")
    return target


def expert_floor(kv, slot_limit):
    floor = kv["qwen4exp.block_count"] * kv["qwen4exp.expert_used_count"]
    if slot_limit is not None and slot_limit < floor:
        raise ValueError(f"--expert-slot-limit must be at least {floor} for this model")
    return floor


def expert_options(kv, packed_bytes, available, slot_limit=None):
    # GB10 shares RAM with CUDA. Leave room for dense weights, staging and other
    # processes. Uncached experts can use clean, reclaimable file-backed pages.
    if slot_limit is None and packed_bytes * 2 <= available:
        return []
    layers = kv["qwen4exp.block_count"]
    total = layers * kv["qwen4exp.expert_count"]
    floor = expert_floor(kv, slot_limit)
    slots = max(floor, available * total // (4 * packed_bytes))
    if slot_limit is not None:
        # This limits requested slots of the largest blob. Basalt may pack more
        # physical experts into the same bytes when layers have different quants.
        slots = min(slots, slot_limit, total)
    return ["--mmap-experts", "--expert-cache", str(slots)]


def load(path, context, slot_limit=None, gguf_batch=None, pool_affinity=None, spec=0, pipeline=False, kv_pool=None):
    kv = GGUFFile(path).metadata
    arch = kv.get("general.architecture")
    if arch not in ("qwen4exp", "minicpm5_moe", "qwen35moe"):
        raise ValueError("unsupported GGUF architecture or non-leading shard")
    if kv_pool is not None and (arch != "qwen4exp" or not 1 <= kv_pool <= context):
        raise ValueError("--kv-pool requires qwen4exp and a token count within the context")
    if spec and (arch != "qwen4exp" or kv.get("qwen4exp.nextn_predict_layers") != 1 or spec not in range(2, 9)):
        raise ValueError("--spec requires one embedded qwen4exp next-n layer and a 2..8 token window")
    if pool_affinity is not None and arch != "qwen4exp":
        raise ValueError("--pool-affinity requires the native qwen4exp backend")
    if pipeline and arch == "qwen4exp":
        raise ValueError("--gguf-pipeline requires the libllama CUDA backend")
    if gguf_batch is not None and arch == "qwen4exp":
        raise ValueError("--gguf-batch-size requires the libllama CUDA backend")
    if slot_limit is not None:
        if arch != "qwen4exp":
            raise ValueError("--expert-slot-limit requires the native qwen4exp backend")
        expert_floor(kv, slot_limit)  # Reject invalid settings before a potentially large conversion.
    template = kv["tokenizer.chat_template"]
    dialect = dialect_for(arch, template, chat_protocol(kv))
    tokenizer = Tokenizer.from_metadata(kv)
    renderer = dialect.template(template)
    if arch == "qwen4exp":
        LOG.info("loading backend=basalt arch=%s device=CUDA0", arch)
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(BINARY.parent), env.get("LD_LIBRARY_PATH"))))
        def summarize(line):
            if line.strip() and not line.startswith("basalt load:"):
                print(line.rstrip(), file=sys.stderr, flush=True)

        ProcessEngine.stderr_sink = summarize
        packed = pack(path, mtp=bool(spec))
        options = expert_options(kv, packed.stat().st_size, psutil.virtual_memory().available, slot_limit)
        if "--expert-cache" in options:
            LOG.info("memory-mapped experts requested_slots=%s", options[options.index("--expert-cache") + 1])
        # Omitting the native flag preserves its adaptive worker calibration.
        # The explicit p-cores mode sizes the pool, it does not pin OS threads.
        if spec:
            options.extend(["--suffix-draft", "0"])
        if kv_pool is not None:
            options.extend(["--kv-pool", str(kv_pool)])
        if pool_affinity == "p-cores":
            options.extend(["--pool-affinity", pool_affinity])
        engine = ProcessEngine(str(BINARY), ["--model", str(packed), "--spec", str(spec),
                                             "--max-context", str(context), *options], env=env)
    else:
        LOG.info("loading backend=libllama-cuda arch=%s device=CUDA0", arch)
        engine = GgufEngine(path, context, 512 if gguf_batch is None else gguf_batch, pipeline=pipeline)
    return Service(engine, tokenizer, renderer, model_name="bai-basalt", dialect=dialect,
                   grammar=False, grammar_engine=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--model", type=Path)
    ap.add_argument("--port", type=int, default=18098)
    ap.add_argument("--ctx-size", type=int, default=8192)
    ap.add_argument("--expert-slot-limit", type=int,
                    help="map qwen4exp experts and cap requested largest-blob slots within the shared memory budget")
    ap.add_argument("--kv-pool", type=int, help="hold native KV pages for this many tokens at startup")
    ap.add_argument("--spec", type=int, default=0, choices=(0, *range(2, 9)),
                    help="verification window for an embedded qwen4exp next-n drafter (default off)")
    ap.add_argument("--pool-affinity", choices=("auto", "p-cores"),
                    help="size the native CPU expert pool automatically or from performance cores")
    ap.add_argument("--gguf-pipeline", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--gguf-batch-size", type=int, choices=(512, 1024, 2048),
                    help="prefill chunk size for the libllama CUDA adapter")
    a = ap.parse_args()
    if a.check:
        library()
        subprocess.run([BINARY, "--version"], check=True)
        return
    if not a.model or not 1 <= a.port <= 65535 or not 512 <= a.ctx_size <= 1048576:
        ap.error("invalid model, port or context")
    configure_log()
    stop = threading.Event()
    LOG.info("starting context=%d", a.ctx_size)
    with loading():
        service = load(a.model.resolve(strict=True), a.ctx_size, a.expert_slot_limit, a.gguf_batch_size, a.pool_affinity, a.spec, a.gguf_pipeline, a.kv_pool)
    service.audit = audit
    router = Router([service])
    try:
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
        with serve(router, host="127.0.0.1", port=a.port) as server:
            LOG.info("ready port=%d", a.port)
            try:
                stop.wait()
            finally:
                server.shutdown()
    finally:
        router.stop()
        with service.fifo:
            service.engine.close()
        LOG.info("stopped")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        LOG.error("service failed error=%s", type(error).__name__)
        raise
