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
        LOG.log(
            logging.INFO if status < 400 else logging.WARNING,
            "request=%s status=%s elapsed_ms=%.0f",
            request_id,
            status,
            1000 * (time.monotonic() - start),
        )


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


def cache_key(path):
    files = []
    for shard in expand_shards(path):
        st = shard.stat()
        files.append((str(shard.resolve()), st.st_size, st.st_mtime_ns, st.st_ino, st.st_ctime_ns))
    return hashlib.sha256(json.dumps(["text-v1", files]).encode()).hexdigest()


def pack(path):
    cache = Path.home() / ".cache/BaiStudio/basalt-models"
    cache.mkdir(parents=True, exist_ok=True)
    key = cache_key(path)
    target = cache / (key + ".basalt")
    with target.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.exists():
            LOG.info("converting GGUF shards to Basalt format")
            # The upstream converter publishes its result atomically.
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    ROOT / "tools/convert/convert.py",
                    "--gguf",
                    path,
                    "--no-vision",
                    "--compat-bf16",
                    "--name",
                    path.stem,
                    "--out",
                    target,
                ],
                check=True,
            )
            if cache_key(path) != key:
                target.unlink()
                raise RuntimeError("input changed during conversion")
    return target


def expert_options(kv, packed_bytes, available):
    # GB10 shares RAM with CUDA. Leave room for dense weights, staging and other
    # processes. Uncached experts can use clean, reclaimable file-backed pages.
    if packed_bytes * 2 <= available:
        return []
    layers = kv["qwen4exp.block_count"]
    total = layers * kv["qwen4exp.expert_count"]
    floor = layers * kv["qwen4exp.expert_used_count"]
    slots = max(floor, available * total // (4 * packed_bytes))
    return ["--mmap-experts", "--expert-cache", str(slots)]


DS = ROOT / "deepseek"
DS_PY = DS / "python/bin/python3"


def metadata(path):
    from model_file import ModelFile

    return json.loads(ModelFile(str(path)).read("meta"))


def ds_pack(first, kv):
    import shutil

    shards = expand_shards(first)
    if first != shards[0] or len(shards) != 6:
        raise ValueError("select the first DeepSeek V4.1 Flash 1214 UD-IQ2_XXS GGUF shard")
    override = os.getenv("BAI_BASALT_DEEPSEEK_PACK")
    if override:
        target = Path(override).resolve(strict=True)
    else:
        draft = first.with_name("dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf")
        cache = Path.home() / ".cache/BaiStudio/basalt-models"
        cache.mkdir(parents=True, exist_ok=True)

        def key():
            st = draft.stat()
            return hashlib.sha256(
                f"ds41-v1:{cache_key(first)}:{st.st_size}:{st.st_mtime_ns}:{st.st_ino}:{st.st_ctime_ns}".encode()
            ).hexdigest()

        digest = key()
        folder = cache / digest
        target = folder / "model.basalt"
        with (cache / (digest + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not target.exists():
                if shutil.disk_usage(cache).free < 166 * 2**30:
                    raise ValueError(
                        "DeepSeek conversion needs 166 GiB free. Pass an existing .basalt via --model or BAI_BASALT_DEEPSEEK_PACK"
                    )
                LOG.info("converting DeepSeek GGUF with external Engram and DSpark")
                with tempfile.TemporaryDirectory(dir=cache) as tmp:
                    out = Path(tmp) / "pack"
                    out.mkdir()
                    (out / "model.basalt.engram.gguf").symlink_to(shards[-1])
                    subprocess.run(
                        [
                            DS_PY,
                            "-IBu",
                            DS / "tools/convert/convert.py",
                            "--gguf",
                            first,
                            "--no-vision",
                            "--external-engram",
                            "--dspark",
                            draft,
                            "--out",
                            out / "model.basalt",
                        ],
                        check=True,
                    )
                    if key() != digest:
                        raise RuntimeError("model changed during conversion")
                    out.rename(folder)
    packed = metadata(target)["gguf_kv"]
    if any(
        packed[k] != kv[k]
        for k in ("general.architecture", "general.name", "general.file_type", "deepseek41.expert_used_count")
    ) or not Path(str(target) + ".engram.gguf").samefile(shards[-1]):
        raise ValueError("DeepSeek cache does not match input")
    return target


def deepseek(path, context, port):
    from model_file import ModelFile

    pack = ModelFile(str(path))
    meta = json.loads(pack.read("meta"))
    if meta["gguf_kv"]["deepseek41.expert_used_count"] != 6 or "dspark/gguf" not in pack.names():
        raise ValueError("expected Top-6 DeepSeek 1214 with DSpark")
    table = meta.get("engram", {})
    if (
        "external_offset" in table
        and Path(str(path) + ".engram.gguf").stat().st_size != table["external_offset"] + table["bytes"]
    ):
        raise ValueError("invalid Engram sidecar")
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(ROOT / "bin"), env.get("LD_LIBRARY_PATH"))))
    LOG.info("starting backend=deepseek41 device=CUDA0 Top-6")
    os.chdir(DS)
    os.execve(
        DS_PY,
        [
            DS_PY,
            "-IBu",
            DS / "serve/server.py",
            "--model",
            path,
            "--engine-bin",
            DS / "bin/basalt",
            "--alias",
            "bai-basalt",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--health-loading",
            "503",
            "--vision",
            "off",
            "--max-running",
            "1",
            "--reasoning-effort",
            "none",
            "--max-context",
            str(context),
            "--spec",
            "6",
            "--prompt-cache",
            "0",
            "--ram-reserve-mib",
            "12288",
            "--vram-reserve-mib",
            "12288",
            "--diag-tier-vram",
            "172",
            "--diag-tier-ram",
            "12",
        ],
        env,
    )


def load(path, context, port):
    native = path.suffix.lower() == ".basalt"
    kv = metadata(path)["gguf_kv"] if native else GGUFFile(path).metadata
    if kv.get("general.architecture") == "deepseek41":
        deepseek(path if native else ds_pack(path, kv), context, port)
    if native and kv.get("general.architecture") != "qwen4exp":
        raise ValueError("unsupported Basalt architecture")
    arch = kv.get("general.architecture")
    if arch not in ("qwen4exp", "minicpm5_moe", "qwen35moe"):
        raise ValueError("unsupported GGUF architecture or non-leading shard")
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
        packed = path if native else pack(path)
        options = expert_options(kv, packed.stat().st_size, psutil.virtual_memory().available)
        if options:
            LOG.info("memory-mapped experts requested_slots=%s", options[-1])
        engine = ProcessEngine(
            str(BINARY), ["--model", str(packed), "--spec", "0", "--max-context", str(context), *options], env=env
        )
    else:
        LOG.info("loading backend=libllama-cuda arch=%s device=CUDA0", arch)
        engine = GgufEngine(path, context)
    return Service(
        engine, tokenizer, renderer, model_name="bai-basalt", dialect=dialect, grammar=False, grammar_engine=False
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--model", type=Path)
    ap.add_argument("--port", type=int, default=18098)
    ap.add_argument("--ctx-size", type=int, default=8192)
    a = ap.parse_args()
    if a.check:
        print("bai-basalt 0.8.0 (GB10) | Qwen4, Qwen3.8, MiniCPM5, Qwen3.6, DeepSeek V4.1 Flash 1214", flush=True)
        subprocess.run([DS / "bin/basalt", "--version"], check=True)
        subprocess.run([DS_PY, "-IB", DS / "serve/server.py", "--help"], stdout=subprocess.DEVNULL, check=True)
        library()
        subprocess.run([BINARY, "--version"], check=True)
        return
    if not a.model or not 1 <= a.port <= 65535 or not 512 <= a.ctx_size <= 1048576:
        ap.error("invalid model, port or context")
    configure_log()
    stop = threading.Event()
    LOG.info("starting context=%d", a.ctx_size)
    with loading():
        service = load(a.model.resolve(strict=True), a.ctx_size, a.port)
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
