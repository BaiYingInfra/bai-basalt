"""BaiStudio single-model, loopback-only Basalt service for Linux ARM64."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import signal
import struct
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


def cache_key(path, draft=None, projector=None):
    files = []
    inputs = expand_shards(path)
    if draft is not None and draft != path:
        inputs.append(draft)
    if projector:
        inputs.append(projector)
    for shard in inputs:
        st = shard.stat()
        files.append((str(shard.resolve()), st.st_size, st.st_mtime_ns, st.st_ino, st.st_ctime_ns))
    kind = "nextn-v1" if draft else "text-v1"
    return hashlib.sha256(json.dumps([kind + ("-vision" if projector else ""), files]).encode()).hexdigest()


def conversion_cache(cache_dir):
    cache = Path.home() / ".cache/BaiStudio/basalt-models" if cache_dir is None else cache_dir.expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    return cache


def pack(path, draft=None, projector=None, *, cache_dir=None):
    cache = conversion_cache(cache_dir)
    key = cache_key(path, draft, projector)
    target = cache / (key + ".basalt")
    with target.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.exists():
            cmd = [
                sys.executable, "-IB", ROOT / "tools/convert/convert.py", "--gguf", path,
                "--compat-bf16", "--name", path.stem, "--out", target,
            ]
            cmd.extend(["--mmproj", projector] if projector else ["--no-vision"])
            LOG.info("converting GGUF shards to Basalt format")
            if draft:
                from nextn_gguf import export_nextn

                with tempfile.TemporaryDirectory(dir=cache) as source:
                    export_nextn(draft, Path(source))
                    subprocess.run([*cmd, "--mtp-source", source], check=True)
            else:
                subprocess.run(cmd, check=True)
            if cache_key(path, draft, projector) != key:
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


def ds_pack(first, kv, *, cache_dir=None):
    import shutil

    shards = expand_shards(first)
    if first != shards[0] or len(shards) != 6:
        raise ValueError("select the first DeepSeek V4.1 Flash 1214 UD-IQ2_XXS GGUF shard")
    override = os.getenv("BAI_BASALT_DEEPSEEK_PACK")
    if override:
        target = Path(override).resolve(strict=True)
    else:
        draft = first.with_name("dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf")
        cache = conversion_cache(cache_dir)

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
    env = server_env()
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


MTP = {"mtp/dense", "mtp/dense.index", "mtp/experts"}


def projector_source(path, kv, explicit, required):
    candidates = [explicit] if explicit else [
        path.with_name(name) for name in ("mmproj-BF16.gguf", "mmproj-F16.gguf", "mmproj.gguf")
    ]
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            gguf = GGUFFile(candidate)
        except (ValueError, struct.error, OverflowError) as error:
            if explicit:
                raise ValueError(f"invalid mmproj: {candidate.name}") from error
            LOG.warning("invalid mmproj: %s", candidate.name)
            continue
        meta = gguf.metadata
        size = candidate.stat().st_size
        reader_ok = gguf.tensors and all(
            t.expected_bytes() and gguf.data_start + t.offset + t.expected_bytes() <= size for t in gguf.tensors
        )
        if (reader_ok and meta.get("general.architecture") == "clip" and meta.get("clip.has_vision_encoder")
                and meta.get("clip.projector_type") == "qwen3vl_merger"
                and kv.get("general.name") and meta.get("general.name") == kv["general.name"]
                and kv.get("qwen4exp.embedding_length")
                and meta.get("clip.vision.projection_dim") == kv["qwen4exp.embedding_length"]):
            return candidate.absolute()
        LOG.warning("incompatible mmproj: %s", candidate.name)
    if required or explicit:
        raise ValueError("missing or incompatible Qwen4 mmproj; supply a matching --mmproj GGUF")
    return None


def server_env():
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(BINARY.parent), env.get("LD_LIBRARY_PATH"))))
    return env


def qwen_server(model, context, port, window, visual, options):
    settings = {
        "max-context": context, "max-running": 8, "kv-pool": "full", "kv": "int8",
        "resident-budget-gib": 6, "ple-io": "ram", "reasoning-effort": "none",
        "spec": window, "suffix-draft": 0, "vision": "dynamic" if visual else "off",
        **options,
    }
    argv = [sys.executable, "-IBu", ROOT / "serve/server.py", "--model", model,
            "--engine-bin", BINARY, "--alias", "bai-basalt", "--host", "127.0.0.1",
            "--port", str(port), "--health-loading", "503"]
    for key, value in settings.items():
        argv.extend(["--" + key, str(value)])
    os.execve(sys.executable, argv, server_env())


def load(path, context, port, spec=None, *, vision="auto", mmproj=None, cache_dir=None, options=None):
    from model_file import ModelFile

    native = path.suffix.lower() == ".basalt"
    kv = metadata(path)["gguf_kv"] if native else GGUFFile(path).metadata
    arch = kv.get("general.architecture")
    qwen = arch == "qwen4exp" and kv.get("general.name", "").startswith("Qwen4-")
    if not native and arch == "qwen4exp" and kv.get("split.no", 0) != 0:
        raise ValueError("select the first GGUF shard")
    if not qwen and (options or mmproj or vision == "dynamic"):
        raise ValueError("multimodal and extended serving options require Qwen4")
    if mmproj and (native or vision == "off"):
        raise ValueError("--mmproj requires GGUF input with vision enabled")
    if arch == "deepseek41":
        if spec not in (None, 6):
            raise ValueError("DeepSeek 1214 requires --spec 6 (DSpark)")
        deepseek(path if native else ds_pack(path, kv, cache_dir=cache_dir), context or 8192, port)
    if native and arch != "qwen4exp":
        raise ValueError("unsupported Basalt architecture")
    if arch not in ("qwen4exp", "minicpm5_moe", "qwen35moe"):
        raise ValueError("unsupported GGUF architecture or non-leading shard")
    projector = None
    visual = False
    sections = set(ModelFile(str(path)).names()) if native else set()
    if qwen and vision != "off":
        if native:
            visual = "vision/mmproj" in sections
            if vision == "dynamic" and not visual:
                raise ValueError("missing vision/mmproj section; convert from the original GGUF")
        else:
            projector = projector_source(path, kv, mmproj, vision == "dynamic")
            visual = projector is not None
            if visual:
                LOG.info("vision projector=%s", projector.name)
    context = context or (262144 if visual else 8192)
    window = (6 if visual else 0) if spec is None else spec
    draft = None
    if window >= 2:
        if arch != "qwen4exp":
            raise ValueError("--spec requires a Qwen4 MTP model or DeepSeek 1214")
        if native:
            if spec is None and not sections.intersection(MTP):
                window = 0
        else:
            from nextn_gguf import draft_source

            draft = draft_source(path, kv, required=spec is not None)
            if draft is None:
                window = 0
            else:
                LOG.info("MTP source=%s", "embedded" if draft == path else draft.name)
    else:
        window = 0
    if arch == "qwen4exp":
        packed = path if native else pack(path, draft, projector, cache_dir=cache_dir)
        if window or visual:
            if not native:
                sections = set(ModelFile(str(packed)).names())
            if visual and "vision/mmproj" not in sections:
                raise ValueError("missing vision/mmproj in cached model")
            if window:
                if not MTP.issubset(sections):
                    raise ValueError("missing MTP sections: pass the original Qwen4 GGUF first shard with --spec")
                LOG.info("MTP sections present, verify-window=%d", window)
        if visual or options:
            qwen_server(packed, context, port, window, visual, options or {})
    template = kv["tokenizer.chat_template"]
    dialect = dialect_for(arch, template, chat_protocol(kv))
    tokenizer = Tokenizer.from_metadata(kv)
    renderer = dialect.template(template)
    if arch == "qwen4exp":
        LOG.info("loading backend=basalt arch=%s device=CUDA0", arch)
        env = server_env()

        def summarize(line):
            if line.strip() and not line.startswith("basalt load:"):
                print(line.rstrip(), file=sys.stderr, flush=True)

        ProcessEngine.stderr_sink = summarize
        options = expert_options(kv, packed.stat().st_size, psutil.virtual_memory().available)
        if options:
            LOG.info("memory-mapped experts requested_slots=%s", options[-1])
        if window:
            # Prompt lookup can widen the requested verification window.
            options.extend(["--suffix-draft", "0"])
        engine = ProcessEngine(
            str(BINARY), ["--model", str(packed), "--spec", str(window), "--max-context", str(context), *options], env=env
        )
    else:
        LOG.info("loading backend=libllama-cuda arch=%s device=CUDA0", arch)
        engine = GgufEngine(path, context)
    return Service(
        engine, tokenizer, renderer, model_name="bai-basalt", dialect=dialect, grammar=False, grammar_engine=False
    )


def main():
    from serve.config import kv_pool_setting

    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--model", type=Path)
    ap.add_argument("--cache-dir", type=Path,
                    help="GGUF conversion cache directory (default: ~/.cache/BaiStudio/basalt-models)")
    ap.add_argument("--port", type=int, default=18098)
    ap.add_argument("--ctx-size", "--max-context", type=int, help="default 262144 with vision, 8192 for text")
    ap.add_argument("--host", choices=["127.0.0.1"])
    ap.add_argument("--alias", choices=["bai-basalt"])
    ap.add_argument("--vision", choices=["auto", "dynamic", "off"], default="auto")
    ap.add_argument("--mmproj", type=Path)
    group = ap.add_argument_group("Qwen4 native serving")
    group.add_argument("--max-running", type=int, metavar="N", choices=range(1, 65))
    group.add_argument("--kv-pool", type=kv_pool_setting)
    group.add_argument("--kv", choices=["int8", "fp16", "nvfp4", "k8v4", "k8v5"])
    group.add_argument("--resident-budget-gib", type=float)
    group.add_argument("--ple-io", choices=["direct", "ram"])
    group.add_argument("--reasoning-effort", choices=["none", "low", "medium", "high", "xhigh", "max"])
    group.add_argument("--suffix-draft", type=int)
    ap.add_argument("--spec", type=int, choices=range(9),
                    help="Qwen4 MTP window 2..8 (auto 6 with vision and MTP, 0/1 off); DeepSeek 1214 uses 6")
    a = ap.parse_args()
    if a.check:
        print("bai-basalt 0.8.3 (GB10) | Qwen4, Qwen3.8, MiniCPM5, Qwen3.6, DeepSeek V4.1 Flash 1214", flush=True)
        subprocess.run([DS / "bin/basalt", "--version"], check=True)
        subprocess.run([DS_PY, "-IB", DS / "serve/server.py", "--help"], stdout=subprocess.DEVNULL, check=True)
        library()
        subprocess.run(
            [sys.executable, "-IB", "-c",
             "import ctypes, sys; [ctypes.CDLL(p) for p in sys.argv[1:]]",
             BINARY.parent / "libavformat.so.62", BINARY.parent / "libswscale.so.9"],
            env=server_env(), check=True,
        )
        subprocess.run([BINARY, "--version"], check=True)
        return
    budget = a.resident_budget_gib
    if budget is not None and not (math.isfinite(budget) and budget > 0):
        ap.error("--resident-budget-gib must be positive and finite")
    if a.suffix_draft is not None and a.suffix_draft < 0:
        ap.error("--suffix-draft must be nonnegative")
    if not a.model or not 1 <= a.port <= 65535 or (a.ctx_size is not None and not 512 <= a.ctx_size <= 1048576):
        ap.error("invalid model, port or context")
    configure_log()
    stop = threading.Event()
    options = {key.replace("_", "-"): value for key, value in vars(a).items()
               if key in ("max_running", "kv_pool", "kv", "resident_budget_gib", "ple_io",
                          "reasoning_effort", "suffix_draft") and value is not None}
    LOG.info("starting context=%s", a.ctx_size or "auto")
    with loading():
        service = load(a.model.resolve(strict=True), a.ctx_size, a.port, a.spec,
                       vision=a.vision, mmproj=a.mmproj, cache_dir=a.cache_dir, options=options)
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
