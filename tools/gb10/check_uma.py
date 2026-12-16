"""One fresh process per ABBA sample, after a quiet GB10 interval."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

import psutil

from check_startup import chat, launch_code, run
from check_tiers import counters, decode


def smi(query):
    return subprocess.check_output(["nvidia-smi", "--query-" + query,
                                    "--format=csv,noheader,nounits"], text=True, timeout=10).splitlines()


def activity():
    gpu = {int(pid) for pid in smi("compute-apps=pid")}
    result = {}
    for p in psutil.process_iter(["pid", "name", "cpu_times", "memory_info"], ad_value=None):
        if p.pid not in gpu and p.info["name"] not in ("baidec", "llama-server", "basalt"):
            continue
        cpu, mem = p.info["cpu_times"], p.info["memory_info"]
        if cpu and mem:
            result[p.pid] = (cpu.user + cpu.system, mem.rss)
    # The launcher can spawn a CUDA child while nvidia-smi samples.
    # Enumerate descendants after collecting both process lists.
    for child in psutil.Process().children(recursive=True):
        result.pop(child.pid, None)
    return result


def busy(old, now, elapsed):
    for pid, (cpu, rss) in now.items():
        if pid not in old or cpu - old[pid][0] > 0.3 * elapsed or rss - old[pid][1] > 256 << 20:
            return True
    return False


def quiet():
    window = []
    old, start = activity(), time.monotonic()
    psutil.cpu_percent()
    while len(window) < 5:
        time.sleep(1)
        now, end = activity(), time.monotonic()
        util = int(smi("gpu=utilization.gpu")[0])
        cpu = psutil.cpu_percent()
        psi = float(re.search(r"full avg10=([0-9.]+)", Path("/proc/pressure/memory").read_text())[1])
        mib = psutil.virtual_memory().available >> 20
        if util <= 10 and cpu <= 20 and psi <= 1 and mib >= 52 * 1024 and not busy(old, now, end - start):
            window.append([util, cpu, psi, mib])
        else:
            window.clear()
        old, start = now, end
    return window, old


def observe(stop, flags, old):
    start = time.monotonic()
    while not stop.wait(1):
        try:
            now, end = activity(), time.monotonic()
        except Exception:
            flags.append("monitor error")
            return
        if busy(old, now, end - start):
            flags.append("external activity")
            return
        old, start = now, end


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "candidate", "model", "out", "bench"):
        ap.add_argument(key, type=Path)
    ap.add_argument("--native", action="store_true")
    ap.add_argument("--spec", choices=(0, 4), type=int, default=0)
    ap.add_argument("--wide", action="store_true", help="test 1024-token chunks and greedy pre-submission on B")
    args = ap.parse_args()
    if (args.native and args.wide) or (args.spec and not args.native):
        ap.error("native and libllama options cannot be mixed")
    sys.path.insert(0, str(args.bench.resolve()))
    args.out.mkdir(exist_ok=False)
    flags, context, code = [], 8192, None
    if args.native:
        flags = ["--kv-pool", "8192", "--spec", str(args.spec)]
        context, code = 262144, launch_code(4096, 0, "p-cores")
    binary = "bin/basalt" if args.native else "bin/libbasalt_gguf.so"
    digests = {arm: hashlib.sha256((pkg / binary).read_bytes()).hexdigest()
               for arm, pkg in zip("AB", (args.base, args.candidate))}
    for trial, arm in enumerate("ABBA", 1):
        package = args.base if arm == "A" else args.candidate
        if args.wide:
            flags = ["--gguf-batch-size", "1024", "--gguf-pipeline"] if arm == "B" else []
        for attempt in range(1, 5):
            log = args.out / f"{trial}{arm}-{attempt}.log"
            idle, old = quiet()
            row = dict(trial=trial, arm=arm, attempt=attempt, idle=idle, model=args.model.name,
                       binary=digests[arm], context=context, flags=flags, interference=[])
            before = counters()

            def request(url):
                start = counters()
                row["decode"] = decode(url, 139 if args.native else 128)
                row["pressure"] = {k: v - start[k] for k, v in counters().items()}
                if row["decode"]["generated_tokens"] != 512:
                    raise RuntimeError("incomplete decode")
                # Verify that an intervening long generation did not corrupt the previous session.
                answer, _, _ = chat(url, "Green. " * 320 + "What is 8 minus 3? Answer in one digit.")
                if answer.strip() != "5":
                    raise RuntimeError("wrong answer after context switch")
                row["resumed"] = answer.strip()

            stop = threading.Event()
            monitor = threading.Thread(target=observe, args=(stop, row["interference"], old))
            monitor.start()
            try:
                row.update(run(package, args.model, log, start_code=code, context=context, launcher_args=flags,
                               after_chat=request))
            finally:
                stop.set()
                monitor.join()
            row["total_pressure"] = {k: v - before[k] for k, v in counters().items()}
            text = log.read_text()
            if args.native:
                if "--kv-pool 8192 tokens:" not in text or "affinity: p-cores" not in text:
                    raise RuntimeError("wrong reservation or pool")
                row["placement"] = re.search("experts live in VRAM .*", text)[0]
                # The third request is the cold long prompt.
                long_req = text.rsplit(" start\n", 2)[-2]
                row["park"] = re.findall(r"outgoing conversation of (\d+) tokens went to RAM \(([\d.]+) MiB\) in ([\d.]+) ms", long_req)
                row["runs"] = re.findall(r"packed expert staging: (\d+) jobs in (\d+) runs", long_req)
                row["hits"] = re.findall(r"(\d+) hits / (\d+) lookups", long_req)
                if args.spec:
                    row["drafts"] = re.findall(r"drafts accepted (\d+) of (\d+)", long_req)[-1]
                    if not int(row["drafts"][1]):
                        raise RuntimeError("no drafts verified")
            elif "loading backend=libllama-cuda" not in text:
                raise RuntimeError("wrong CUDA backend")
            print(json.dumps(row), flush=True)
            if not row["interference"]:
                break
        else:
            raise RuntimeError("host still busy")


if __name__ == "__main__":
    main()
