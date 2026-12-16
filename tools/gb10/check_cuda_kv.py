"""Single-request GB10 CUDA KV scheduling comparison, one server per sample."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

from check_startup import launch_code, run
from check_tiers import counters, decode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("base", "candidate", "model", "out", "bench"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--spec", type=int, default=0, choices=(0, 4))
    parser.add_argument("--adaptive", action="store_true", help="allow expert swaps (off for fixed-placement comparisons)")
    parser.add_argument("--skip-short-park", action="store_true", help="both arms skip saving sessions below 1024 tokens")
    parser.add_argument("--baseline-floor", type=int, default=0)
    parser.add_argument("--floor", type=int, default=8192)
    parser.add_argument("--order", choices=("ABBA", "AB", "B"), default="ABBA")
    args = parser.parse_args()
    sys.path.insert(0, str(args.bench.resolve()))
    args.out.mkdir(exist_ok=False)
    for i, arm in enumerate(args.order, 1):
        # Avoid launching another model during sustained system-wide memory stalls.
        for _ in range(60):
            if float(re.search(r"full avg10=([0-9.]+)", Path("/proc/pressure/memory").read_text())[1]) < 10:
                break
            time.sleep(3)
        else:
            raise RuntimeError("sustained memory pressure on host")
        package = args.base if arm == "A" else args.candidate
        floor = args.baseline_floor if arm == "A" else args.floor
        binary = hashlib.sha256((package / "bin/basalt").read_bytes()).hexdigest()
        available = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1])
        if available < 48 * 1024**2:
            raise RuntimeError("insufficient unified memory headroom")
        log = args.out / f"{i}{arm}.log"
        row = dict(trial=i, arm=arm, model=args.model.name, binary=binary, context=262144,
                   spec=args.spec, floor=floor, adaptive=args.adaptive, available_kib=available)
        flags = ["--spec", str(args.spec)]
        if floor:
            flags.extend(["--kv-pool", str(floor)])
        code = launch_code(4096, int(args.adaptive), "p-cores", skip_short_park=args.skip_short_park)
        row["park_min_tokens"] = 1024 if args.skip_short_park else 0
        before = counters()

        def request(url):
            start = counters()
            row["decode"] = decode(url, 139)
            row["pressure"] = {k: v - start[k] for k, v in counters().items()}
            if row["decode"]["generated_tokens"] != 512:
                raise RuntimeError("incomplete decode")

        row.update(run(package, args.model, log, start_code=code, context=row["context"], launcher_args=flags,
                       after_chat=request))
        row["total_pressure"] = {k: v - before[k] for k, v in counters().items()}
        text = log.read_text()
        if "starting context=262144" not in text or "affinity: p-cores" not in text:
            raise RuntimeError("wrong launch parameters")
        if (floor and f"--kv-pool {floor} tokens:" not in text) or (not floor and "--kv-pool " in text):
            raise RuntimeError("unexpected KV pool reservation")
        row["placement"] = re.search("experts live in VRAM .*", text)[0]
        if args.spec:
            row["drafts"] = re.findall(r"drafts accepted (\d+) of (\d+)", text)[-1]
            if not int(row["drafts"][1]):
                raise RuntimeError("no verified drafts")
        lines = text.rsplit(" start\n", 1)[-1]
        row["growth"] = re.findall(r"elastic KV: (\d+) cells backed \(\+([\d.]+) MiB\).*? in ([\d.]+) ms", lines)
        row["park"] = re.findall(r"outgoing conversation of (\d+) tokens went to RAM \(([\d.]+) MiB\) in ([\d.]+) ms", lines)
        row["trims"] = re.findall(r"elastic KV: (\d+) -> (\d+) cells backed.*? in ([\d.]+) ms", lines)
        if args.skip_short_park and "went to RAM" in text:
            raise RuntimeError("unexpected short conversation transfer")
        if not row["growth"]:
            raise RuntimeError("no long prompt KV evidence")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
