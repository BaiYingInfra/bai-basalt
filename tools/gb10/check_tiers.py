"""Single-session placement experiment. Run from the BaiStudio checkout on GB10."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from check_startup import launch_code, run

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_file import ModelFile


def read_io(proc):
    matches = []
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat.read_text().split()
        except (OSError, UnicodeError):
            continue
        if len(fields) > 3 and fields[1] == "(basalt)" and fields[3] == str(proc.pid):
            matches.append(stat.parent)
    child, = matches
    io = dict(line.split(": ") for line in (child / "io").read_text().splitlines())
    return dict(ready_read_bytes=int(io["read_bytes"]), ready_majflt=int((child / "stat").read_text().split()[11]))


def decode(url, records=8):
    from bench_peak_concurrency import build_synthetic_prompt, chat_stream_timed, evaluate_full_concurrency_decode
    prompt = build_synthetic_prompt(records, "WAVE-gb10-1")
    stream = chat_stream_timed(base_url=url, model="bai-basalt", max_tokens=512, think_style="llama",
                               messages=[dict(role="user", content=prompt)])
    metrics = evaluate_full_concurrency_decode(streams=[stream], concurrency=1)
    if not metrics["valid_full_concurrency"] or not stream["content"] or stream["finish_reason"] not in ("stop", "length"):
        raise RuntimeError((stream["err"], stream["finish_reason"], metrics))
    if stream["cached_tokens"] or not stream["prompt_tokens"] or not stream["client_dec_tps"]:
        raise RuntimeError("expected a cold prompt and a measurable decode interval")
    values = {k: stream[k] for k in ("prompt_tokens", "cached_tokens", "client_pp_tps", "generated_tokens",
                                      "event_count", "client_gen_s", "client_dec_tps", "ttft_s", "finish_reason")}
    values["sha256"] = hashlib.sha256(stream["content"].encode()).hexdigest()
    return values


def cold_experts(pack):
    check = subprocess.run(["fuser", "-s", str(pack)], capture_output=True)
    if check.returncode != 1 or check.stderr:
        raise RuntimeError("pack busy or cannot check users")
    offset, length = ModelFile(str(pack)).section("experts")
    with pack.open("rb") as f:
        os.posix_fadvise(f.fileno(), offset, length, os.POSIX_FADV_DONTNEED)


def counters():
    vm = dict(line.split() for line in Path("/proc/vmstat").read_text().splitlines())
    psi = Path("/proc/pressure/memory").read_text().splitlines()[1]
    return dict(compact_stall=int(vm["compact_stall"]), full_us=int(psi.split("total=")[1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("package", "model", "output"):
        ap.add_argument(key, type=Path)
    change = ap.add_mutually_exclusive_group(required=True)
    change.add_argument("--slots", type=int, default=4096)
    change.add_argument("--candidate", type=Path)
    change.add_argument("--adaptive", action="store_true")
    change.add_argument("--p-cores", action="store_true")
    ap.add_argument("--order", choices=("AB", "ABBA"), default="ABBA")
    ap.add_argument("--cadence", type=int, help="candidate decode windows between expert re-rankings")
    ap.add_argument("--spec", type=int, choices=range(2, 9), help="candidate embedded MTP window")
    ap.add_argument("--fixed-pool", action="store_true", help="use adaptive p-cores in both candidate runs")
    ap.add_argument("--cold-pack", type=Path)
    ap.add_argument("--bench-dir", type=Path)
    ap.add_argument("--records", type=int, default=8)
    args = ap.parse_args()
    if args.cadence is not None and (not args.fixed_pool or args.cadence < 1 or args.spec):
        ap.error("--cadence requires a fixed pool, a positive interval and speculation off")
    if args.spec and not args.fixed_pool:
        ap.error("--spec requires --fixed-pool")
    if args.fixed_pool and not args.candidate:
        ap.error("--fixed-pool requires --candidate")
    if args.slots <= 0:
        ap.error("slots must be positive")
    if args.bench_dir:
        sys.path.insert(0, str(args.bench_dir.resolve()))
    args.output.mkdir(parents=True, exist_ok=False)
    packages = {"A": args.package, "B": args.candidate or args.package}
    binaries = {p: hashlib.sha256((p / "bin/basalt").read_bytes()).hexdigest() for p in set(packages.values())}

    placements = {}
    for i, arm in enumerate(args.order, 1):
        package = packages[arm]
        binary = binaries[package]
        adapt = int(args.fixed_pool or args.p_cores or (args.adaptive and arm == "B"))
        if args.cadence and arm == "B":
            adapt = args.cadence
        count = 4096 if arm == "A" else args.slots
        log = args.output / f"{i}{arm}.log"
        if args.cold_pack:
            cold_experts(args.cold_pack)
        mem = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1])
        if mem < 48 * 1024**2:
            raise RuntimeError("insufficient headroom for experiment")
        row = dict(arm=arm, trial=i, model=args.model.name, binary=binary, requested=count,
                   available_kib=mem, cold=bool(args.cold_pack), adapt=adapt)
        before = counters()

        def ready(proc):
            row.update(read_io(proc))
            row["system_delta"] = {k: v - before[k] for k, v in counters().items()}

        affinity = "p-cores" if args.fixed_pool or (args.p_cores and arm == "B") else None
        row["affinity"] = affinity or "auto"
        spec = args.spec if args.spec and arm == "B" else 0
        row["spec"] = spec
        row.update(run(package, args.model, log, start_code=launch_code(count, adapt, affinity),
                       launcher_args=["--spec", str(spec)] if spec else [], on_ready=ready,
                       after_chat=lambda url: row.update(decode=decode(url, args.records)) if args.bench_dir else None))
        text = log.read_text()
        if spec:
            row["drafts"] = re.findall(r"drafts accepted (\d+) of (\d+)", text)
            if not row["drafts"] or not int(row["drafts"][-1][1]):
                raise RuntimeError(f"no verified MTP drafts in {log}")
        row["warm_s"] = float(re.search(r"\(both read\) in ([.\d]+) s", text)[1])
        row["placement"] = re.search("experts live in VRAM .*", text)[0]
        row["hit_rates"] = re.findall(r"decode expert cache hit rate: [0-9.]+% \(\d+ hits / \d+ lookups\)", text)
        print(json.dumps(row), flush=True)
        identity = row["slots"], row["cache_gib"], row["placement"]
        if placements.setdefault(count, identity) != identity:
            raise RuntimeError("initial placement changed for the same slot request")
        if args.bench_dir and len(row["hit_rates"]) != 3:
            raise RuntimeError(f"missing decode cache evidence in {log}")


if __name__ == "__main__":
    main()
