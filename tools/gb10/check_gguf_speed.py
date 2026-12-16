"""Compare extracted GB10 packages using the same cold client SSE workload."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from check_startup import run
from check_tiers import counters, decode


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "candidate", "model", "output", "bench_dir"):
        ap.add_argument(key, type=Path)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--records", type=int, default=128)
    ap.add_argument("--order", choices=("AB", "ABBA"), default="ABBA")
    ap.add_argument("--pressure", action="store_true", help="record Linux host memory pressure and compaction")
    scheduling = ap.add_mutually_exclusive_group()
    scheduling.add_argument("--single-graph", action="store_true", help="disable chunking without enabling branch streams")
    scheduling.add_argument("--cuda-graph", action="store_true", help="compare libllama multi-stream scheduling in one graph")
    args = ap.parse_args()
    sys.path.insert(0, str(args.bench_dir.resolve()))
    args.output.mkdir(parents=True, exist_ok=False)
    for n, arm in enumerate(args.order, 1):
        pkg = args.baseline if arm == "A" else args.candidate
        batch = 512 if arm == "A" else args.batch
        flags = [] if arm == "A" else ["--gguf-batch-size", str(batch)]
        row = dict(model=args.model.name, arm=arm, trial=n, batch=batch,
                   bridge=hashlib.sha256((pkg / "bin/libbasalt_gguf.so").read_bytes()).hexdigest())
        env = None
        if args.cuda_graph or args.single_graph:
            env = os.environ.copy()
            row["graph"] = {"GGML_CUDA_GRAPH_OPT": str(int(args.cuda_graph and arm == "B")),
                            "GGML_CUDA_GRAPH_CHUNK_SIZE": "0" if arm == "B" else "512"}
            env.update(row["graph"])

        def request(url):
            start = counters() if args.pressure else None
            row["decode"] = decode(url, args.records)
            if start is not None:
                row["pressure"] = {k: v - start[k] for k, v in counters().items()}

        before = counters() if args.pressure else None
        row.update(run(pkg, args.model, args.output / f"{n}{arm}.log", start_code=None,
                       env=env, launcher_args=flags, after_chat=request))
        if before is not None:
            row["total_pressure"] = {k: v - before[k] for k, v in counters().items()}
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
