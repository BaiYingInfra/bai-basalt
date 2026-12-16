"""Compare extracted GB10 packages using the same cold client SSE workload."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from check_startup import run
from check_tiers import decode


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "candidate", "model", "output", "bench_dir"):
        ap.add_argument(key, type=Path)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--records", type=int, default=128)
    ap.add_argument("--order", choices=("AB", "ABBA"), default="ABBA")
    args = ap.parse_args()
    sys.path.insert(0, str(args.bench_dir.resolve()))
    args.output.mkdir(parents=True, exist_ok=False)
    for n, arm in enumerate(args.order, 1):
        pkg = args.baseline if arm == "A" else args.candidate
        batch = 512 if arm == "A" else args.batch
        flags = [] if arm == "A" else ["--gguf-batch-size", str(batch)]
        row = dict(model=args.model.name, arm=arm, trial=n, batch=batch,
                   bridge=hashlib.sha256((pkg / "bin/libbasalt_gguf.so").read_bytes()).hexdigest())
        row.update(run(pkg, args.model, args.output / f"{n}{arm}.log", start_code=None,
                       launcher_args=flags, after_chat=lambda url: row.update(decode=decode(url, args.records))))
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
