"""Exercise the actual packaged CLI with one Qwen4 embedded MTP request."""
import hashlib
import json
from pathlib import Path
import re
import sys

from check_tiers import decode, run


def main(package, model, log):
    row = dict(model=model.name, spec=4,
               binary=hashlib.sha256((package / "bin/basalt").read_bytes()).hexdigest())
    row.update(run(package, model, log, start_code=None,
                   launcher_args=["--spec", "4", "--expert-slot-limit", "4096", "--pool-affinity", "p-cores"],
                   after_chat=lambda url: row.update(decode=decode(url, 128))))
    lines = log.read_text()
    assert "basalt mtp: draft layer loaded" in lines
    row["drafts"] = re.findall(r"drafts accepted (\d+) of (\d+)", lines)
    assert 0 < int(row["drafts"][-1][0]) <= int(row["drafts"][-1][1])
    assert row["decode"]["generated_tokens"] == 512
    print(json.dumps(row))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
