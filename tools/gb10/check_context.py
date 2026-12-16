"""Single-stream 4K/256 diagnostic, not a concurrency test. Run on GB10."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

from check_startup import launch_code, run


def main(package, model, out, bench, ple_ram):
    sys.path.insert(0, str(bench.resolve()))
    from bench_peak_concurrency import build_synthetic_prompt, chat_stream_timed

    out.mkdir(exist_ok=False)
    prompt = build_synthetic_prompt(139, "WAVE-gb10-1")
    binary = hashlib.sha256((package / "bin/basalt").read_bytes()).hexdigest()
    for i, arm in enumerate("CD" if ple_ram else "ABBA", 1):
        available = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1])
        if available < (60 if ple_ram else 54) * 1024**2:
            raise RuntimeError("insufficient unified memory headroom")
        slots = 4096 if arm == "A" else 10240
        row = dict(trial=i, arm=arm, binary=binary, model=model.name, requested=slots,
                   spec=8 if arm == "D" else 4, ple_ram=ple_ram,
                   available_kib=available, context=262144)
        log = out / f"{i}{arm}.log"

        def request(url):
            stream = chat_stream_timed(base_url=url, model="bai-basalt", max_tokens=256, think_style="llama",
                                       messages=[dict(role="user", content=prompt)])
            assert not stream["err"] and stream["finish_reason"] == "length"
            assert stream["generated_tokens"] == 256 and stream["cached_tokens"] == 0 and stream["content"]
            row["decode"] = {key: stream[key] for key in ("prompt_tokens", "cached_tokens", "client_pp_tps",
                             "generated_tokens", "client_gen_s", "client_dec_tps", "ttft_s", "finish_reason")}
            row["decode"]["sha256"] = hashlib.sha256(stream["content"].encode()).hexdigest()

        row.update(run(package, model, log, start_code=launch_code(slots, 1, "p-cores", ple_ram=ple_ram),
                       launcher_args=["--spec", str(row["spec"])], context=row["context"], after_chat=request))
        text = log.read_text()
        assert "starting context=262144" in text and "draft layer loaded" in text
        row["placement"] = re.search("experts live in VRAM .*", text)[0]
        row["drafts"] = re.findall(r"drafts accepted (\d+) of (\d+)", text)[-1]
        assert int(row["drafts"][1]) > 0
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("package", "model", "out", "bench"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--ple-ram", action="store_true", help="two full-residency probes with windows 4 and 8")
    main(**vars(parser.parse_args()))
