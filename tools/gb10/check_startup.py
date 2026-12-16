"""Compare two extracted services, one fresh process per run, with fixed expert placement."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import socket
import subprocess
import time
import urllib.request

clock = time.monotonic


# Override native options only inside the test process. Keep the packaged service and HTTP entry.
def launch_code(slots=4096, adapt=0, affinity=None, *, ple_ram=False, skip_short_park=False, prefault_mib=0):
    options = ["--mmap-experts", "--expert-cache", str(slots), "--adapt-every", str(adapt)]
    if prefault_mib:
        options += ["--conversation-cache-prefault-mib", str(prefault_mib)]
    if ple_ram:
        options += ["--ple-io", "ram"]
    if skip_short_park:
        options += ["--conversation-cache-min-tokens", "1024"]
    if affinity:
        options += ["--pool-affinity", affinity]
    return f"""
import sys
sys.path.insert(0, ".")
import serve.gb10 as app
app.expert_options = lambda *_: {options!r}
app.main()
"""


def chat(url, prompt):
    body = dict(model="bai-basalt", stream=True, max_tokens=64, temperature=0,
                reasoning_effort="none", chat_template_kwargs={"enable_thinking": False},
                messages=[{"role": "user", "content": prompt}])
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    sent, first, finish, answer, done = clock(), None, None, "", False
    with urllib.request.urlopen(req, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                done = True
                break
            for choice in json.loads(line[6:])["choices"]:
                content = choice["delta"].get("content") or ""
                if content and first is None:
                    first = clock()
                answer += content
                finish = choice.get("finish_reason") or finish
    if first is None or finish != "stop" or not done:
        raise RuntimeError((finish, done, answer))
    return answer, first, round(first - sent, 3)


def command_for(start_code, launcher_args):
    command = ["./bai-basalt"] if start_code is None else ["./python/bin/python3", "-IBu", "-c", start_code]
    return [*command, *launcher_args]


def run(package, model, logfile, *, start_code=launch_code(), on_ready=None, after_chat=None,
        launcher_args=(), env=None, context=8192):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = command_for(start_code, launcher_args)
    args = [*command, "--model", str(model.resolve()), "--port", str(port), "--ctx-size", str(context)]
    with logfile.open("x") as log:
        start = clock()
        proc = subprocess.Popen(args, cwd=package, stdout=log, stderr=log, env=env)
        try:
            while proc.poll() is None and clock() - start < 900:
                try:
                    with urllib.request.urlopen(url + "/health", timeout=3) as response:
                        if response.status == 200:
                            break
                except OSError:
                    time.sleep(0.05)
            else:
                raise RuntimeError(f"startup failed, see {logfile}")
            ready = clock()
            if on_ready:
                on_ready(proc)
            answer, first, ttft = chat(url, "What is 2 plus 2? Answer in one digit.")
            longer, _, second = chat(url, "Green. " * 320 + "What is 8 minus 3? Answer in one digit.")
            if [answer.strip(), longer.strip()] != ["4", "5"]:
                raise RuntimeError((answer, longer))
            if after_chat:
                after_chat(url)
        finally:
            proc.terminate()
            proc.wait(timeout=45)
    if proc.returncode:
        raise RuntimeError(f"exit {proc.returncode}, see {logfile}")
    lines = logfile.read_text()
    timings = dict(ready_s=round(ready-start, 3), first_content_s=round(first-start, 3), ttft_s=ttft,
                   second_ttft_s=second, answers=[answer, longer])
    if start_code is None and "loading backend=libllama-cuda" in lines:
        return timings
    placement = re.search(r"expert cache (\d+) slots, ([.\d]+) GiB of VRAM", lines)
    warm = re.search(r"prompt path warmed by two internal prompts of (\d+) and (\d+) tokens \(both read\)", lines)
    if not placement or not warm:
        raise RuntimeError(f"missing placement or warm-up evidence, see {logfile}")
    return dict(timings, slots=int(placement[1]), cache_gib=float(placement[2]),
                warm=list(map(int, warm.groups())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "candidate", "model", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    packages = {"A": args.baseline, "B": args.candidate}
    hashes = {k: hashlib.sha256((v / "bin/basalt").read_bytes()).hexdigest() for k, v in packages.items()}
    previous = None
    for index, arm in enumerate("ABBA", 1):
        row = run(packages[arm], args.model, args.output / f"{index}{arm}.log")
        row.update(model=args.model.name, arm=arm, trial=index, binary=hashes[arm])
        print(json.dumps(row), flush=True)
        identity = row["slots"], row["cache_gib"], row["answers"]
        if previous is not None and previous != identity:
            raise RuntimeError("different placement or greedy output")
        previous = identity
