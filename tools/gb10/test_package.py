"""Exercise the installed service through the BaiStudio manifest, from a different cwd."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


def smoke(package, model, logs, run, fallback=False):
    launch = json.loads((package / "baistudio-engine.json").read_text())
    entry = package / launch["executable"]
    subprocess.run([entry, *launch["health_args"]], cwd=logs, check=True, timeout=60)
    engine = logs / f"{run}.engine.log"
    runtime = logs / f"{run}.runtime.log"
    if fallback:
        engine.write_text("existing")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    args = [a.format(model=model, port=port) for a in launch["args"]]
    with runtime.open("x") as f:
        proc = subprocess.Popen([entry, *args], cwd=logs, stdout=f, stderr=f,
                                env=dict(os.environ, BAISTUDIO_ENGINE_LOG=str(engine)))
    try:
        deadline = time.monotonic() + launch["startup_timeout_s"]
        for _ in range(10):
            while True:
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"startup failed, see {runtime}")
                try:
                    with urllib.request.urlopen(url + "/health", timeout=5) as res:
                        assert res.status == 200
                    break
                except OSError:
                    time.sleep(1)
        print(run, "ready", flush=True)
        endpoint = url + "/v1/chat/completions"
        prompt = "What is 2 plus 2? Answer in one digit."
        headers = {"Content-Type": "application/json", "Authorization": "Bearer smoke-sentinel"}
        try:
            urllib.request.urlopen(urllib.request.Request(endpoint, b"{", headers), timeout=10)
        except urllib.error.HTTPError as error:
            assert error.code == 400, error.code
        else:
            raise AssertionError("accepted invalid JSON")
        for stream in (False, True):
            body = {"model": launch["served_model"], "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 64, "stream": stream, "temperature": 0, "reasoning_effort": "none",
                    "chat_template_kwargs": {"enable_thinking": False}}
            req = urllib.request.Request(endpoint, json.dumps(body).encode(), headers)
            with urllib.request.urlopen(req, timeout=120) as res:
                if stream:
                    chunks = [line[6:].strip() for line in res if line.startswith(b"data: ")]
                    assert chunks.pop() == b"[DONE]"
                    choices = [c for chunk in chunks for c in json.loads(chunk)["choices"]]
                    answer = "".join(c["delta"].get("content") or "" for c in choices)
                    finish = choices[-1]["finish_reason"]
                else:
                    choice = json.load(res)["choices"][0]
                    answer, finish = choice["message"]["content"], choice["finish_reason"]
            print(run, "stream" if stream else "chat", answer, finish, flush=True)
            assert answer.strip() == "4" and finish == "stop"
            if not stream and not fallback:
                time.sleep(0.2)
                before = engine.read_text()
                assert "ready port=" in before and "status=400" in before and "status=200" in before
                engine.write_bytes(b"")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise
    assert proc.returncode == 0
    for file in (runtime, engine):
        data = file.read_text()
        assert "smoke-sentinel" not in data and prompt not in data and "\0" not in data
        if file == engine and fallback:
            assert data == "existing"
        else:
            assert "status=200" in data and "stopped" in data


if __name__ == "__main__":
    root, weights = (Path(a).resolve(strict=True) for a in sys.argv[1:3])
    directory = Path(tempfile.mkdtemp(prefix="basalt-smoke-"))
    print(directory, flush=True)
    smoke(root, weights, directory, "first")
    if "--restart" in sys.argv:
        first = (directory / "first.engine.log").read_bytes()
        smoke(root, weights, directory, "restart")
        smoke(root, weights, directory, "fallback", fallback=True)
        assert (directory / "first.engine.log").read_bytes() == first
