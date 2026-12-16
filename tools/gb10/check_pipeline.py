"""Real CUDA cancellation and restart checks. Run inside the extracted GB10 package."""
import hashlib
from pathlib import Path
import struct
import sys
import threading

sys.path.insert(0, str(Path.cwd()))
from serve.engine.gguf import GgufEngine


def check(model):
    engine = GgufEngine(model, 8192)
    engine.pipeline = True
    prompt = [71, 127, 43, 148, 32, 83] * 87
    try:
        def generate():
            return list(engine.generate(prompt, 16, {}, threading.Event()))

        reference = generate()
        assert len(reference) == 16
        for n in (1, 2, 3, 7, 15):
            cancel = threading.Event()
            stream = engine.generate(prompt, 16, {}, cancel)
            assert [next(stream) for _ in range(n)] == reference[:n]
            cancel.set()
            assert list(stream) == []
            # Changing sampler frees the greedy chain, even with a graph pending.
            penalized = engine.generate([125, 126, 127], 3, {"presence_penalty": 0.25}, threading.Event())
            assert len(list(penalized)) == 3
            assert generate() == reference
        stream = engine.generate(prompt, 16, {}, threading.Event())
        assert [next(stream), next(stream)] == reference[:2]
        stream.close()
        assert generate() == reference
        print(model.name, "cancel 1/2/3/7/15, sampler switch and close passed",
              hashlib.sha256(struct.pack("<16i", *reference)).hexdigest())
    finally:
        engine.close()


if __name__ == "__main__":
    check(Path(sys.argv[1]))
