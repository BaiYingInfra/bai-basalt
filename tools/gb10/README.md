# BaiStudio on Linux ARM64, GB10

The Factory recipe builds the upstream Basalt binary with sm_121 and packages it with this single-model loopback entry point. Run the installed package with `./bai-basalt --check` or `./bai-basalt --model /path/to/first.gguf --port 18098 --ctx-size 8192`. Wait for `GET /health` before sending text to `POST /v1/chat/completions` with model `bai-basalt`. Use a fresh absolute `BAISTUDIO_ENGINE_LOG` path per run.

- Qwen4-35B-A3B UD-Q4_K_M and Qwen3.8-Flash-Next UD-IQ3_XXS use Basalt's qwen4exp converter and process. Keep all shards together. First load needs conversion time and additional disk space under `~/.cache/BaiStudio/basalt-models`. The key includes every shard. The Qwen4 cache occupies about 33.3 GiB. The Flash-Next cache occupies about 79.94 GiB. When the pack exceeds half of the available shared memory, the service requests a smaller expert cache and maps remaining experts from disk. Basalt adjusts physical slots for the packed expert sizes.
- MiniCPM5-15B-A2.5B Q4_K_M and Qwen3.6-35B-A3B UD-Q4_K_M use the CUDA libllama adapter for GGUF execution. Basalt owns tokenization, templating, request admission, stop handling, and HTTP streaming. The package identity records the exact backend revision. Each request resets the sampler and context.
- This entry point serves one text request at a time. It does not load a projector or speculative model. Upstream CLI defaults are unchanged.

From the source root run `python -m unittest tools.gb10.test_service` with the dependencies in `tools/gb10/requirements.txt`. Test an extracted package with `python tools/gb10/test_package.py /path/to/package /path/to/first.gguf`.

## Shared memory experiments on GB10

On the optimization branch, pass `--expert-slot-limit 2048` to the packaged
`bai-basalt` entry point to constrain expert memory when other workloads share
the machine. Omit the option to keep automatic selection. The option forces
file-backed experts and caps the native cache request at the smaller of the
limit and the mapped budget. It cannot raise that budget. Values below one
active set (layers times active experts) are rejected before conversion.
Only the native qwen4exp backend accepts this option.

The native unit is a slot for the largest expert blob. Smaller blobs can fit
more physical experts within that budget. Check `requested_slots` in the
engine log and the allocated GiB in stderr. This is neither a process memory
limit nor a guarantee of faster startup. A smaller cache can increase reads
and change where expert math runs, including its rounding. Keep automatic
adaptation enabled when evaluating the normal service. To smoke-test the
option, append the same argument to `tools/gb10/test_package.py`.
