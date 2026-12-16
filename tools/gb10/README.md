# BaiStudio on Linux ARM64, GB10

The Factory recipe builds the upstream Basalt binary with sm_121 and packages it with this single-model loopback entry point. Run the installed package with `./bai-basalt --check` or `./bai-basalt --model /path/to/first.gguf --port 18098 --ctx-size 8192`. Wait for `GET /health` before sending text to `POST /v1/chat/completions` with model `bai-basalt`. Use a fresh absolute `BAISTUDIO_ENGINE_LOG` path per run.

- Qwen4-35B-A3B UD-Q4_K_M and Qwen3.8-Flash-Next UD-IQ3_XXS use Basalt's qwen4exp converter and process. Keep all shards together. First load needs conversion time and additional disk space under `~/.cache/BaiStudio/basalt-models`. The key includes every shard. The Qwen4 cache occupies about 33.3 GiB. The Flash-Next cache occupies about 79.94 GiB. When the pack exceeds half of the available shared memory, the service requests a smaller expert cache and maps remaining experts from disk. Basalt adjusts physical slots for the packed expert sizes.
- MiniCPM5-15B-A2.5B Q4_K_M and Qwen3.6-35B-A3B UD-Q4_K_M use the CUDA libllama adapter for GGUF execution. Basalt owns tokenization, templating, request admission, stop handling, and HTTP streaming. The package identity records the exact backend revision. Each request resets the sampler and context.
- This entry point serves one text request at a time. It does not load a projector or speculative model. Upstream CLI defaults are unchanged.

From the source root run `python -m unittest tools.gb10.test_service` with the dependencies in `tools/gb10/requirements.txt`. Test an extracted package with `python tools/gb10/test_package.py /path/to/package /path/to/first.gguf`.

## Shared memory experiments on GB10

The [four-model memory study](results/20261216-uma/README.md) covers
session parking, coalesced expert reads, context resets and direct I/O.
Run the Linux idle gate checks with `python3 -B tools/gb10/test_uma.py`
using a host Python with psutil. The packaged server does not need psutil.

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

## GB10 prefill and decode experiments

The [single-stream comparisons](results/20261216-speed/README.md) use
experimental builds only. Keep the Python adapter and libbasalt_gguf.so from
the same build. The prefill batch is now part of the gguf_open ABI.

- The native qwen4exp worker-count experiment uses a fixed initial expert
  budget with adaptive placement. The p-cores mode sizes the pool from the
  detected performance cores. It does not pin individual threads. Omitting
  the option preserves the native calibration.
- The CUDA libllama bridge requests one output on the last prefill chunk,
  then one per decode step. Only penalty-free greedy requests are eligible
  for backend sampling. The default chunk size stays at 512 tokens.
  Larger chunks can change the greedy answer. The 1024-token case was
  checked for chunk boundaries only.

See the experiment report for diagnostic arguments, raw measurements and
limitations. These changes are outside the published 0.7.3 package.

## Experimental scheduling and embedded next-n weights

The [GB10 measurements](results/20261216-mtp/README.md) cover the native
expert ring, fused prefill reduction, MTP verification and libllama
scheduling. These experiments are outside the 0.7.3 distribution.

- Text input remains local GGUF. An optional verification window uses a
  qwen4exp GGUF with exactly one compatible embedded next-n block. It
  creates a separate cache entry and uses the upstream MTP converter.
  The temporary BF16 representation needs additional free disk space.
  The ordinary pack is left intact. Suffix drafting is disabled in this
  experiment. No external drafter is fetched.
- GPU pre-submission is disabled by default. The diagnostic bridge can
  enqueue one greedy step while the HTTP service emits a fragment. It
  drains pending work before sampler changes, reset and destruction.
  Python and the C++ bridge must come from the same build.
- To replay cancellation and sampling checks on the real CUDA bridge,
  run the following from an extracted experimental package. Pass the
  absolute path of the script in the optimization checkout and a local
  MiniCPM5 or Qwen3.6 GGUF.

```sh
./python/bin/python3 -IBu "$T/check_pipeline.py" "$MODEL"
```

## CUDA scheduling on GB10

The experimental service accepts `--kv-pool N` for qwen4exp, with
`1 <= N <= --ctx-size`. This holds pages at startup and still permits elastic
growth. Omit it to keep on-demand allocation. A single integrated GPU with
one serving slot may use spare pages to back up to 1024 additional cells.
This does not change the context limit. Budget the reservation alongside
the expert cache and any embedded drafter. The libllama adapter rejects
this flag. See [cross-stream checks and model runs](results/20261216-cuda-kv/README.md).
