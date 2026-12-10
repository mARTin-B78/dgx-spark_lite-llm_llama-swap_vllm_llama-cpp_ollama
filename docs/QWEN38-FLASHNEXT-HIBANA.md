# Qwen3.8-Flash-Next: isolated Hibana evaluation

The [forum recipe](https://forums.developer.nvidia.com/t/qwen3-8-flash-next-at-101-tok-s-on-one-dgx-spark-with-image-input-hibana-fast-docker-compose/389731)
gets its speed from Hibana's calibrated 3-bit experts, FP8 trunk and MTP drafting.
These are a different backend, not flags compatible with the current B12X vLLM
launcher. The existing `Qwen3.8-Flash-Next-NVFP4` target therefore stays unchanged.
`vllm/hibana-flashnext/compose.yaml` stages an isolated candidate on
`http://127.0.0.1:18888/v1` for a measured comparison before changing routing.

## Pins and behavior

- [Recipe](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/tree/f78aa363d05a5dd351d932024822064b079ceffc): `f78aa363d05a5dd351d932024822064b079ceffc`.
- Hibana: `d474b74d5a892b2cd1cc8fc50cb17946e2a539bb`. The recipe's Dockerfile applies
  the tool-argument fix and both image patches, checks patch application, compiles
  Python, and runs the tool-parser regression checks during the build.
- Base weights: `RadixArk/Qwen3.8-Flash-Next-NVFP4` at
  `7b719225242aacd3dbd3f9407468c2ee9a9d2594`, already cached under
  `/home/sparky/LLMs/qwen38/flashnext-hf`. Its `models--…/snapshots/…` layout is the
  layout Hibana expects. The download service reuses this cache; serving mounts it
  read-only and disables network fetching.
- New weights: `yemara/Qwen3.8-Flash-Next-NVFP4-sharar-w3-qad` at
  `5c4c62a62853caebea8cedda7fbed952efa1effe`, about 51 GB. Both weight revisions
  are pinned by the engine source. MTP uses the existing checkpoint; no extra drafter.
- `PROFILE=fast` (default) or `PROFILE=exact`, passed as `hibana serve flashnext --$PROFILE`
  like the recipe's `tools/serve.sh`. `exact` is lossless (exact-match draft
  acceptance, NVFP4 experts), upstream about 47 tok/s vs about 2x for `fast`. It needs no
  extra download (the 3-bit copies are fetched for every profile) and no different
  weights. Upstream also has `throughput`; not wired here. Example:
  `PROFILE=exact docker compose ... up -d --wait hibana`.
- 262144-token context, profile-default adaptive speculation/batch
  size, 12 GiB host memory floor, vision enabled. SSD prefix tier is disabled
  because its upstream default would consume another 100 GiB.
- Full draft vocabulary (`HIBANA_DRAFT_VOCAB=0`) suits mixed English/German use.
  `HIBANA_DRAFT_VOCAB=131072` is the forum post's English/code speed setting (upstream
  default, +3-10% decode); it is a switchable alternative here, not the default. The forum's speed numbers do not measure this machine/configuration.
- Fast mode is lossy, including relaxed sampled acceptance of 0.5. Do not increase
  acceptance. Assess tool use and answer quality before routing production traffic.
- OpenAI chat completions accept the existing model id
  `Qwen3.8-Flash-Next-NVFP4` (upstream accepts any model id), with tools, streaming,
  `reasoning_content`, and `chat_template_kwargs.enable_thinking`. Images are inline
  base64 only; URLs and video are unsupported. No API key check; loopback binding
  keeps this evaluation endpoint local.

## Storage and launch prerequisites

All new Hibana data defaults to `/home/sparky/LLMs/vllm/Alibaba/Qwen3.8-Flash-Next/`:
`hibana-data` (the 51 GB 3-bit weights under `w3-checkpoints`, logs) and
`hibana-kernels` (kernel cache); override with `HIBANA_DATA_DIR` /
`HIBANA_KERNEL_CACHE`. The RadixArk base stays in `/home/sparky/LLMs/qwen38/flashnext-hf`
(read-only reference). Check free space on that filesystem and Docker's data root
(image build) before building/downloading; upstream asks about 200 GB total. No cache
deletion or backup-disk reuse is part of this setup.

The following commands are for after storage is resolved and an exclusive GPU
window is authorized. They build/download, then start the candidate. They do not
unload any other model; do not run the final command while Qwen27B or other heavy
GPU workloads are active. GB10, CUDA 13-capable driver, NVIDIA Container Toolkit
and Compose v2 are required. The observed driver was 595.99.02.

```bash
# Optional: export HIBANA_DATA_DIR=... HIBANA_KERNEL_CACHE=... PROFILE=exact HIBANA_DRAFT_VOCAB=131072
docker compose --env-file /dev/null -f vllm/hibana-flashnext/compose.yaml config --quiet
docker compose --env-file /dev/null -f vllm/hibana-flashnext/compose.yaml build download
docker compose --env-file /dev/null -f vllm/hibana-flashnext/compose.yaml run --rm download
docker compose --env-file /dev/null -f vllm/hibana-flashnext/compose.yaml up -d --wait hibana
```

From a checkout of the pinned recipe, run
`python3 tools/check.py --url http://127.0.0.1:18888 --model Qwen3.8-Flash-Next-NVFP4`
for thinking/tool/streaming/image checks. Benchmark existing
and candidate backends separately with identical prompts, temperature, thinking
and output limits. Neither runtime checks nor a speed improvement are claimed
from static configuration validation.

Rollback: stop only this candidate with
`docker compose --env-file /dev/null -f vllm/hibana-flashnext/compose.yaml stop hibana`.
Existing aliases, services, checkpoint files and user changes remain intact.

## llama-swap entry (untested, benchmark-pending)

`Qwen3.8-Flash-Next-Hibana` in `llama-swap/config.yaml.sample` runs
`llama-swap/scripts/launch-qwen38-hibana.sh`. It does not use compose `up`: like the
other large models it goes through `guard-large-model.sh` (flock serialization, 88 GiB
available-memory check, watchdog), `docker run` of the compose-built image
`workbench/hibana-flashnext:f78aa363-d474b74d` with the same settings, `--no-fetch`,
on the port llama-swap assigns. Build the image and run the `download` service first.
`PROFILE` / `HIBANA_DRAFT_VOCAB` are read from llama-swap's environment. Unload:
`docker stop qwen38-hibana-<port>`. llama-swap evicts other models on load; the
guard refuses if memory is insufficient. The 88 GiB figure is based on measured ~80 GiB real use
(lowered from 104, which was copied from the SSD model).
