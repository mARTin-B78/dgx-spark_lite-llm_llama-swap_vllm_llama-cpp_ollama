# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

## [0.19.0] — 2026-12-10

### Added
- **Zonos3 TTS LiteLLM hook** (`LiteLLM/zonos_fmt.py`, `tests/test_zonos_fmt.py`): sanitizes `response_format`
  (`wav`/`pcm`), strips unsupported `speed`/`instructions`, and translates speaker labels/filenames to Zonos3
  speaker IDs with TTL-cached `/speakers` lookup and failure backoff; mounted into `litellm` with `ZONOS3_ACCESS_TOKEN`.
- **Qwen4-35B-A3B-NVFP4-DFlash2** (`llama-swap/scripts/launch-qwen4-35b-a3b-nvfp4-dflash2.sh`,
  `llama-swap/config.yaml.sample`, `tests/test_qwen4_nvfp4_launcher.py`): digest-pinned third-party vLLM
  launcher with DFlash2 K=7, disk-offloaded Engram, NVFP4 KV, GMU 0.55, 6 GB KV pool, ctx 131072, 4 seqs.
- **Qwen3.8-Flash-Next Hibana candidate** (`vllm/hibana-flashnext/compose.yaml`,
  `llama-swap/scripts/launch-qwen38-hibana.sh`, `docs/QWEN38-FLASHNEXT-HIBANA.md`, `llama-swap/config.yaml.sample`):
  isolated evaluation Compose stack and guarded llama-swap launcher (`fast`/`exact` profiles, MTP, vision, 262144 ctx).
- **Qwen3.8 GGUF & benchmark entries** (`llama-swap/config.yaml.sample`, `benchmark-models.sh`,
  `data/benchmarks.sqlite`): added `Qwen3.8-27B-TURBO-Fable-Cold-Fusion-MTP`, `Qwen3.8-27B-Uncensored-Q4_K_M`,
  and Hibana/llama.cpp tokenizer and RAM-budget metadata.
- **Kolibri-1 arm64 Dockerfile** (`vllm/kolibri/Dockerfile`): installs `aleph-alpha-inference==1.0.0` onto
  multi-arch `vllm/vllm-openai:v0.29.0`.
- **Documentation & templates**: `docs/LOCAL-MEDIA-ROUTING.md`, `docs/CLAUDE-reference.md`, `.env.sample`, plus
  unit tests `tests/test_gpu_lease_renewal.py` and `tests/test_recipe_tool.py`.

### Changed
- **GPU admission lease renewal** (`LiteLLM/gpu_admission.py`, `LiteLLM/gpu_priority_hook.py`, `docker-compose.yml`,
  `tests/test_gpu_admission.py`): retries transient Redis renewal failures until the lease TTL lapses instead of
  dropping immediately on one failure; adds `GPU_PRIORITY_LEASE_TTL` (default `120` s) and caps renewal interval at 15 s.
- **SparkRun recipe importer** (`scripts/recipe_tool.py`, `scripts/recipe.sh`, `README.md`): accepts pasted YAML on
  stdin (`-`), supports `--dry-run`, registers into both `llama-swap/config.yaml` and `LiteLLM/config.yaml` with
  backup and rollback, and strictly rejects unsafe mounts, shell operators, and embedded credentials.
- **Launcher & Compose tuning**:
  - `guard-large-model.sh` & `tests/test_large_model_guard.py`: default watchdog floor lowered `10` -> `2` GiB
    (retaining 3-strike debounce and 1 GiB immediate panic kill).
  - `launch-qwen38-huihui-fp8.sh`, `launch-qwen38-uncensored-dflash2.sh`, `tests/test_qwen38_huihui_fp8.py`:
    context length and `--max-total-tokens` increased `65536` -> `69632`.
  - `launch-glm53-flash.sh`: default `GLM53_GMU` lowered `0.76` -> `0.70`.
  - `launch-qwen4-35b-a3b-fp8.sh`: optional `QWEN4_EXTRA` passthrough for trial flags.
  - `docker-compose.yml`: `llama.cpp`, `llama-qwen35-4b` (ctx `32768` -> `131072`), and `sglang` set to `restart: "no"`.

### Fixed
- **Container restart race** (`launch-vllm-auto.sh`, `launch-qwen35-122b.sh`, `launch-qwen35-122b-hybrid.sh`):
  clean up stale same-name containers (`docker rm -f ... || true`) before `docker run`.
- **STT alias mapping** (`LiteLLM/gpu_priority_hook.py`): mapped `local-stt` to `parakeet-tdt-0.6b-v3` without
  erroneous `openai/` prefix.
- **Compose volume deduplication** (`docker-compose.yml`): removed duplicate `zonos_fmt.py` volume mount on `litellm`.

### Notes / Known issues
- `Qwen3.8-Flash-Next-Hibana`, `Qwen4-35B-A3B-NVFP4-DFlash2`, `Qwen3.8-27B-TURBO-Fable-Cold-Fusion-MTP`, and
  `Qwen3.8-27B-Uncensored-Q4_K_M` entries in `llama-swap/config.yaml.sample` are marked untested / benchmark-pending
  until their images/weights are verified in a dedicated GPU window.
- Applying `docker-compose.yml` changes requires an explicit approved restart of `litellm` (and `ZONOS3_ACCESS_TOKEN`
  in `.env` if Zonos3 TTS is active).

### Rollback
- `git revert <release commit>`, then restart `litellm` and `llama-swap` (`docker compose up -d litellm llama-swap`)
  after approval.

## [0.18.1] — 2026-12-07

### Changed
- **Qwen4-35B-A3B-FP8 launch tuned**: `--max-num-batched-tokens` 1024 -> 4096, `--moe-backend marlin`
  with `VLLM_MARLIN_USE_ATOMIC_ADD=0`. One-knob sweep vs the old config (standard perf c1,
  pp2048/tg128, depth 0/4096/8192):
  - V1 batched 4096: tg 32.4/32.6/32.9 tok/s (+11..15%), TTFT at depth 8192 5724 -> 3355 ms.
  - V2 marlin: tg 35.4/35.7/35.6 tok/s (+21..25%).
  - V3 MTP=2: no clear win. V4 MTP off: -18% tg.
  - Combined V1+V2: tg ~34 tok/s; TTFT at 32k depth 16.3 -> 10.6 s (c1), 41.8 -> 28.8 s (c4).

### Added
- **Benchmarks**: tool-eval-bench upgraded 2.7.0 -> 3.2.1.dev2 (rubric v3, 109 scenarios; old
  88-scenario rows are not comparable; DB schema v5 -> v6, additive). llama-benchy 0.4.1.dev1 unchanged.
- Qwen4 tool eval: 91/100 (v2.7.0, 88 scenarios, pre-tuning); thinking off 87/100 (-4, ~27% faster
  median turn); 131072 ctx 91/100; tuned 91/100 (v2.7.0); 93/100 on v3.2.1.dev2 (109 scenarios,
  Structured Output 8/12, Hard Mode 76/80; failures TC-33, TC-62, TC-89; JSON wrapped in fences in
  TC-65/66/68/69). Perf on the new tool: tg 34.9/34.3/34.9 tok/s, pp ~3050-3120 tok/s.
- Run ids (reports under git-ignored `runs/2026/12/`): standard perf adb4bb40 (new tools), tool eval
  9bab7ad1, tuned tool eval ef007f3e (old tools), sweeps 269ce324 / e63b9091 / 7b981624 / fdba6ed0 / 3c3be2e3.

### Notes / Known issues
- `runtime/qwen4.env` (git-ignored) sets `QWEN4_GMU`; the committed script default stays 0.62. With
  other GPU containers up (ComfyUI, TTS) free memory can be short and 0.53 was needed (0.54 failed
  by 0.09 GiB). The KV pool is a fixed 6 GB, so GMU does not change KV size.
- Rust frontend ignores `enable_auto_tool_choice` (tool calls still work).
- `sudo -n` is denied, so the page cache is not dropped before boot.

### Rollback
- `git revert <this commit>`, then reload the model: unload via
  `/api/models/unload/Qwen4-35B-A3B-FP8`, then send any chat request.

## [0.18.0] — 2026-12-06

### Added
- **Qwen4-35B-A3B-FP8** (stock `vllm/vllm-openai:qwen4`, no patches): launch script
  `llama-swap/scripts/launch-qwen4-35b-a3b-fp8.sh`, llama-swap entry and LiteLLM entry
  (`Qwen4-35B-A3B-FP8`). FP8 KV, MTP=1, disk-offloaded Engram table, GMU 0.62, fixed KV pool
  (6 GB), 4 seqs, default ctx 131072 (up to 262144 via `QWEN4_CTX` in the git-ignored
  `llama-swap/runtime/qwen4.env`). Sources: vLLM blog and tonyd2wild/Qwen4-35B-A3B-DGX-Spark.
- Verified: loads in llama-swap and answers through LiteLLM.

### Notes / Known issues
- Memory: needs about 64 GiB free (guard `QWEN4_REQUIRED_GIB`, floor 2 GiB); weights 56 GiB on
  local NVMe (the Engram table is read from SSD, about -1.5% decode). GB10 freezes instead of OOM-killing when over-committed.
- NVFP4 KV is not used: it needs a patched flashinfer (SM121a) and a custom image.
- Not benchmarked yet: tool-calls (`qwen4` parser) and tok/s are untested.

### Rollback
- `git revert <release commit>`; remove the `Qwen4-35B-A3B-FP8` entry from
  `llama-swap/config.yaml` and `LiteLLM/config.yaml`, then reload llama-swap/LiteLLM.
  Weights stay in `/home/sparky/LLMs/qwen4`.

## [0.17.0] — 2026-11-03

### Added
- **GLM-5.3-Flash EXL3 2.05bpw** (vLLM + ExLlamaV3, DFlash2 drafter K=5): launch script
  `llama-swap/scripts/launch-glm53-flash.sh`, llama-swap and LiteLLM entries
  (`GLM-5.3-Flash-EXL3-2.05`), defaults GMU 0.76, ctx 262144, seqs 1.
- **`GUARD_FLOOR_GIB`** opt-in in `guard-large-model.sh` (default unchanged, 10 GiB).
- **Benchmarks**: tool-eval-bench 93/100 on 104 scenarios (combined 192/208); llama-benchy
  c=1 about 28 tok/s decode, 500-565 tok/s prefill
  (`docs/GLM-5.3-flash-benchmark-results-v2.md`).
- **Recipe**: `docs/GLM-5.3-FLASH-RECIPE.md`.

### Notes / Known issues
- Memory-limited: stable GMU 0.76-0.78, seqs 1, ctx 262144; 0.80 and seqs 4 were stopped by the guard.
- On GB10 page cache is not counted as free by CUDA; drop caches before launch.
- Corrupt-shard lesson: 3 sparse weight shards gave garbage output; sha256-verify after download.
- 4 stored runs in the benchmark DB have a wrong `server_model_id`; GLM served all requests.
- TTS/STT must be stopped during GLM runs.
- Drafter license CC BY-NC-ND 4.0 (non-commercial).

### Rollback
- `git revert <release commit>` or check out tag `v0.16.1`; remove the `GLM-5.3-Flash-EXL3-2.05`
  entry from `llama-swap/config.yaml`; optionally `docker rmi glm53-one-spark-vllm:tp1-general23`.
  Weights stay in `/home/sparky/LLMs/glm53`.

## [0.16.1] — 2026-10-31

### Added
- **Tutorial**: `docs/TUTORIAL-PRIORITY-GB10.md` explains the P0–P4 setup (keys, hook, Redis gate,
  P0 lane, backend concurrency, measurement) step by step.

### Fixed
- **Speech admission bypass**: speech requests are exempt from GPU admission blocking.
- **llama-qwen35-4b stops**: restart policy `unless-stopped` and `--no-mmap` dropped (the
  service was being SIGTERMed by earlyoom under low RAM).

### Security
- **LiteLLM pinned** to the verified image `local/workbench/litellm-spark:1.106.6-verified`
  (Dockerfile base pinned by digest) after the LiteLLM 1.107.0 supply-chain incident of
  2026-10-21; 1.100.0 and 1.106.x are unaffected.

### Rollback
- `git revert <release commit>`; for LiteLLM set `LITELLM_IMAGE=local/workbench/litellm-spark:rollback-1.100.0`
  (never `:latest`, `main-stable` or `1.107.0`).

## [0.16.0] — 2026-10-13

### Added
- **Reserved P0 execution slot**: the Redis GPU gate can admit one P0 request beside a
  running P1–P4 request (`GPU_PRIORITY_P0_EXECUTION_SLOTS`, default 1, `0` disables).
  Measured on `default` → Qwen3.8-27B-NVFP4-DFlash2 with a 256-token P3 blocker: P0 TTFT
  0.35 s p50 (was ~10 s). Requires a backend that accepts two concurrent requests.
- **Background token cap**: keys with `metadata.priority` ≤ 20 are limited to 64 generated
  tokens per request (`PRIORITY_BACKGROUND_MAX_TOKENS`, `PRIORITY_BACKGROUND_MAX_PRIORITY`).
- **Repeatable P0–P4 live probe**: `scripts/test-priority.sh` (`scripts/test_priority.py`)
  verifies key tiers, route and backend host, then reports TTFT/ordering per tier with an
  optional P0 SLA; `ROUTE_MODEL` for router aliases, `LITELLM_MASTER_KEY` for llm_api-only
  tier keys, `--blocker-tier P3|P4`. `scripts/validate-priority.sh` runs the deterministic
  gate/hook checks against a disposable Redis without keys or GPU.

### Changed
- `priority_hook.py` removes the request-body `priority` instead of setting it.
- P4 requests are truncated to 64 tokens (`finish_reason: length`); callers split longer work.
- `docs/PRIORITY.md` documents the gate, the P0 slot, the cap and the validation steps.

### Fixed
- **Sporadic HTTP 500 under concurrent prioritised requests**: a body `priority` activated
  LiteLLM's router scheduler, whose Redis queue compares tuple and list entries
  (`litellm/scheduler.py`, `add_request`).


## [0.15.0] — 2026-10-10

### Added
- **GPU admission control**: LiteLLM middleware and Redis-backed priority queue admit one
  local-GPU inference request at a time by key priority (`gpu_admission.py`,
  `gpu_priority_hook.py`, `litellm-redis` on an internal network).
- **Model pinning**: `pin_guard.py`, `scripts/pin-model.sh`, `scripts/revert-default-alias.sh`.
- **Operations scripts**: priority key creation, priority smoke test, LiteLLM DB backup, and
  `refresh-openrouter-aliases.py` (keeps OpenRouter free aliases/fallbacks alive).

### Changed
- LiteLLM, llama-swap and SGLang ports bind to the LAN address and localhost only;
  Postgres binds to localhost; LiteLLM, Postgres and Redis get memory limits.

### Fixed
- **GPU admission middleware**: also installed at callback import, because the worker
  startup hook alone left requests unwrapped ("request context missing" on inference).
- **OpenRouter fallbacks**: add a chain for `gemma-4-31b-it:free` and block
  `inkling-small:free` (403 outside agentic harnesses).

## [0.14.0] — 2026-10-07

### Added
- **Huihui Qwen3.8-27B FP8**: guarded single-Spark SGLang launcher with a 64K context,
  BF16 KV cache, and a pinned checkpoint revision.
- **LiteLLM priority forwarding**: pass validated key priority to the llama-swap backend
  after deployment resolution, so aliases route correctly without forwarding it remotely.
- **Velo deployment guide**: document the TP=1 recipe for running Velo on a single Spark.

### Fixed
- **Huihui SGLang cancellation**: abort discarded requests before removing tokenizer state,
  including requests rejected before scheduler dispatch.

## [0.13.0] — 2026-09-22

### Added
- **Large-model lifecycle guards**: shared admission locking, repeated available-memory
  checks, scoped container watchdogs, and tests protect the host while loading the new
  Qwen and DeepSeek profiles.
- **Qwen3.8-27B-Uncensored-NVFP4-DFlash2**: pinned downloader, guarded SGLang launcher,
  LiteLLM/llama-swap registration, setup notes, and live smoke-test tooling.
- **Qwen3.8-Flash-Next NVMe offload** and **DeepSeek-V4-Flash-0731-IQ2XXS-DS4**:
  reproducible launch/download scripts, DS4 container provenance, 128K–262K context
  profiles, operational documentation, and API smoke tests.
- **Benchmark operations**: an overnight Qwen3.8 benchmark runner and a safe helper for
  fast-forwarding the embedded vLLM builder checkout.
- **LiteLLM logging configuration**: warning-level, secret-redacted proxy logs.

### Changed
- **llama-swap sample config**: refreshed for the current model inventory while
  preserving placeholders for private paths and host-specific values.
- **Model inventory**: retired local model profiles are disabled after the documented
  cleanup, while persistent local services remain opt-in and heavyweight standalone
  Compose services use explicit profiles.
- **Image publishing**: `build_and_push.sh` prefers the active GitHub CLI credential over
  a stale token from `.env`.

### Fixed
- **llama-swap**: the DFlash2 KV pool sizing notes now live in the real config too,
  so they survive future sample regeneration.
- **Benchmark CLI arguments**: prompt, generation, and depth value lists are expanded as
  repeated integer arguments instead of being passed as one space-delimited value.
- **DeepSeek legacy launcher**: exits with an actionable message when removed legacy
  weights or the optional drafter are absent.


---

## [0.12.2] — 2026-09-14

### Security
- Removed LiteLLM credential-bearing configuration and environment samples from
  repository history; live credentials remain only in ignored, permission-restricted files.
- Added an ignored backup location for retired LiteLLM configuration files.

### Added
- Added a private Headroom network and loopback-only Headroom proxy service for
  external-provider request compression and caching.

### Changed
- LiteLLM now defaults to the tested Headroom canary image and exposes its
  authenticated gateway on port 4000.
- External OpenAI, Anthropic, and Gemini credentials are supplied only from
  the ignored environment file.
- Persistent Qwen services are opt-in profiles and no longer start with the stack.

---

## [0.12.1] — 2026-09-07

### Fixed
- **Qwen3.8-27B-NVFP4-DFlash2**: prompts of roughly 24k tokens or more failed with
  HTTP 500 (`Out of memory even after retracting all other requests in the decode
  batch`). SGLang sized its KV pool at only 23,879 tokens, so `--allow-auto-truncate`
  cut the prompt to exactly the pool size and left zero slots for decoding; with
  `--max-running-requests 1` there was nothing to retract and the request aborted.
  The recipe now sets `--max-total-tokens 131072` and raises `--mem-fraction-static`
  from 0.53 to 0.58, giving a 131,072-token pool (5.5x larger) for 5.26 GB of KV
  cache, with ~57 GB of device memory still free.
- **LiteLLM**: the `Qwen3.8-27B-NVFP4-DFlash2` entry advertised
  `max_input_tokens: 262144`, far beyond what the server could hold, so oversized
  prompts failed mid-stream instead of being rejected. Input and output limits now
  sum to the real pool size (98,304 + 32,768 = 131,072).
- **LiteLLM (sample config)**: `model_info` for the same model was nested under
  `litellm_params`, where LiteLLM ignores it. It is now a sibling key.

---

## [0.12.0] — 2026-09-03

### Added
- **Qwen3.8-27B-NVFP4-DFlash2**: llama-swap/SGLang recipe with DFlash2 speculative decoding.
- **Qwen3.8-Flash-Next-NVFP4**: llama-swap/SGLang recipe with HashK PLE and NEXTN speculative decoding.
- **`setup/setup-flashnext.sh`**: prepare the Flash-Next checkpoint and HashK PLE artifact.
- **`setup/download-models.sh`**: download the Qwen3.8 checkpoints into a dedicated `QWEN38_ROOT` path and disable Xet by default for resumable HTTP downloads.
- **LiteLLM**: expose the new Qwen3.8 models through the unified gateway.
- **GitHub Actions**: validate Python, shell, Docker Compose, and SonarQube quality on pushes to `main`.

---

## [0.11.1] — 2026-08-11

### Fixed
- **`benchmark-models.sh`**: replaced `eval` of hand-built command strings in
  `run_benchy`/`run_quality` with array-based invocations. A model name (or
  `--quality-extra-args` value) containing shell metacharacters could previously
  be interpreted as shell code instead of a literal argument.
- **`docker-compose.yml`/`.sample`**: restored the `${IMAGE_NAMESPACE:-${GH_USER}}`
  fallback on all image references — it was accidentally dropped to a bare
  `${IMAGE_NAMESPACE}` in 0.11.0, breaking image pulls for any `.env` that only
  sets `GH_USER`.

---

## [0.11.0] — 2026-08-11

### Added
- **`llama-qwen36-27b`**: second always-on persistent llama.cpp service (Qwen3.6-27B
  abliterated, Q4_K_M, ~16.5 GB) alongside the existing always-on 4B, exposed on
  `19002`. Stays resident regardless of what llama-swap loads/evicts.
- **`LiteLLM/complexity_hook.py`**: `COMPLEX`/`REASONING` tiers now route to the new
  always-on 27B instead of falling back to the 4B — the complexity router has real
  tiering again instead of collapsing everything onto one model. Also clamps
  client-supplied `temperature` into the `[0, 2]` OpenAI-compatible range instead of
  passing invalid values through.
- New `llama-swap` model entries: `Qwen3.6-35B-A3B-int4-AutoRound`,
  `Qwen3.6-35B-A3B-PrismaQuant-4.75bit`, `Qwen3.5-122B-A10B-NVFP4` (txn545 single-Spark
  MTP checkpoint, plus `llama-swap/scripts/patch-qwen35-nvfp4-runtime.sh` to register
  its custom model class before vLLM starts), and the AEON-7 DFlash/Multimodal-NVFP4-MTP
  variants (`Qwen3.6-27B-AEON-Ultimate-Uncensored-DFlash` /
  `-Multimodal-NVFP4-MTP`), all mirroring forum-recommended single-Spark recipes.
- **`sglang`** service in `docker-compose.yml` (scitrera DGX Spark image) as an
  additional serving backend alongside vLLM/llama.cpp/Ollama.
- **`LLM_OLLAMA_ROOT_PATH`**: optional dedicated host path for the Ollama model cache,
  independent of `LLM_ROOT_PATH`; defaults to `${LLM_ROOT_PATH}/ollama` if unset.
- **`benchmark-models.sh --size-order`**: sort matched models smallest-to-largest
  before running, plus a per-model RAM-budget lookup so overnight runs are easier to
  compare at a glance.
- `docker-compose.yml`/`.sample`: `logging.max-size`/`max-file` on the `llama-swap`
  service — the default json-file driver never rotated, and one oversized logged
  response (seen: a 7.5 MB `/api/events` entry) could corrupt the file for `docker
  logs`' full-history reader while `docker logs -f` kept working, making the log look
  silently "frozen".

### Changed
- **`overnight.sh`**: rewritten to run under `set -euo pipefail`, log each model's
  benchmark output to its own timestamped file under `test-results/overnight-logs/`
  in addition to a master log, and continue past a failed model instead of aborting
  the whole sequence.
- Default `ollama` service in `docker-compose.yml` commented out (superseded by the
  dedicated always-on llama.cpp services); `IMAGE_NAMESPACE` no longer silently falls
  back to `${GH_USER}` in image references, so a missing `IMAGE_NAMESPACE` now fails
  loudly instead of resolving to an unintended tag.
- `scripts/start-ds4-deepseek.sh`: DSpark speculative decoding now opt-in
  (`ENABLE_DSPARK=0` by default) — measured peak usage with DSpark enabled
  (~104–113 GiB against the ~121.69 GiB unified pool) reliably triggered real
  `NVRM: Out of memory` driver errors that could destabilize the whole graphical
  session, not just the process; without DSpark the model fits comfortably
  (~83–90 GiB). Also adds `--gpu-vram`/`--batched-session` args.

### Removed
- `Qwen3.6-27B-PrismaQuant-5.5bit` / `Qwen3.6-27B-uncensored-heretic-vllm` dropped
  from `parse_metrics.py` and `overnight.sh` in favor of
  `Qwen3.6-35B-A3B-PrismaQuant-4.75bit`.
- `Nemotron-3-Nano-30B-A3B-NVFP4` commented out of `llama-swap/config.yaml.sample`.

---

## [0.10.5] — 2026-08-04

### Added
- **`scripts/recipe_tool.py import-sparkrun`**: translate an upstream
  [sparkrun/spark-arena recipe](https://sparkrun.dev/recipes/format/)
  (`model`/`runtime`/`container`/`defaults`/`command` with `{placeholder}`
  substitution) directly into a `llama-swap` `config.yaml` model block —
  `{port}`/`{host}` map to llama-swap's own `${PORT}`/`${host}` launch macros
  rather than the recipe's literal defaults, every other placeholder bakes in
  from `defaults`, and the container is wrapped with this stack's usual
  `--runtime nvidia --gpus all --ipc=host --network container:llama-swap`
  plus an HF cache mount (sparkrun recipes assume the runtime downloads the
  model by HF id on first launch). Supports `vllm` and `llama-cpp` runtimes —
  the two this stack already knows how to run; other runtimes are rejected
  with a clear error rather than producing something broken. Same dry-run/
  `--apply`/auto-backup behavior as `import`.

---

## [0.10.4] — 2026-08-04

### Added
- **`scripts/recipe_tool.py`** & **`scripts/recipe.sh`**: recipe import/export for
  `llama-swap/config.yaml` model blocks. `recipe.sh export <model>` writes a model's
  `cmd`/`ttl`/`checkEndpoint`/`proxy`/etc. block to a standalone, versionable file
  under `recipes/`; `recipe.sh import <recipe-file>` applies it back into
  `config.yaml` (dry-run diff by default, `--apply` to write, auto-backs up the
  config first). Round-trips comments and block-scalar (`>`) formatting elsewhere
  in the file via `ruamel.yaml`, so importing/exporting a single model doesn't
  disturb the rest of a hand-maintained config.
- **`llama-swap/scripts/lib-wait-mem-stable.sh`**: shared `wait_for_stable_memory`
  helper, sourced by all three vLLM launch scripts (`launch-vllm-auto.sh`,
  `launch-qwen35-122b.sh`, `launch-qwen35-122b-hybrid.sh`). Polls `MemAvailable`
  until two consecutive readings agree, guarding against a launch reading a
  `/proc/meminfo` snapshot taken mid-teardown of the previous model's container
  (docker/CUDA context release is async, so an immediate read can undercount
  free memory or race an in-flight unload).

---

## [0.10.3] — 2026-07-06

### Changed
- **`Qwen3.5-122B-A10B-int4-AutoRound`**: Added DFlash speculative decoding (`z-lab/Qwen3.5-122B-A10B-DFlash`, 15 spec tokens) to the launch script for massive throughput gains.
- **`Qwen3.5-27B-Uncensored-DFlash-NVFP4`**: Updated attention backend to `flashinfer` in `llama-swap/config.yaml` to improve agentic tool-calling accuracy.
- **`Qwen3.6-27B-PrismaSCOUT-NVFP4`** & **`Qwen3.6-27B-uncensored-heretic-vllm`**: Updated attention backend to `flashinfer` to maximize quality across NVFP4 models.
- **`overnight.sh`**: Expanded script to cover all 20 registered models and added `--quality-mode full` for rigorous 69-scenario `tool-eval-bench` validation.

### Tooling
- Upgraded `tool-eval-bench` CLI to v2.1.0 to enforce strict agentic fact extraction in Hard Mode.

---

## [0.10.2] — 2026-06-25

### Changed
- **`Qwen3.5-122B-A10B-int4-AutoRound`**: Optimized launch script (`launch-qwen35-122b.sh`) for single-user interactive latency by reducing `--max-num-seqs` (10 → 3) and `--max-num-batched-tokens` (32768 → 8192).
- **`Nemotron-3-Nano-30B-A3B-NVFP4`**: Optimized prefill performance in `config.yaml.sample` to prevent 180s HTTP timeouts on large prompts. Halved context to 131k, reduced concurrency to 4, enabled chunked prefill, and added `expandable_segments` PyTorch alloc config to prevent unified-memory swap thrashing.

---

## [0.10.1] — 2026-06-17

### Removed
- **`Qwen3.5-122B-A10B-hybrid-int4fp8`** model registration removed from
  `llama-swap/config.yaml.sample` and `benchmark-models.sh`. The hybrid checkpoint
  loads successfully but generates garbled/incoherent output (confirmed even at
  temperature=0, with and without the `mods/fix-qwen3.5-hybrid-int4fp8` patches), so it
  is no longer exposed as a selectable model. The `mods/` and launch script remain in
  place for future work once the checkpoint is rebuilt. Use
  `Qwen3.5-122B-A10B-int4-AutoRound` instead.

---

## [0.10.0] — 2026-06-12

### Added
- **`mods/fix-qwen3.5-hybrid-int4fp8/`** *(spark-vllm-docker)*: New mod applying three
  stacked optimizations to the Qwen3.5-122B-A10B-int4-AutoRound inference path, lifting
  throughput from 28.3 → ~51 tok/s (+80%) on a single DGX Spark:
  - `patch_inc.py`: Patches vLLM's INC quantization backend to detect FP8 dense layers
    in a hybrid checkpoint and dispatch them through CUTLASS block-wise FP8 GEMM
    (`Fp8LinearMethod`) instead of the BF16 fallback (+8.8%). Works with vLLM 0.21+.
  - `patch_int8_lmhead.py`: INT8 LM Head v2 — replaces the per-token Python loop with a
    single batched 2D Triton GEMV kernel with `@triton.autotune` for SM121 (+~40%).
  - `host/build-hybrid-checkpoint.py`: One-time host-side script that merges MoE expert
    weights (INT4, from Intel AutoRound) with dense layer weights (FP8 E4M3, from the
    official Qwen/Qwen3.5-122B-A10B-FP8 checkpoint) into a single hybrid safetensors
    checkpoint (~9 GB smaller than the INT4 original).
  - `host/add-mtp-weights.py`: Surfaces the MTP speculative-decoding tensors already
    present in the AutoRound checkpoint by adding them to the index of the hybrid
    checkpoint, enabling MTP-2 (`num_speculative_tokens=2`, ~80% accept rate, +25%).
- **`recipes/qwen3.5-122b-hybrid-int4fp8.yaml`** *(spark-vllm-docker)*: Recipe for the
  hybrid model; includes the new mod, sets `--speculative-config mtp:2`, single-GPU,
  `--kv-cache-dtype fp8`, `--attention-backend FLASHINFER`.
- **`llama-swap/scripts/launch-qwen35-122b-hybrid.sh`**: llama-swap launch script for the
  hybrid checkpoint with adaptive `gpu_memory_utilization`, MTP-2 speculative decoding,
  and inline mod application at container start.

---

## [0.9.0] — 2026-06-12

### Added
- **`docker-compose.yml`**: New `llama-qwen35-4b` always-on service — dedicated persistent
  llama.cpp instance for Qwen3.5-4B-Q4_K_M; stays loaded regardless of llama-swap evictions,
  sized for the STT→LLM→TTS pipeline (low latency, always warm, ctx 131072).
- **`LiteLLM/complexity_hook.py`**: Custom `CustomLogger` pre-call hook that rewrites `model`
  to a complexity-tiered target before LiteLLM routes the request. Fires on all endpoints
  (including `/v1/responses`) where the native `auto_router` type is unsupported.
- **`LiteLLM/router.json`**: Semantic router config for embedding-based intent routing
  (requires `OPENAI_API_KEY` for the embedding call).
- **`scripts/start-ds4-deepseek.sh`**: Startup script for the DS4 DeepSeek node.

### Changed
- **`LiteLLM/config.yaml.sample`**: Add `auto_router1` (complexity-based, 4 tiers: SIMPLE →
  4B, MEDIUM → 27B, COMPLEX → 35B, REASONING → 122B) and `semantic-router` (embedding-based
  intent routing) model entries.
- **`docker-compose.yml`** / **`docker-compose.yml.sample`**: Mount `router.json` and
  `complexity_hook.py` into the LiteLLM container; add optional `OPENAI_API_KEY` env var.

### Chore
- **`.gitignore`**: Ignore `ds4/` (compiled binaries + model), `logs/`, `*.o`, `*.pid`.

---

## [0.8.0] — 2026-06-12

### Fixed
- **`launch-vllm-auto.sh`**: Broken `/models/vllm` volume mount when `LLM_ROOT_PATH` already
  points to the vllm directory (e.g. `/home/user/LLMs/vllm`). Script was appending `/vllm`,
  producing a double-`vllm` path that Docker auto-created as an empty directory — all vllm
  models started with an empty `/models/vllm` mount and failed with "chat template not found".
  Default fallback updated from `/home/user/LLMs` → `/home/user/LLMs/vllm`.

### Changed
- **`llama-swap/config.yaml.sample`**: Set all model `ttl: 0` (was `ttl: 3600`/`600`/`300`).
  Models now stay loaded in VRAM until the swap mechanism evicts them when a different model
  is requested, instead of auto-unloading after an idle timeout.

### Changed *(config.yaml — gitignored, applied manually)*
- **Qwen3.6-35B-A3B-FP8**: Removed `GMEM_OVERRIDE=0.7069`; model now uses adaptive
  `gpu_memory_utilization` based on free memory at launch time.
- **Qwen3.6-35B-A3B-FP8**: Fixed `MODEL_HOST_PATH` from `/models/vllm/Alibaba/…` →
  `/models/Alibaba/…` so the adaptive launcher can read `config.json` inside the llama-swap
  container (where `LLM_ROOT_PATH` is mounted as `/models`).
- **Qwen3.6-35B-A3B-FP8**: Lowered `GMEM_MIN` `0.55` → `0.40` so adaptive does not abort
  when TTS services are running and effective free memory yields u_cap ≈ 0.44.

---

## [0.7.0] — 2026-05-29

### Fixed
- `docker-compose.yml`: Comment out static vllm sidecar service; fix llama-server port to 19000
- `docker-compose.yml`: Pass `LLM_ROOT_PATH` into llama-swap container env so launch scripts
  can build correct host-side volume paths
- `.env.sample`: Add missing `REGISTRY` and `IMAGE_NAMESPACE` variables
- `.env.sample`: Make `POSTGRES_DB` and `POSTGRES_USER` configurable (were hardcoded)
- `docker-compose.yml.sample`: Fully sync structure and comments with live config

### Changed
- `docker-compose.yml`: Align live compose structure with sample for easier diffing

### Added
- Qwen3.6-27B-PrismaSCOUT-NVFP4 and Qwen3.6-27B variants to `config.yaml.sample`

### Docs
- `benchmark-models.sh`: Document usage in README
- Standardize vllm-node image tags across all model blocks; add German non-technical explanation

---

## [0.6.0] — 2026-05-18

### Security
- Remove hardcoded credentials and absolute paths from `docker-compose.yml`

### Fixed
- Qwen3.6-35B-A3B-Uncensored: Disable thinking mode; expand context to 64K
- Qwen3.6-27B: Resolve OOM crash at startup

### Docs
- Sync `docker-compose.yml.sample` with live stack configuration (secrets scrubbed)
- `config.yaml.sample`: Clarify two vllm image families (vllm-node vs vllm/vllm-openai)
- README: Add private-registry support documentation

---

## [0.5.0] — 2026-05-06

### Added
- Private registry support: `REGISTRY` and `IMAGE_NAMESPACE` env vars for GitLab, Harbor,
  Nexus, and other non-ghcr.io registries
- `benchmark-models.sh`: Interactive wizard, quality detail report, robust model unload
- `benchmark-models.sh`: Tool-eval-bench integration for tool-call quality scoring
- `benchmark-models.sh`: `--arena` mode, coherence detection, spark-arena-cli integration
- `benchmark-models.sh`: S/M/L concurrent request groups and `--resume`

### Fixed
- Issues #6, #7, #8 in setup and build scripts

### Docs
- Expand launcher reference: `GMEM_OVERRIDE`, system RAM ceiling, environment variable plumbing

---

## [0.4.0] — 2026-05-03

### Added
- **`launch-vllm-auto.sh`**: `GMEM_OVERRIDE` knob — numeric value pins `gpu_memory_utilization`
  statically; `"adaptive"` / unset computes dynamically from free memory
- 126.5 GB system RAM ceiling (`SYSTEM_RAM_CEILING_GIB`) to prevent GB10 unified-memory crash
  when total system RAM approaches the hardware limit
- 5 GiB `u_cap` buffer (`GMEM_FREE_BUFFER_GIB`) to bridge `MemAvailable` vs `cudaMemGetInfo`
  discrepancy at vLLM startup
- `VLLM_SERVE_PREFIX` env var for images whose entrypoint is already `vllm serve`
  (e.g. `vllm/vllm-openai`)
- `PRE_LAUNCH_CMD` env var for in-container patching or setup before `vllm serve`

### Fixed
- Launcher: Use `/proc/meminfo` instead of `nvidia-smi` for memory queries (GB10 compatibility)
- Launcher: Shell-only implementation (awk/sed/grep) — no Python in the minimal llama-swap image
- Adaptive gmem for mod-script models; corrected pp display in output

---

## [0.3.0] — 2026-04-28

### Added
- **`launch-vllm-auto.sh`**: Generic adaptive `--gpu-memory-utilization` for vLLM — estimates
  required VRAM from safetensor weights + KV cache + safety headroom, picks the smallest
  utilization that satisfies the estimate within `[GMEM_MIN, GMEM_MAX]`

### Fixed
- `llama-swap` dynamic VRAM allocation for 122B model; fix docker-compose networking
- `benchmark-models.sh`: Support llama-benchy installed via pip in addition to uvx
- `gpu_memory_utilization` floor for 122B raised `0.60` → `0.82`

---

## [0.2.0] — 2026-04-19

### Added
- Sample configs for LiteLLM and llama-swap (sanitized)
- `benchmark-models.sh`: S/M/L concurrent groups, `--resume`, `--arena` mode,
  coherence detection, spark-arena-cli integration
- `tool-eval-bench` runner; tuned 122B launcher for tool calling
- README, TUTORIAL.md with setup guide, benchmarks, and model download commands

### Fixed
- `benchmark-models.sh`: Stabilize script; enhance coherence checks

---

## [0.1.0] — 2026-03-29

### Added
- Unified DGX Spark / Grace-Blackwell AI orchestration stack
- llama-swap orchestrator for on-demand model loading/eviction
- vLLM support for safetensors models (FP8, NVFP4, compressed-tensors)
- llama.cpp support for GGUF models
- Ollama support for pulled models via modelfile format
- LiteLLM unified API gateway on port 14000
- GB10 unified-memory optimizations across all services
- Docker publish workflow for multiple image builds

---

<!-- version diff links — update tags in GitHub after each release -->
[Unreleased]: https://github.com/mARTin-B78/dgx-spark_lite-llm_llama-swap_vllm_llama-cpp_ollama/compare/v0.15.0...HEAD
[0.15.0]: https://github.com/mARTin-B78/dgx-spark_lite-llm_llama-swap_vllm_llama-cpp_ollama/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/mARTin-B78/dgx-spark_lite-llm_llama-swap_vllm_llama-cpp_ollama/compare/v0.13.0...v0.14.0
[0.13.0]: https://github.com/mARTin-B78/dgx-spark_lite-llm_llama-swap_vllm_llama-cpp_ollama/compare/v0.12.2...v0.13.0
[0.12.2]: https://github.com/mARTin-B78/dgx-spark_lite-llm_llama-swap_vllm_llama-cpp_ollama/compare/v0.12.1...v0.12.2
[0.12.1]: https://github.com/mARTin-B78/dgx-spark_lite-llm_llama-swap_vllm_llama-cpp_ollama/compare/v0.12.0...v0.12.1
[0.12.0]: https://github.com/mARTin-B78/dgx-spark_lite-llm_llama-swap_vllm_llama-cpp_ollama/compare/v0.11.1...v0.12.0
[0.11.1]: https://github.com/mARTin-B78/dgx-spark_lite-llm_llama-swap_vllm_llama-cpp_ollama/compare/v0.11.0...v0.11.1
[0.11.0]: https://github.com/mARTin-B78/dgx-spark_lite-llm_llama-swap_vllm_llama-cpp_ollama/compare/v0.10.2...v0.11.0
[0.10.2]: https://github.com/mARTin-B78/dgx-spark_lite-llm_llama-swap_vllm_llama-cpp_ollama/compare/v0.10.1...v0.10.2
[0.10.1]: https://github.com/mARTin-B78/dgx-spark_lite-llm_llama-swap_vllm_llama-cpp_ollama/compare/v0.10.0...v0.10.1
[0.10.0]: https://github.com/mARTin-B78/dgx-spark_lite-llm_llama-swap_vllm_llama-cpp_ollama/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/mARTin-B78/dgx-spark_lite-llm_llama-swap_vllm_llama-cpp_ollama/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/mARTin-B78/dgx-spark_lite-llm_llama-swap_vllm_llama-cpp_ollama/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/mARTin-B78/dgx-spark_lite-llm_llama-swap_vllm_llama-cpp_ollama/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/mARTin-B78/dgx-spark_lite-llm_llama-swap_vllm_llama-cpp_ollama/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/mARTin-B78/dgx-spark_lite-llm_llama-swap_vllm_llama-cpp_ollama/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/mARTin-B78/dgx-spark_lite-llm_llama-swap_vllm_llama-cpp_ollama/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/mARTin-B78/dgx-spark_lite-llm_llama-swap_vllm_llama-cpp_ollama/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/mARTin-B78/dgx-spark_lite-llm_llama-swap_vllm_llama-cpp_ollama/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/mARTin-B78/dgx-spark_lite-llm_llama-swap_vllm_llama-cpp_ollama/releases/tag/v0.1.0
