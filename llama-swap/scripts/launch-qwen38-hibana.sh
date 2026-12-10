#!/usr/bin/env bash
# UNTESTED / BENCHMARK-PENDING: Hibana Qwen3.8-Flash-Next candidate (see docs/QWEN38-FLASHNEXT-HIBANA.md).
# Uses the image built from vllm/hibana-flashnext/compose.yaml and the same settings, but runs it through the
# memory guard (docker run) so it is serialized with the other large models. Weights must already be downloaded.
# PROFILE=fast (default) | exact; HIBANA_DRAFT_VOCAB=0 (full vocab, default) | 131072 (English/code speed).
set -euo pipefail
port=${1:?port required}
host=${2:-0.0.0.0}
[[ "$port" =~ ^[0-9]+$ ]] || exit 64
profile=${PROFILE:-fast}
[[ "$profile" =~ ^(fast|exact)$ ]] || { echo "PROFILE must be fast or exact" >&2; exit 64; }
vocab=${HIBANA_DRAFT_VOCAB:-0}
[[ "$vocab" =~ ^[0-9]+$ ]] || exit 64
base=${HIBANA_BASE_DIR:-/home/sparky/LLMs/vllm/Alibaba/Qwen3.8-Flash-Next}
# Memory arithmetic: Hibana load peak is 63.8 GiB + HIBANA_HOST_FLOOR_GIB. Defaults (floor 12, guard 88; guard based on measured ~80 GiB real use) are the safe
# production values. For the benchmark window ONLY, set via the llama-swap model `env:` (never change the defaults):
#   HIBANA_HOST_FLOOR_GIB=5 -> 63.8 + 5 = 68.8 GiB, so HIBANA_GUARD_REQUIRED_GIB=72 is the lowest sensible guard value;
#   GUARD_FLOOR_GIB (guard watchdog floor, read by guard-large-model.sh) may be set alongside.
# Lowering these is benchmark-window only: less host headroom risks OOM-killing the machine.
exec bash "$(dirname "$0")/guard-large-model.sh" "qwen38-hibana-$port" "${HIBANA_GUARD_REQUIRED_GIB:-88}" \
  --init --stop-timeout 60 --ipc host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -v /home/sparky/LLMs/qwen38/flashnext-hf:/hf:ro \
  -v "${HIBANA_DATA_DIR:-$base/hibana-data}":/data \
  -v "${HIBANA_KERNEL_CACHE:-$base/hibana-kernels}":/root/.cache \
  -e HIBANA_HF_CACHE=/hf -e HIBANA_RESULTS=/data -e HF_HUB_OFFLINE=1 \
  -e HIBANA_SSD=0 -e HIBANA_HOST_FLOOR_GIB="${HIBANA_HOST_FLOOR_GIB:-12}" -e HIBANA_VISION=1 \
  -e HIBANA_DRAFT_VOCAB="$vocab" \
  --entrypoint hibana \
  "${HIBANA_IMAGE:-workbench/hibana-flashnext:f78aa363-d474b74d}" \
  serve flashnext "--$profile" --no-fetch --host "$host" --port "$port" \
  --context-length 262144 --proposer mtp
