#!/usr/bin/env bash
# Qwen4-35B-A3B FP8 (stock vLLM day-0 image, no patches) + MTP x1. Weights 56 GiB on disk.
# Spark findings (tonyd2wild/Qwen4-35B-A3B-DGX-Spark, NVIDIA forum 388002/391203, vLLM blog):
#  - n-gram (Engram) table must be disk-offloaded: default RAM/GPU copy costs ~33 GiB of the vLLM budget (73 vs 41 GiB used);
#    keep weights on local NVMe (table is read from SSD every step, ~-1.5% decode).
#  - kv fp8, not nvfp4: NVFP4 KV needs patched flashinfer (SM121a) + custom image; fp8 works on the stock image.
#  - MTP=1 beats the recipe's MTP=3 on GB10 (bandwidth bound); GB10 freezes (no OOM kill) when over-committed.
# Fixed KV pool (--kv-cache-memory-bytes) keeps the footprint ~41 + KV + ~2 GiB. Guard needs 64 GiB free incl. reserve.
# Overrides (no llama-swap restart): QWEN4_IMAGE/GMU/CTX/SEQS/KV_BYTES/KV_DTYPE/MTP/REQUIRED_GIB via runtime/qwen4.env (not committed).
set -euo pipefail
port=${1:?port required}
host=${2:-0.0.0.0}
override="$(dirname "$0")/../runtime/qwen4.env"
[[ -f $override ]] && . "$override"
image=${QWEN4_IMAGE:-vllm/vllm-openai:qwen4}
gmu=${QWEN4_GMU:-0.62}
ctx=${QWEN4_CTX:-131072}
seqs=${QWEN4_SEQS:-4}
kv_bytes=${QWEN4_KV_BYTES:-6000000000}
kv_dtype=${QWEN4_KV_DTYPE:-fp8}
mtp=${QWEN4_MTP:-1}
extra=${QWEN4_EXTRA:-}  # TRIAL ONLY
models=/home/sparky/LLMs/qwen4

# shellcheck source=./lib-wait-mem-stable.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib-wait-mem-stable.sh"
wait_for_gmem_release 60000000 30

export GUARD_FLOOR_GIB="${QWEN4_GUARD_FLOOR_GIB:-2}"
exec bash "$(dirname "$0")/guard-large-model.sh" "vllm-qwen4-35b-a3b-fp8-$port" "${QWEN4_REQUIRED_GIB:-64}" \
  --ipc=host --shm-size 16g --ulimit memlock=-1 --ulimit stack=67108864 \
  -e VLLM_USE_RUST_FRONTEND=1 -e HF_HUB_OFFLINE=1 -e VLLM_MARLIN_USE_ATOMIC_ADD=0 \
  -v "$models/Qwen4-35B-A3B-FP8:/models/qwen4:ro" \
  -v "$models/runtime-cache:/root/.cache" \
  "$image" /models/qwen4 \
  --served-model-name Qwen4-35B-A3B-FP8 \
  --host "$host" --port "$port" \
  --trust-remote-code --load-format safetensors --dtype bfloat16 \
  --engram-config '{"disk_offload":true}' \
  --max-model-len "$ctx" --gpu-memory-utilization "$gmu" --kv-cache-memory-bytes "$kv_bytes" \
  --max-num-seqs "$seqs" --max-num-batched-tokens 4096 --disable-flashinfer-autotune --moe-backend marlin \
  --compilation-config "{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"max_decode_cudagraph_capture_requests\":$seqs}" \
  --kv-cache-dtype "$kv_dtype" --attention-config.indexer_kv_dtype fp8 \
  --enable-prefix-caching --enable-auto-tool-choice $extra \
  --tool-call-parser qwen4 --reasoning-parser qwen4 \
  --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$mtp,\"index_share_for_mtp_iteration\":true}"
