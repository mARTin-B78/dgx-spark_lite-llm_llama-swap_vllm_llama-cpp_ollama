#!/usr/bin/env bash
# Qwen4-35B-A3B uncensored NVFP4 + DFlash2 block drafter (K=7, dynamic depth), third-party patched vLLM image.
# Source: github.com/myllmbox/qwen4-35B-A3B-recipe (recipe.yaml), image pinned by digest (README of that repo).
# Weights ~47 GiB (benthecarman/Qwen4-35B-A3B-uncensored-NVFP4) + ~0.8 GiB drafter (RadixArk/Qwen4-35B-A3B-Dflash2).
# Deviations from the recipe (fit the GB10 budget, safe ceiling ~0.78 of unified memory, other containers stay up):
#  - recipe GMU 0.80 / engram in GPU (~96 GiB) -> n-gram table disk-offloaded (~20 GiB less on GPU, ~-1.5% decode),
#    measured footprint: 24.41 GiB GPU weights + 5.59 GiB fixed NVFP4 KV = ~40.6 GiB host RAM delta (disk_offload:true);
#    fixed KV pool (--kv-cache-memory-bytes, NVFP4 KV), GMU 0.38, guard 44 GiB, ctx 131072, 4 seqs, batched tokens 4096.
#  - cpuset 5-9,15-19 (the 3.9 GHz X925 cores) kept from the recipe; QWEN4N_CPUSET="" disables it.
# Overrides (no llama-swap restart): QWEN4N_IMAGE/GMU/CTX/SEQS/BATCHED/KV_BYTES/CPUSET/REQUIRED_GIB/OVERRIDE_GEN_CFG/EXTRA via runtime/qwen4-nvfp4.env (not committed).
set -euo pipefail
port=${1:?port required}
host=${2:-0.0.0.0}
override="$(dirname "$0")/../runtime/qwen4-nvfp4.env"
[[ -f $override ]] && . "$override"
image=${QWEN4N_IMAGE:-myllmbox/qwen4-35b-a3b-vllm@sha256:1165ebc90b8e0b4aadcf381649a51fc00723a58168e7f31b7bd1373b69ee9e6b}
gmu=${QWEN4N_GMU:-0.38}
required_gib=${QWEN4N_REQUIRED_GIB:-44}
ctx=${QWEN4N_CTX:-131072}
seqs=${QWEN4N_SEQS:-4}
batched=${QWEN4N_BATCHED:-4096}
kv_bytes=${QWEN4N_KV_BYTES:-6000000000}
cpuset=${QWEN4N_CPUSET-5-9,15-19}
gen_cfg=${QWEN4N_OVERRIDE_GEN_CFG-'{"min_p":0.05,"presence_penalty":0.2}'}
extra=${QWEN4N_EXTRA:-}
models=/home/sparky/LLMs/qwen4
mkdir -p "$models/runtime-cache-nvfp4"

# shellcheck source=./lib-wait-mem-stable.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib-wait-mem-stable.sh"
wait_for_gmem_release 46000000 30

export GUARD_FLOOR_GIB="${QWEN4N_GUARD_FLOOR_GIB:-2}"
exec bash "$(dirname "$0")/guard-large-model.sh" "vllm-qwen4-35b-a3b-nvfp4-dflash2-$port" "$required_gib" \
  --ipc=host --shm-size 16g --ulimit memlock=-1 --ulimit stack=67108864 ${cpuset:+--cpuset-cpus "$cpuset"} \
  -e VLLM_USE_RUST_FRONTEND=1 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e TORCH_CUDA_ARCH_LIST=12.1a -e FLASHINFER_CUDA_ARCH_LIST=12.1a \
  -e TRITON_CACHE_DIR=/cache/triton -e VLLM_CACHE_ROOT=/cache/vllm-cache -e FLASHINFER_WORKSPACE_BASE=/cache/flashinfer-workspace \
  -e PYTHONUNBUFFERED=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e MALLOC_MMAP_THRESHOLD_=65536 -e MALLOC_TRIM_THRESHOLD_=131072 \
  -e MBX_DEPTH_MODE=dynamic -e MBX_DEPTH_MIN=2 -e MBX_DEPTH_START=7 -e MBX_DEPTH_WINDOW=48 \
  -e MBX_DEPTH_PROMOTE=35,20 -e MBX_DEPTH_DEMOTE=8,4 -e "MBX_DEPTH_CEIL=[4 -> 6, 8 -> 5]" \
  -e MBX_DEPTH_SYNCFREE=1 -e MBX_DFLASH_DRAFT_HEAD=nvfp4 \
  -v "$models/Qwen4-35B-A3B-uncensored-NVFP4:/models/Qwen4-35B-A3B-uncensored-NVFP4:ro" \
  -v "$models/Qwen4-35B-A3B-Dflash2:/models/Qwen4-35B-A3B-Dflash2:ro" \
  -v "$models/runtime-cache-nvfp4:/cache" \
  --entrypoint vllm "$image" serve /models/Qwen4-35B-A3B-uncensored-NVFP4 \
  --served-model-name Qwen4-35B-A3B-NVFP4-DFlash2 \
  --host "$host" --port "$port" \
  --trust-remote-code --dtype bfloat16 \
  --engram-config '{"disk_offload":true}' \
  --max-model-len "$ctx" --gpu-memory-utilization "$gmu" --kv-cache-memory-bytes "$kv_bytes" \
  --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8 \
  --moe-backend marlin --mamba-ssm-cache-dtype bfloat16 --block-size 1344 \
  --max-num-seqs "$seqs" --max-num-batched-tokens "$batched" \
  --async-scheduling --enable-prefix-caching --enable-prompt-tokens-details --disable-flashinfer-autotune \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
  ${gen_cfg:+--override-generation-config "$gen_cfg"} \
  --speculative-config '{"method":"dflash","model":"/models/Qwen4-35B-A3B-Dflash2","num_speculative_tokens":7,"rejection_sample_method":"block","draft_sample_method":"probabilistic","kv_cache_dtype":"bfloat16"}' $extra
