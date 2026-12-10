#!/bin/bash
# Dynamically sets --gpu-memory-utilization based on actually-free VRAM at launch time,
# preventing vLLM's startup sanity check from failing when residual CUDA memory
# from previous model containers hasn't been released yet.
#
# Usage (llama-swap cmd): /app/scripts/launch-qwen35-122b.sh ${PORT} ${host}

set -euo pipefail

PORT="${1}"
HOST="${2}"

# ── Memory query via /proc/meminfo ────────────────────────────────────────────
# nvidia-smi memory.free returns "Not Supported" on GB10 unified memory.
# /proc/meminfo in the llama-swap container reflects the host unified pool.
# CUDA sees ~121.69 GiB of the 128 GiB pool; subtract OS/driver overhead and a
# 14 GiB buffer to cover the MemAvailable→cudaMemGetInfo gap at vLLM startup.
# On GB10, MemTotal ≤ cuda_total so overhead=0, and CUDA context + driver
# consume ~11 GiB not reflected in MemAvailable (observed: 98.8 GiB available
# but only 87.59 GiB free in CUDA). 14 GiB buffer keeps us safely below that.
# Floor 0.55 accommodates the always-on 4B service + TTS consuming ~48 GiB.
#
# Wait for MemAvailable to settle before sampling it — a just-stopped model
# container's CUDA context/page cache release is async, so reading right at
# launch can undercount free memory or race an in-flight teardown.
# shellcheck source=./lib-wait-mem-stable.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib-wait-mem-stable.sh"
wait_for_stable_memory

MEM_AVAIL_KB=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
MEM_TOTAL_KB=$(awk '/^MemTotal:/{print $2}' /proc/meminfo)

GMEM=$(awk -v a="${MEM_AVAIL_KB:-0}" -v t="${MEM_TOTAL_KB:-134217728}" 'BEGIN {
    cuda_total  = 121.69;
    avail_gib   = a / 1048576;
    mem_total   = t / 1048576;
    overhead    = mem_total - cuda_total;
    if (overhead < 0) overhead = 0;
    free_gib    = avail_gib - overhead - 14;
    if (free_gib < 0) free_gib = 0;
    u = free_gib / cuda_total;
    if (u > 0.74) u = 0.74;
    if (u < 0.55) u = 0.55;
    printf "%.2f", u;
}')

AVAIL_GIB=$(awk -v k="${MEM_AVAIL_KB:-0}" 'BEGIN{printf "%.1f", k/1048576}')
echo "[122B auto-gmem] MemAvailable=${AVAIL_GIB} GiB → gpu_memory_utilization=${GMEM}"

# ── Launch ────────────────────────────────────────────────────────────────────
docker rm -f "vllm-qwen3.5-122b-${PORT}" >/dev/null 2>&1 || true  # stale same-name instance (restart race)
exec docker run --rm --name "vllm-qwen3.5-122b-${PORT}" \
    --runtime nvidia --gpus all --ipc=host --network container:llama-swap \
    -e NVIDIA_DISABLE_FORWARD_COMPATIBILITY=1 \
    -e VLLM_MARLIN_USE_ATOMIC_ADD=1 \
    -v "${LLM_ROOT_PATH:-/home/sparky/LLMs/vllm}:/models/vllm" \
    -v "/home/sparky/Docker/dgx-spark_lite-llm_llama-swap_vllm_llama-cpp_ollama/vllm/build/spark-vllm-docker/mods:/mods" \
    --entrypoint /bin/bash \
    vllm-node:latest \
    -c "cd /mods/fix-qwen3.5-autoround && bash ./run.sh && exec vllm serve /models/vllm/Alibaba/Qwen3.5-122B-A10B-int4-AutoRound \
    --served-model-name Qwen3.5-122B-A10B-int4-AutoRound \
    --chat-template /models/vllm/Alibaba/Qwen3.5-122B-A10B-int4-AutoRound/chat_template-tool-strict.jinja \
    --host "${HOST}" --port "${PORT}" \
    --gpu-memory-utilization "${GMEM}" \
    --max-model-len 8192 \
    --max-num-seqs 3 \
    --max-num-batched-tokens 8192 \
    --max-cudagraph-capture-size 10 \
    --kv-cache-dtype fp8 \
    --load-format fastsafetensors \
    --trust-remote-code \
    --attention-backend FLASHINFER \
    --enable-prefix-caching \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --reasoning-parser qwen3 \
    --speculative-config '{"method":"dflash","model":"z-lab/Qwen3.5-122B-A10B-DFlash","num_speculative_tokens":15}' \
    --default-chat-template-kwargs '{"enable_thinking": true}'"
