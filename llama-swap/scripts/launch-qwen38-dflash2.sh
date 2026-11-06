#!/usr/bin/env bash
# Qwen3.8-27B NVFP4 + DFlash2 (SGLang), guarded: serialized, MemAvailable pre-check, log in runtime/.
set -euo pipefail
port=${1:?port required}
host=${2:-0.0.0.0}
exec bash "$(dirname "$0")/guard-large-model.sh" "sglang-qwen38-dflash2-$port" 60 \
  --ipc host --ulimit memlock=-1 --ulimit stack=67108864 \
  --security-opt seccomp=unconfined \
  -v /home/sparky/LLMs/qwen38/RadixArk/Qwen3.8-27B-NVFP4:/models/qwen38:ro \
  -v /home/sparky/LLMs/qwen38/z-lab/Qwen3.8-27B-DFlash2:/models/dflash2:ro \
  lmsysorg/sglang:dev-qwen38-27b-dflash2 \
  python3 -m sglang.launch_server \
  --model-path /models/qwen38 --served-model-name Qwen3.8-27B-NVFP4-DFlash2 \
  --host "$host" --port "$port" \
  --attention-backend flashinfer --kv-cache-dtype fp8_e4m3 \
  --mem-fraction-static 0.58 --chunked-prefill-size 2048 \
  --context-length 262144 --allow-auto-truncate \
  --max-total-tokens 131072 \
  --mamba-ssm-dtype float32 --mamba-radix-cache-strategy extra_buffer_lazy \
  --max-running-requests 2 --max-mamba-cache-size 8 \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path /models/dflash2 \
  --speculative-num-draft-tokens 8 \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
  --stream-interval 1 --sleep-on-idle \
  --trust-remote-code
