# GLM-5.3-Flash (EXL3 2.05bpw + DFlash2 K=5): RAM requirements on a DGX Spark (GB10)

Measured 2026-11-02/03 on a Spark that also runs the LiteLLM / llama-swap stack. F = measured here, C = claim from the upstream recipe/issue #3 (not re-measured), D = derived arithmetic.

## Short version
- Unified memory: 121.7 GiB total, shared by GPU and host. `nvidia-smi` shows N/A, use `torch.cuda.mem_get_info()` or the vLLM startup log. (F)
- Weights alone are ~80 GiB (79.96 GiB loaded; 85.23 GB on disk). (F)
- Stable here: GPU fraction 0.76-0.78, 1 sequence, context 262144. 0.80 was not stable alongside other services (5 container stops). (F)
- Before launch, vLLM must see >= GMU x 121.69 GiB CUDA-free: 0.76 = 92.5, 0.78 = 94.9, 0.80 = 97.4, 0.85 = 103.4 GiB. (D)
- vLLM sees ~5-6 GiB less than a separate `torch.cuda.mem_get_info()` reading, so have ~100-105 GiB free by the torch measure for 0.78. Seen: 104.9 GiB (torch) before a launch where vLLM saw 99.5 GiB. (F)
- Host headroom after load is only ~3-6 GiB (see below). Everything else on the box must stay small.

## GPU side (what vLLM reserves)
| GMU | Reserved (D) | KV pool @ ctx 262144, seqs 1, async off, drafter block 1024, indexer rightsize (F) |
|---|---|---|
| 0.76 | 92.5 GiB | 5.56 GiB = 376k tokens (1.43x) |
| 0.78 | 94.9 GiB | 11.5 GiB = 783k tokens (2.99x) |
| 0.80 | 97.4 GiB | 14.9 GiB = 1.01M tokens |
- Without the issue #3 KV fixes (async scheduling on, default drafter block): ~14.5-15 GiB KV per sequence regardless of context; 16.34 GiB needed at 262144 context; at 0.80 only ~11.6 GiB KV (about 11.7k tokens, so ctx 8192). (F)
- Each +0.01 of GMU costs ~1.2 GiB of host headroom (0.01 x 121.69). (D)

## Page cache counts against CUDA-free (GB10)
- After reading the 79 GiB of weights, `MemAvailable` showed 100+ GiB while CUDA saw only ~14 GiB free. (F)
- Run `sync; echo 3 | sudo tee /proc/sys/vm/drop_caches` right before each launch. Each launch re-reads the weights and refills ~6 GiB of cache, so a drop helps one attempt. (F)

## Host side (what is left for everything else)
- Idle host usage with desktop open: ~10 GiB real allocations (14.8 GiB by MemTotal - MemAvailable). Desktop apps ~5 GiB (VS Code ~2.4, Brave ~1.0, Tabby ~0.7, GNOME ~0.5), containers ~0.85 GiB. (F)
- Lowest MemAvailable with GLM loaded: 3.29 GiB (0.76, ~80 min), 4.89 GiB (0.78, full 88-scenario run), 5.69 GiB (llama-benchy pass). (F)
- Kills: 0.80 died at 2.85-3.2 GiB MemAvailable; one 0.78 run died at 3.00 GiB during a long prefill; one 0.76 / 4-sequence run died at 2.96 GiB at depth 8192. Later 0.76 runs with 2 and 4 sequences completed (min 7.8 and 6.0 GiB), so multi-sequence stability depends on what else is running. (F)
- Guard floor used for GLM: 3 GiB (`GUARD_FLOOR_GIB`, default for other models stays 10 GiB). (F)
- Upstream claims (author's dedicated box): GPU fraction 0.90 leaves ~6 GB, the first request allocates ~4.4 GB outside the profiler budget (JIT), the first prompt over 7168 tokens ~2.5 GB more, then NV_ERR_NO_MEMORY / Xid 31 or a hang; keep >= 13 GB free after init; 0.80 at ctx 262144 gave ~20 GB host free. (C)

## Must be off or small while GLM runs
- Other large models (Qwen3.8 etc.) and the speech stack: TTS/STT containers (Riva, faster-qwen3-tts, voice creator, parakeet). (F)
- Any LiteLLM client that requests Qwen on a timer (we saw :05/:20/:35/:50) will evict GLM or fight for memory. (F)
- earlyoom with `-m 8,4` SIGTERMs vLLM near 8% available; we ran with it off or relaxed. (F)
- Desktop apps: closing VS Code, Brave and Tabby frees ~4-5 GiB. (F)

## Pre-launch checklist
1. `curl -s localhost:28080/running` shows nothing else loaded.
2. Verify weights: `sha256sum -c` of all 12 shards (3 shards were once sparse/corrupt and gave garbage output).
3. Drop page cache (above); confirm CUDA-free by torch >= ~100 GiB for GMU 0.78.
4. Stop TTS/STT and timers that request other models; quit desktop apps if aiming for GMU 0.80.
5. Launch with ctx 262144, 1 sequence, `ONE_SPARK_ASYNC=0`, `ONE_SPARK_DRAFT_BLOCK=1024`, `GLM53_INDEXER_WORKSPACE=rightsize`; watch `MemAvailable` (must stay above the 3 GiB floor).

## Not verified
- Why decode speed varies 12-30 tok/s between runs; whether 0.80 is stable on a dedicated Spark; multi-sequence behaviour beyond the runs above.
