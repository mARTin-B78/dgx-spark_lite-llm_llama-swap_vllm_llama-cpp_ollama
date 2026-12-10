# Kolibri-1 (Aleph-Alpha) on DGX Spark GB10 (arm64, CUDA 13).
# Official aleph-alpha-inference image is amd64-only; this adds the pure-Python
# vLLM plugin (needs vllm>=0.29,<0.30) onto the upstream multi-arch vLLM image.
# Build: docker build -t vllm-kolibri:0.29.0-aai1.0.0 vllm/kolibri
FROM vllm/vllm-openai:v0.29.0
RUN pip install --no-cache-dir "aleph-alpha-inference==1.0.0" \
 && pip check || true
