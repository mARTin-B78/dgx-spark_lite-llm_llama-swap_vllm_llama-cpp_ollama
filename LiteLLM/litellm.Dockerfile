# litellm.Dockerfile
# Pin the signed stable release; floating tags were affected by the Oct 2026 incident.
FROM ghcr.io/berriai/litellm-database:v1.108.0@sha256:80c91fd00cc039e8880474f539544b919f14cd258a22f22ce4218b864c4ff14a

# Local, in-process prompt compression callback. Provider credentials remain
# owned by LiteLLM; this is inert until an external alias is explicitly
# allowlisted through HEADROOM_EXTERNAL_MODELS.
RUN python -m ensurepip --upgrade \
    && python -m pip install --no-cache-dir "headroom-ai==0.37.0"
