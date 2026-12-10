"""Request-lifetime admission for configured local inference deployments."""
import asyncio
import logging
from contextvars import ContextVar
from importlib.metadata import version
import os
from urllib.parse import urlsplit
from fastapi import HTTPException

from priority_hook import CustomLogger, body_priority

logger = logging.getLogger("gpu_priority_hook")
_request = ContextVar("gpu_admission_request", default=None)
_gate = None
_INFERENCE = {"completion", "acompletion", "text_completion", "atext_completion", "embedding", "aembedding", "speech", "aspeech", "transcription", "atranscription", "image_generation", "aimage_generation", "responses", "aresponses"}
_STT = {"transcription", "atranscription", "audio_transcription"}
_TTS = {"speech", "aspeech", "text_to_speech"}

ALIAS_TO_BACKEND_MODEL = {
    "dgx-spark-local": "openai/Huihui-Qwen3.8-27B-abliterated-FP8",
    "default": "openai/Qwen3.8-27B-NVFP4-DFlash2",
    "reasoning": "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free",
    "coding-strong": "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free",
    "coding-fast": "openrouter/nvidia/nemotron-3.5-lightning:free",
    "long-context": "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free",
    "vision": "openrouter/nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "ocr": "openrouter/nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "local-vision": "openai/Qwen3-VL-30B-A3B-Instruct-FP8",
    "local-uncensored": "openai/Qwen3.8-27B-Uncensored-NVFP4-DFlash2",
    "local-coding-fast": "openai/Qwen3.8-Flash-Next-NVFP4",
    "local-coding-strong": "openai/Qwen3.8-Flash-Next-NVFP4",
    "local-long-context": "openai/Nemotron-3-Super-120B-A12B-NVFP4",
    "Qwen3.5-4B-Q4_K_M-always-on": "openai/Qwen3.5-4B-Q4_K_M",
    "auto_router1": "openai/Qwen3.5-4B-Q4_K_M",
    "local-stt": "parakeet-tdt-0.6b-v3",
    "local-tts-Qwen3-VoiceDesign": "openai/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
    "local-tts-Qwen3-VoiceClone": "openai/Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    "local-tts-Qwen3-Customvoice": "openai/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
    "local-tts-Qwen3-Streaming": "openai/Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    "local-tts-streaming": "openai/Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    "tts-1": "openai/Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    "magpie-tts": "openai/magpie",
    "local-tts": "openai/magpie",
    "claude-code-pool": "anthropic/claude-3-7-sonnet",
    "claude-api-backup": "openrouter/openrouter/free",
    "ocr-background": "openai/baidu/Unlimited-OCR",
    "local-ocr": "openai/kdl-frontier-parser-nano",
    "tts-background": "openai/tts-1",
    "tts-realtime": "openai/tts-1",
    "Nemotron-3-Nano-4B-FP8": "openai/Qwen3.5-4B-Q4_K_M",
}

DEFAULT_MODEL_MAX_TOKENS_CAP = {
    "local-ocr": 4096,
    "ocr-kdl-frontier-parser-nano": 4096,
}


def _model_max_tokens_caps() -> dict:
    caps = dict(DEFAULT_MODEL_MAX_TOKENS_CAP)
    raw = os.getenv("MODEL_MAX_TOKENS_CAP", "")
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry or "=" not in entry:
            continue
        name, val_str = entry.split("=", 1)
        name = name.strip()
        if not name:
            continue
        try:
            val = int(val_str.strip())
        except ValueError:
            logger.warning("Ignoring invalid MODEL_MAX_TOKENS_CAP entry for %s", name)
            continue
        if val > 0:
            caps[name] = val
    return caps


def _clamp_model_max_tokens(data: dict, raw_model: str) -> None:
    if not isinstance(data, dict) or not raw_model:
        return
    caps = _model_max_tokens_caps()
    cap = caps.get(raw_model)
    if cap is None:
        resolved = ALIAS_TO_BACKEND_MODEL.get(raw_model)
        if resolved:
            cap = caps.get(resolved)
    if cap is None:
        return
    mt = data.get("max_tokens")
    mct = data.get("max_completion_tokens")
    if isinstance(mt, int) and not isinstance(mt, bool) and mt > cap:
        data["max_tokens"] = cap
    if isinstance(mct, int) and not isinstance(mct, bool) and mct > cap:
        data["max_completion_tokens"] = cap
    if mt is None and mct is None:
        data["max_tokens"] = cap


def priority_tier_name(priority: object) -> str:
    if priority is None or not isinstance(priority, int):
        return "P2-Normal"
    if priority >= 90:
        return "P0-Realtime"
    if priority >= 70:
        return "P1-Interactive"
    if priority >= 50:
        return "P2-Normal"
    if priority >= 30:
        return "P3-Automation"
    return "P4-Background"


def reject_pre_call(data: dict, status_code: int = 400, detail: str = "Request rejected"):
    raw_model = (data.get("model") or "").strip()
    if raw_model:
        data.setdefault("metadata", {})["model_group"] = raw_model
        if raw_model in ALIAS_TO_BACKEND_MODEL:
            data["model"] = ALIAS_TO_BACKEND_MODEL[raw_model]
    raise HTTPException(status_code, detail)


def enabled():
    return os.getenv("GPU_PRIORITY_ENABLED", "false").lower() in ("1", "true")


def endpoint(url):
    if not isinstance(url, str):
        return None
    try:
        parsed = urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password:
            return None
        return parsed.hostname.lower(), parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError:
        return None


def configured_endpoints():
    entries = os.getenv("GPU_PRIORITY_ENDPOINTS", "").split(",")
    result = set()
    for entry in entries:
        entry = entry.strip()
        if not entry:
            continue
        parsed = endpoint("http://" + entry)
        if parsed is None or "/" in entry or "?" in entry or "#" in entry:
            raise RuntimeError("Invalid GPU_PRIORITY_ENDPOINTS")
        result.add(parsed)
    if not result:
        raise RuntimeError("GPU_PRIORITY_ENDPOINTS is required")
    return result


def admission():
    global _gate
    if _gate is None:
        from redis.asyncio import Redis
        from gpu_admission import GPUAdmission
        client = Redis(host=os.getenv("REDIS_HOST", "redis"), port=int(os.getenv("REDIS_PORT", "6379")), password=os.getenv("REDIS_PASSWORD") or None, socket_connect_timeout=2, socket_timeout=2)
        _gate = GPUAdmission(
            client,
            lease_ttl=float(os.getenv("GPU_PRIORITY_LEASE_TTL", "120")),
            reserved_p0_waiters=int(os.getenv("GPU_PRIORITY_P0_RESERVED_WAITERS", "1")),
            p0_execution_slots=int(os.getenv("GPU_PRIORITY_P0_EXECUTION_SLOTS", "1")))
    return _gate


class RequestState:
    def __init__(self):
        self.priority = 40
        self.lease = None
        self.lock = asyncio.Lock()
        self.task = None
        self.watcher = None

    async def watch(self):
        await self.lease.lost.wait()
        self.task.cancel()


class GPUAdmissionMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not enabled():
            return await self.app(scope, receive, send)
        state = RequestState()
        token = _request.set(state)
        try:
            state.task = asyncio.create_task(self.app(scope, receive, send))
            try:
                await state.task
            except asyncio.CancelledError:
                if state.lease is not None and state.lease.lost.is_set():
                    raise RuntimeError("Local GPU admission lease lost") from None
                raise
        finally:
            if state.watcher is not None:
                state.watcher.cancel()
                await asyncio.gather(state.watcher, return_exceptions=True)
            if state.lease is not None:
                cleanup = asyncio.create_task(state.lease.release())
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    await cleanup
                    raise
            _request.reset(token)


class GPUHook(CustomLogger):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        key_metadata = getattr(user_api_key_dict, "metadata", None)
        key_priority = key_metadata.get("priority") if isinstance(key_metadata, dict) else None

        state = _request.get()
        if state is not None:
            priority = body_priority(key_metadata)
            state.priority = 40 if priority is None else priority

        raw_model = (data.get("model") or "").strip()

        # Inject deduplicated tags
        metadata = data.setdefault("metadata", {})
        tags = metadata.setdefault("tags", [])
        tier = priority_tier_name(key_priority)
        p_tag = f"priority:{tier}"
        if p_tag not in tags:
            tags.append(p_tag)
        if raw_model:
            a_tag = f"alias:{raw_model}"
            if a_tag not in tags:
                tags.append(a_tag)

        if raw_model:
            if raw_model in ALIAS_TO_BACKEND_MODEL:
                metadata["model_group"] = raw_model
            _clamp_model_max_tokens(data, raw_model)

        if data.get("reject"):
            reject_pre_call(data, data.get("reject_status", 400), data.get("reject_detail", "Pre-call rejection"))

        return data

    async def async_pre_call_deployment_hook(self, kwargs, call_type=None):
        call_type = getattr(call_type, "value", call_type)
        if not enabled() or call_type in _STT | _TTS or call_type not in _INFERENCE or endpoint(kwargs.get("api_base")) not in configured_endpoints():
            return kwargs
        state = _request.get()
        if state is None:
            raise RuntimeError("Local GPU admission request context missing")
        async with state.lock:
            if state.lease is None:
                from gpu_admission import AdmissionError, AdmissionQueueFull, AdmissionTimeout
                started = asyncio.get_running_loop().time()
                try:
                    state.lease = await admission().acquire(state.priority)
                except AdmissionQueueFull:
                    raise HTTPException(429, "Local GPU admission queue full") from None
                except AdmissionError as exc:
                    logger.error("GPU admission failed (priority=%s): %s: %s", state.priority, type(exc).__name__, exc)
                    detail = "timed out waiting for the GPU" if isinstance(exc, AdmissionTimeout) else "storage error"
                    raise HTTPException(503, f"Local GPU admission unavailable ({detail})") from None
                finally:
                    elapsed = asyncio.get_running_loop().time() - started
                    if elapsed > 1:
                        logger.warning("GPU admission wait %.3fs (priority=%s)", elapsed, state.priority)
                state.watcher = asyncio.create_task(state.watch())
            if state.lease.lost.is_set():
                raise RuntimeError("Local GPU admission lease lost")
        return kwargs


def install_middleware():
    if not enabled():
        return
    if version("litellm") not in ("1.100.0", "1.106.6", "1.108.0"):
        raise RuntimeError("GPU admission requires verified LiteLLM 1.100.0, 1.106.6 or 1.108.0")
    configured_endpoints()
    from litellm.proxy.proxy_server import app
    if app.middleware_stack is None:
        raise RuntimeError("LiteLLM middleware stack unavailable")
    if not isinstance(app.middleware_stack, GPUAdmissionMiddleware):
        app.middleware_stack = GPUAdmissionMiddleware(app.middleware_stack)
        print("[gpu_priority_hook] GPU admission middleware installed", flush=True)


proxy_handler_instance = GPUHook()

# Also install at callback import: LITELLM_WORKER_STARTUP_HOOKS alone left requests unwrapped
# (idempotent; ponytail: remove once the startup-hook path is confirmed working).
try:
    install_middleware()
except (ImportError, RuntimeError) as exc:  # proxy_server not importable yet (tests, early import)
    print(f"[gpu_priority_hook] middleware install deferred: {exc}", flush=True)
