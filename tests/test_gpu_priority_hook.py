"""Focused lifecycle self-check; python3 tests/test_gpu_priority_hook.py."""
import asyncio
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "LiteLLM"))
import gpu_priority_hook as gpu


class Lease:
    def __init__(self):
        self.lost = asyncio.Event()
        self.releases = 0

    async def release(self):
        self.releases += 1


class Gate:
    def __init__(self):
        self.calls = []
        self.lease = Lease()

    async def acquire(self, priority):
        self.calls.append(priority)
        return self.lease


async def check():
    os.environ["GPU_PRIORITY_ENABLED"] = "true"
    os.environ["GPU_PRIORITY_ENDPOINTS"] = "llama-swap:8080,tts:8000"
    hook = gpu.proxy_handler_instance
    scope = {"type": "http"}
    async def receive():
        return {"type": "http.request", "body": b""}
    async def send(message):
        assert gpu._gate.lease.releases == 0
    for call in ("acompletion", "aspeech", "speech", "atranscription", "transcription", "text_to_speech", "audio_transcription"):
        gate = gpu._gate = Gate()
        async def app(scope, receive, send):
            await hook.async_pre_call_hook(SimpleNamespace(metadata={"priority": 100}), None, {"priority": 999}, call)
            kwargs = {"api_base": "http://tts:8000/v1"}
            await asyncio.gather(hook.async_pre_call_deployment_hook(kwargs, call), hook.async_pre_call_deployment_hook(kwargs, call))
            await hook.async_pre_call_deployment_hook({"api_base": "https://cloud.example/v1"}, call)
            await send({"type": "http.response.start", "status": 200})
            await asyncio.sleep(0)
            await send({"type": "http.response.body", "body": b"chunk", "more_body": True})
            await send({"type": "http.response.body", "body": b"end"})
        await gpu.GPUAdmissionMiddleware(app)(scope, receive, send)
        assert gate.calls == ([0] if call == "acompletion" else [])
        assert gate.lease.releases == (1 if call == "acompletion" else 0)
        assert gpu._request.get() is None
    for mode in ("error", "cancel", "lost"):
        gate = gpu._gate = Gate()
        started = asyncio.Event()
        async def app(scope, receive, send):
            await hook.async_pre_call_deployment_hook({"api_base": "http://tts:8000"}, "acompletion")
            started.set()
            if mode == "error":
                raise ValueError("test")
            await asyncio.Event().wait()
        task = asyncio.create_task(gpu.GPUAdmissionMiddleware(app)(scope, receive, send))
        await started.wait()
        if mode == "cancel":
            task.cancel()
        elif mode == "lost":
            gate.lease.lost.set()
        try:
            await task
        except (ValueError, asyncio.CancelledError, RuntimeError):
            pass
        else:
            raise AssertionError("error/cancel/loss was swallowed")
        assert gate.lease.releases == 1
    gate = gpu._gate = Gate()
    for base, call in (("http://tts.remote.example:8000", "aspeech"), ("http://tts:8000", "pass_through_endpoint")):
        await hook.async_pre_call_deployment_hook({"api_base": base}, call)
    assert gate.calls == []
    try:
        await hook.async_pre_call_deployment_hook({"api_base": "http://tts:8000"}, "acompletion")
    except RuntimeError:
        pass
    else:
        raise AssertionError("missing context admitted local work")
    # Speech must progress while the shared LLM gate cannot grant a lease.
    class BlockedGate(Gate):
        async def acquire(self, priority):
            await asyncio.Event().wait()
    gpu._gate = BlockedGate()
    for call in ("speech", "aspeech", "transcription", "atranscription"):
        await asyncio.wait_for(hook.async_pre_call_deployment_hook(
            {"api_base": "http://tts:8000", "stream": True}, SimpleNamespace(value=call)), .1)
    for failure in (False, True):
        from gpu_admission import AdmissionTimeout
        class SlowGate(Gate):
            async def acquire(self, priority):
                if failure:
                    raise AdmissionTimeout("test")
                return self.lease
        gpu._gate = SlowGate()
        async def app(scope, receive, send):
            with patch.object(gpu.asyncio, "get_running_loop") as loop:
                loop.return_value.time.side_effect = [0, 1.1]
                await hook.async_pre_call_deployment_hook({"api_base": "http://tts:8000"}, "acompletion")
        with patch.object(gpu.logger, "warning") as warning:
            try:
                await gpu.GPUAdmissionMiddleware(app)(scope, receive, send)
            except gpu.HTTPException as exc:
                assert failure and exc.status_code == 503
            else:
                assert not failure
            warning.assert_called_once_with("GPU admission wait %.3fs (priority=%s)", 1.1, 40)
    os.environ["GPU_PRIORITY_ENABLED"] = "false"
    await hook.async_pre_call_deployment_hook({"api_base": "http://tts:8000"}, "acompletion")


asyncio.run(check())


def test_auto_tagging_and_deduplication():
    hook = gpu.proxy_handler_instance
    data = {"model": "dgx-spark-local", "metadata": {"tags": ["pre_existing", "priority:P0-Realtime"]}}
    res = asyncio.run(hook.async_pre_call_hook(SimpleNamespace(metadata={"priority": 100}), None, data, "completion"))
    assert res["metadata"]["tags"] == ["pre_existing", "priority:P0-Realtime", "alias:dgx-spark-local"]
    assert res["metadata"]["model_group"] == "dgx-spark-local"

    # Deduplication test on re-run
    res2 = asyncio.run(hook.async_pre_call_hook(SimpleNamespace(metadata={"priority": 100}), None, res, "completion"))
    assert res2["metadata"]["tags"] == ["pre_existing", "priority:P0-Realtime", "alias:dgx-spark-local"]

    # Priority tier mapping verification
    tiers = [
        (100, "P0-Realtime"),
        (80, "P1-Interactive"),
        (60, "P2-Normal"),
        (40, "P3-Automation"),
        (20, "P4-Background"),
        (None, "P2-Normal"),
    ]
    for p, expected_tier in tiers:
        d = {"model": "custom-alias"}
        meta = {"priority": p} if p is not None else {}
        r = asyncio.run(hook.async_pre_call_hook(SimpleNamespace(metadata=meta), None, d, "completion"))
        assert f"priority:{expected_tier}" in r["metadata"]["tags"]
        assert "alias:custom-alias" in r["metadata"]["tags"]


def test_pre_call_rejection_alias_resolution():
    hook = gpu.proxy_handler_instance
    reject_data = {"model": "dgx-spark-local", "reject": True, "reject_status": 403, "reject_detail": "Quota exceeded"}
    try:
        asyncio.run(hook.async_pre_call_hook(SimpleNamespace(metadata={"priority": 60}), None, reject_data, "completion"))
    except gpu.HTTPException as exc:
        assert exc.status_code == 403
        assert exc.detail == "Quota exceeded"
        assert reject_data["model"] == "openai/Huihui-Qwen3.8-27B-abliterated-FP8"
        assert reject_data["metadata"]["model_group"] == "dgx-spark-local"
    else:
        raise AssertionError("Expected rejection HTTPException was not raised")


def test_model_max_tokens_clamping():
    hook = gpu.proxy_handler_instance
    key = SimpleNamespace(metadata={"priority": 60})

    # local-ocr with max_tokens=16384 -> clamped to 4096
    d1 = {"model": "local-ocr", "max_tokens": 16384}
    r1 = asyncio.run(hook.async_pre_call_hook(key, None, d1, "completion"))
    assert r1["max_tokens"] == 4096
    assert r1["metadata"]["model_group"] == "local-ocr"

    # ocr-kdl-frontier-parser-nano with max_completion_tokens=16384 -> clamped to 4096
    d2 = {"model": "ocr-kdl-frontier-parser-nano", "max_completion_tokens": 16384}
    r2 = asyncio.run(hook.async_pre_call_hook(key, None, d2, "completion"))
    assert r2["max_completion_tokens"] == 4096
    assert "max_tokens" not in r2

    # local-ocr with max_tokens=512 -> stays 512
    d3 = {"model": "local-ocr", "max_tokens": 512}
    r3 = asyncio.run(hook.async_pre_call_hook(key, None, d3, "completion"))
    assert r3["max_tokens"] == 512

    # local-ocr with no max_tokens -> defaults to 4096
    d4 = {"model": "local-ocr"}
    r4 = asyncio.run(hook.async_pre_call_hook(key, None, d4, "completion"))
    assert r4["max_tokens"] == 4096

    # local-ocr with max_tokens=None -> defaults to 4096
    d4b = {"model": "local-ocr", "max_tokens": None}
    r4b = asyncio.run(hook.async_pre_call_hook(key, None, d4b, "completion"))
    assert r4b["max_tokens"] == 4096

    # non-OCR model (default) with max_tokens=16384 -> untouched
    d5 = {"model": "default", "max_tokens": 16384}
    r5 = asyncio.run(hook.async_pre_call_hook(key, None, d5, "completion"))
    assert r5["max_tokens"] == 16384

    # MODEL_MAX_TOKENS_CAP env override -> applies custom cap
    with patch.dict(os.environ, {"MODEL_MAX_TOKENS_CAP": "local-ocr=2048,custom-small=1024"}):
        r6 = asyncio.run(hook.async_pre_call_hook(key, None, {"model": "local-ocr", "max_tokens": 4096}, "completion"))
        assert r6["max_tokens"] == 2048
        r7 = asyncio.run(hook.async_pre_call_hook(key, None, {"model": "custom-small", "max_tokens": 8192}, "completion"))
        assert r7["max_tokens"] == 1024


test_auto_tagging_and_deduplication()
test_pre_call_rejection_alias_resolution()
test_model_max_tokens_clamping()

# Exercise the real proxy middleware chain without starting its database lifespan.
try:
    from litellm.proxy.proxy_server import app
except ImportError:
    app = None

if app is not None:
    with patch.dict(os.environ, {"GPU_PRIORITY_ENABLED": "true"}):
        with patch.object(gpu, "version", return_value="unsupported"):
            try:
                gpu.install_middleware()
            except RuntimeError as exc:
                assert "requires verified LiteLLM" in str(exc)
            else:
                raise AssertionError("Unsupported LiteLLM version accepted")
        with patch.object(app, "middleware_stack", app.build_middleware_stack()):
            gpu.install_middleware()
            assert isinstance(app.middleware_stack, gpu.GPUAdmissionMiddleware)
            for release in ("1.100.0", "1.106.6", "1.108.0"):
                with patch.object(gpu, "version", return_value=release):
                    gpu.install_middleware()
                    installed = app.middleware_stack
                    assert isinstance(installed, gpu.GPUAdmissionMiddleware)
                    gpu.install_middleware()
                    assert app.middleware_stack is installed
print("GPU priority lifecycle self-check passed")
