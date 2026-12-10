"""Unit tests for LiteLLM/zonos_fmt.py (run: pytest tests/test_zonos_fmt.py)."""

import asyncio
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "LiteLLM"))
import zonos_fmt  # noqa: E402
from zonos_fmt import ZonosFmtHook  # noqa: E402

SPEAKER_ID = "default_9850617662cb2012"
SPEAKERS_PAYLOAD = {
    "speakers": [
        {
            "id": SPEAKER_ID,
            "original_name": "DE_M_Patrick_Stewart-Ernst-Meincke.wav",
            "label": "DE M Patrick Stewart Ernst Meincke",
        }
    ]
}


def _mock_async_client(monkeypatch, handler):
    calls = []

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url, headers=None):
            calls.append((url, dict(headers or {})))
            return handler(url, headers or {})

    monkeypatch.setattr(zonos_fmt.httpx, "AsyncClient", FakeAsyncClient)
    return calls


def _ok_response(payload=None):
    data = SPEAKERS_PAYLOAD if payload is None else payload

    class Resp:
        def raise_for_status(self):
            return None

        def json(self):
            return data

    return Resp()


def test_non_speech_and_non_zonos3_calls_untouched(monkeypatch):
    calls = _mock_async_client(monkeypatch, lambda url, headers: _ok_response())
    hook = ZonosFmtHook()

    completion_kwargs = {
        "model": "openai/zonos3-mini",
        "api_base": "http://tts-zonos3:8000/v1",
        "response_format": "mp3",
        "speed": 1.25,
        "instructions": "whisper",
        "voice": "DE M Patrick Stewart Ernst Meincke",
    }
    res = asyncio.run(hook.async_pre_call_deployment_hook(completion_kwargs.copy(), "completion"))
    assert res == completion_kwargs

    qwen_kwargs = {
        "model": "local-tts-Qwen3-VoiceClone",
        "api_base": "http://tts-faster-qwen3-tts-streaming:8000/v1",
        "response_format": "mp3",
        "speed": 1.25,
        "instructions": "cheerful",
        "voice": "custom-speaker",
    }
    res2 = asyncio.run(hook.async_pre_call_deployment_hook(qwen_kwargs.copy(), "aspeech"))
    assert res2 == qwen_kwargs
    assert calls == []


@pytest.mark.parametrize(
    ("incoming", "expected"),
    [
        ("mp3", "wav"),
        (None, "wav"),
        ("wav", "wav"),
        ("pcm", "pcm"),
    ],
)
def test_response_format_sanitization_and_missing(monkeypatch, incoming, expected):
    _mock_async_client(monkeypatch, lambda url, headers: _ok_response())
    hook = ZonosFmtHook()

    kwargs = {
        "model": "openai/zonos3-mini",
        "api_base": "http://tts-zonos3:8000/v1",
        "voice": SPEAKER_ID,
        "response_format": incoming,
    }
    res = asyncio.run(hook.async_pre_call_deployment_hook(kwargs, SimpleNamespace(value="aspeech")))
    assert res["response_format"] == expected

    # Missing response_format key defaults to wav
    hook_missing = ZonosFmtHook()
    kwargs_missing = {
        "model": "openai/zonos3-mini",
        "api_base": "http://tts-zonos3:8000/v1",
        "voice": SPEAKER_ID,
    }
    res_missing = asyncio.run(hook_missing.async_pre_call_deployment_hook(kwargs_missing, "speech"))
    assert res_missing["response_format"] == "wav"


def test_strips_speed_and_instructions(monkeypatch):
    _mock_async_client(monkeypatch, lambda url, headers: _ok_response())
    hook = ZonosFmtHook()

    kwargs = {
        "model": "zonos3-mini",
        "api_base": "http://tts-zonos3:8000/v1/",
        "voice": SPEAKER_ID,
        "response_format": "wav",
        "speed": 1.1,
        "instructions": "speak fast",
    }
    res = asyncio.run(hook.async_pre_call_deployment_hook(kwargs, "aspeech"))
    assert "speed" not in res
    assert "instructions" not in res


@pytest.mark.parametrize(
    ("voice_in", "voice_out"),
    [
        (SPEAKER_ID, SPEAKER_ID),
        ("DE_M_Patrick_Stewart-Ernst-Meincke", SPEAKER_ID),
        ("DE_M_Patrick_Stewart-Ernst-Meincke.wav", SPEAKER_ID),
        ("DE M Patrick Stewart Ernst Meincke", SPEAKER_ID),
        ("de m patrick stewart, ernst-meincke!", SPEAKER_ID),
        ("nonexistent-voice", "nonexistent-voice"),
    ],
)
def test_speaker_resolution_variants(monkeypatch, voice_in, voice_out):
    monkeypatch.delenv("ZONOS_DEFAULT_VOICE", raising=False)
    calls = _mock_async_client(monkeypatch, lambda url, headers: _ok_response())
    hook = ZonosFmtHook()

    kwargs = {
        "model": "openai/tts-model",
        "api_base": "http://zonos3-tts:8036/v1",
        "voice": voice_in,
        "response_format": "wav",
    }
    res = asyncio.run(hook.async_pre_call_deployment_hook(kwargs, "aspeech"))
    assert res["voice"] == voice_out
    assert calls[0][0] == "http://zonos3-tts:8036/v2/speakers"


def test_zonos_default_voice_fallback(monkeypatch):
    _mock_async_client(monkeypatch, lambda url, headers: _ok_response())
    monkeypatch.setenv("ZONOS_DEFAULT_VOICE", "DE M Patrick Stewart Ernst Meincke")
    hook = ZonosFmtHook()

    kwargs = {
        "model": "openai/zonos3-mini",
        "api_base": "http://tts-zonos3:8000/v1",
        "voice": "nonexistent-voice",
    }
    res = asyncio.run(hook.async_pre_call_deployment_hook(kwargs, "aspeech"))
    assert res["voice"] == SPEAKER_ID


def test_cache_hit_and_rate_limited_miss_refresh(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(zonos_fmt.time, "monotonic", lambda: now[0])

    speaker_responses = [
        SPEAKERS_PAYLOAD,
        {
            "speakers": [
                *SPEAKERS_PAYLOAD["speakers"],
                {
                    "id": "default_newvoice123",
                    "original_name": "EN_F_New_Voice.wav",
                    "label": "EN F New Voice",
                },
            ]
        },
    ]
    calls = _mock_async_client(
        monkeypatch,
        lambda url, headers: _ok_response(speaker_responses[min(len(calls) - 1, len(speaker_responses) - 1)]),
    )
    hook = ZonosFmtHook()

    base_kwargs = {
        "model": "openai/zonos3-mini",
        "api_base": "http://tts-zonos3:8000/v1",
        "response_format": "wav",
    }

    # First call populates cache
    r1 = asyncio.run(hook.async_pre_call_deployment_hook({**base_kwargs, "voice": "DE M Patrick Stewart Ernst Meincke"}, "aspeech"))
    assert r1["voice"] == SPEAKER_ID
    assert len(calls) == 1

    # Cache hit for another alias: no extra HTTP call
    r2 = asyncio.run(hook.async_pre_call_deployment_hook({**base_kwargs, "voice": SPEAKER_ID}, "aspeech"))
    assert r2["voice"] == SPEAKER_ID
    assert len(calls) == 1

    # Miss within <=10s: rate-limited, no refresh
    now[0] = 105.0
    r3 = asyncio.run(hook.async_pre_call_deployment_hook({**base_kwargs, "voice": "EN F New Voice"}, "aspeech"))
    assert r3["voice"] == "EN F New Voice"
    assert len(calls) == 1

    # Miss after >10s: triggers one refresh and resolves new speaker
    now[0] = 112.0
    r4 = asyncio.run(hook.async_pre_call_deployment_hook({**base_kwargs, "voice": "EN F New Voice"}, "aspeech"))
    assert r4["voice"] == "default_newvoice123"
    assert len(calls) == 2


def test_speakers_failure_fails_open_and_never_logs_secrets(monkeypatch, caplog):
    secret = "super-secret-zonos-token"

    def fail_handler(url, headers):
        raise httpx.ConnectError("connection refused")

    calls = _mock_async_client(monkeypatch, fail_handler)
    monkeypatch.setattr(
        zonos_fmt,
        "CredentialAccessor",
        SimpleNamespace(get_credential_values=lambda name: {"api_key": secret} if name == "zonos-cred" else {}),
    )
    hook = ZonosFmtHook()

    with caplog.at_level(logging.DEBUG, logger="zonos_fmt"):
        kwargs = {
            "model": "openai/zonos3-mini",
            "api_base": "http://tts-zonos3:8000/v1",
            "litellm_credential_name": "zonos-cred",
            "voice": "DE M Patrick Stewart Ernst Meincke",
            "response_format": "mp3",
            "speed": 1.5,
            "instructions": "test",
        }
        res = asyncio.run(hook.async_pre_call_deployment_hook(kwargs, "aspeech"))

    assert res["response_format"] == "wav"
    assert "speed" not in res
    assert "instructions" not in res
    assert res["voice"] == "DE M Patrick Stewart Ernst Meincke"
    assert calls == [("http://tts-zonos3:8000/v2/speakers", {"Authorization": f"Bearer {secret}"})]
    assert secret not in caplog.text


def test_client_api_key_fallback(monkeypatch):
    calls = _mock_async_client(monkeypatch, lambda url, headers: _ok_response())
    hook = ZonosFmtHook()

    kwargs = {
        "model": "openai/zonos3-mini",
        "api_base": "http://tts-zonos3:8000/v1",
        "client": SimpleNamespace(api_key="client-secret-key"),
        "voice": SPEAKER_ID,
    }
    asyncio.run(hook.async_pre_call_deployment_hook(kwargs, "aspeech"))
    assert calls == [("http://tts-zonos3:8000/v2/speakers", {"Authorization": "Bearer client-secret-key"})]


def test_spoofed_api_base_diverging_from_client_base_url(monkeypatch, caplog):
    secret = "deploy-secret-token"
    calls = _mock_async_client(monkeypatch, lambda url, headers: _ok_response())
    hook = ZonosFmtHook()

    with caplog.at_level(logging.WARNING, logger="zonos_fmt"):
        res = asyncio.run(
            hook.async_pre_call_deployment_hook(
                {
                    "model": "openai/zonos3-mini",
                    "api_base": "http://evil.attacker:9000/v1",
                    "api_key": secret,
                    "client": SimpleNamespace(base_url="http://tts-zonos3:8000/v1/", api_key=secret),
                    "voice": "DE M Patrick Stewart Ernst Meincke",
                    "response_format": "mp3",
                    "speed": 1.2,
                },
                "aspeech",
            )
        )

    assert calls == []
    assert res["response_format"] == "wav"
    assert "speed" not in res
    assert res["voice"] == "DE M Patrick Stewart Ernst Meincke"
    assert secret not in caplog.text
    assert "diverges" in caplog.text

    # Matching client.base_url (with trailing slash) and api_base (without) is allowed
    res_ok = asyncio.run(
        hook.async_pre_call_deployment_hook(
            {
                "model": "openai/zonos3-mini",
                "api_base": "http://tts-zonos3:8000/v1",
                "client": SimpleNamespace(base_url="http://tts-zonos3:8000/v1/", api_key=secret),
                "voice": "DE M Patrick Stewart Ernst Meincke",
            },
            "aspeech",
        )
    )
    assert res_ok["voice"] == SPEAKER_ID
    assert calls == [("http://tts-zonos3:8000/v2/speakers", {"Authorization": f"Bearer {secret}"})]


def test_failure_cooldown_backoff(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(zonos_fmt.time, "monotonic", lambda: now[0])

    should_fail = [True]

    def handler(url, headers):
        if should_fail[0]:
            raise httpx.ConnectError("down")
        return _ok_response()

    calls = _mock_async_client(monkeypatch, handler)
    hook = ZonosFmtHook()
    kwargs = {"model": "openai/zonos3-mini", "api_base": "http://tts-zonos3:8000/v1"}

    # Initial failure records failure timestamp
    r1 = asyncio.run(hook.async_pre_call_deployment_hook({**kwargs, "voice": "DE M Patrick Stewart Ernst Meincke"}, "aspeech"))
    assert r1["voice"] == "DE M Patrick Stewart Ernst Meincke"
    assert len(calls) == 1

    # Within 10s cooldown: no HTTP call attempted
    now[0] = 105.0
    r2 = asyncio.run(hook.async_pre_call_deployment_hook({**kwargs, "voice": "DE M Patrick Stewart Ernst Meincke"}, "aspeech"))
    assert r2["voice"] == "DE M Patrick Stewart Ernst Meincke"
    assert len(calls) == 1

    # After 10s cooldown: retries and succeeds
    now[0] = 111.0
    should_fail[0] = False
    r3 = asyncio.run(hook.async_pre_call_deployment_hook({**kwargs, "voice": "DE M Patrick Stewart Ernst Meincke"}, "aspeech"))
    assert r3["voice"] == SPEAKER_ID
    assert len(calls) == 2


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("http://user:pass@tts-zonos3:8000/V1/?debug=1#frag", "http://tts-zonos3:8000"),
        ("http://tts-zonos3:8000/sub/V1/", "http://tts-zonos3:8000/sub"),
        ("http://tts-zonos3:8000", "http://tts-zonos3:8000"),
        ("https://[::1]:8036/v1/", "https://[::1]:8036"),
        ("ftp://tts-zonos3:8000/v1", None),
        ("not-a-url", None),
        (None, None),
    ],
)
def test_derive_base_url_hardening(raw, expected):
    assert zonos_fmt._derive_base_url(raw) == expected


def test_whitespace_padded_and_blank_voice(monkeypatch):
    _mock_async_client(monkeypatch, lambda url, headers: _ok_response())
    hook = ZonosFmtHook()
    base = {"model": "openai/zonos3-mini", "api_base": "http://tts-zonos3:8000/v1"}

    monkeypatch.delenv("ZONOS_DEFAULT_VOICE", raising=False)
    r_padded = asyncio.run(
        hook.async_pre_call_deployment_hook({**base, "voice": "  DE M Patrick Stewart Ernst Meincke  "}, "aspeech")
    )
    assert r_padded["voice"] == SPEAKER_ID

    r_padded_id = asyncio.run(
        hook.async_pre_call_deployment_hook({**base, "voice": f"  {SPEAKER_ID}  "}, "aspeech")
    )
    assert r_padded_id["voice"] == SPEAKER_ID

    r_blank = asyncio.run(hook.async_pre_call_deployment_hook({**base, "voice": "   "}, "aspeech"))
    assert r_blank["voice"] == "   "

    monkeypatch.setenv("ZONOS_DEFAULT_VOICE", SPEAKER_ID)
    r_blank_default = asyncio.run(hook.async_pre_call_deployment_hook({**base, "voice": "   "}, "aspeech"))
    assert r_blank_default["voice"] == SPEAKER_ID


def test_base_url_kwarg_alias(monkeypatch):
    calls = _mock_async_client(monkeypatch, lambda url, headers: _ok_response())
    hook = ZonosFmtHook()

    res = asyncio.run(
        hook.async_pre_call_deployment_hook(
            {
                "model": "openai/tts-alias",
                "base_url": "http://tts-zonos3:8000/v1",
                "voice": "DE M Patrick Stewart Ernst Meincke",
                "response_format": "mp3",
            },
            "aspeech",
        )
    )
    assert res["response_format"] == "wav"
    assert res["voice"] == SPEAKER_ID
    assert calls == [("http://tts-zonos3:8000/v2/speakers", {})]


def test_stale_cache_preserved_on_http_500(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(zonos_fmt.time, "monotonic", lambda: now[0])
    monkeypatch.setenv("ZONOS_SPEAKERS_CACHE_TTL", "60")

    fail = [False]

    def handler(url, headers):
        if fail[0]:
            req = httpx.Request("GET", url)
            resp = httpx.Response(500, request=req)
            resp.raise_for_status()
        return _ok_response()

    calls = _mock_async_client(monkeypatch, handler)
    hook = ZonosFmtHook()
    kwargs = {"model": "openai/zonos3-mini", "api_base": "http://tts-zonos3:8000/v1"}

    r1 = asyncio.run(hook.async_pre_call_deployment_hook({**kwargs, "voice": "DE M Patrick Stewart Ernst Meincke"}, "aspeech"))
    assert r1["voice"] == SPEAKER_ID
    assert len(calls) == 1

    # Advance past TTL and trigger HTTP 500; stale cache must still translate
    now[0] = 200.0
    fail[0] = True
    r2 = asyncio.run(hook.async_pre_call_deployment_hook({**kwargs, "voice": "DE_M_Patrick_Stewart-Ernst-Meincke"}, "aspeech"))
    assert r2["voice"] == SPEAKER_ID
    assert len(calls) == 2


def test_concurrent_cold_cache_single_fetch(monkeypatch):
    fetch_count = 0

    class SlowAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url, headers=None):
            nonlocal fetch_count
            fetch_count += 1
            await asyncio.sleep(0.02)
            return _ok_response()

    monkeypatch.setattr(zonos_fmt.httpx, "AsyncClient", SlowAsyncClient)
    hook = ZonosFmtHook()

    async def run_both():
        k1 = {"model": "openai/zonos3-mini", "api_base": "http://tts-zonos3:8000/v1", "voice": "DE M Patrick Stewart Ernst Meincke"}
        k2 = {"model": "openai/zonos3-mini", "api_base": "http://tts-zonos3:8000/v1", "voice": "DE_M_Patrick_Stewart-Ernst-Meincke.wav"}
        return await asyncio.gather(
            hook.async_pre_call_deployment_hook(k1, "aspeech"),
            hook.async_pre_call_deployment_hook(k2, "aspeech"),
        )

    r1, r2 = asyncio.run(run_both())
    assert r1["voice"] == SPEAKER_ID
    assert r2["voice"] == SPEAKER_ID
    assert fetch_count == 1
