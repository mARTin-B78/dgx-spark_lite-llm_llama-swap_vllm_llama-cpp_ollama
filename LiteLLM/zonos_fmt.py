"""LiteLLM deployment hook for Zonos3 TTS parameter sanitization and speaker translation."""

import asyncio
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit

import httpx

try:
    from litellm.integrations.custom_logger import CustomLogger
except ImportError:  # unit tests without litellm installed
    CustomLogger = object

try:
    from litellm.utils import CredentialAccessor
except ImportError:  # unit tests without litellm installed
    CredentialAccessor = None

logger = logging.getLogger("zonos_fmt")

ALLOWED_RESPONSE_FORMATS = frozenset({"pcm", "wav"})
STRIPPED_FIELDS = ("speed", "instructions")
DEFAULT_CACHE_TTL_SECONDS = 300.0
MIN_REFRESH_INTERVAL_SECONDS = 10.0


def _normalize_speaker_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def _cache_ttl_seconds() -> float:
    raw = os.getenv("ZONOS_SPEAKERS_CACHE_TTL")
    if raw is None:
        return DEFAULT_CACHE_TTL_SECONDS
    try:
        return max(0.0, float(raw))
    except ValueError:
        return DEFAULT_CACHE_TTL_SECONDS


def _derive_base_url(api_base: Any) -> Optional[str]:
    if not isinstance(api_base, str):
        return None
    raw = api_base.strip()
    if not raw:
        return None
    try:
        parsed = urlsplit(raw)
    except ValueError:
        return None
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https") or not parsed.hostname:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    host = parsed.hostname.lower()
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    hostport = f"{host}:{port}" if port is not None else host
    path = parsed.path.rstrip("/")
    if path.lower().endswith("/v1"):
        path = path[:-3].rstrip("/")
    return f"{scheme}://{hostport}{path}"


def _is_zonos3_deployment(kwargs: dict[str, Any]) -> bool:
    model = kwargs.get("model")
    model_str = model if isinstance(model, str) else ""
    if model_str.split("/")[-1].lower().startswith("zonos3"):
        return True
    client = kwargs.get("client")
    client_base = getattr(client, "base_url", None) if client is not None else None
    candidates = (
        kwargs.get("api_base"),
        kwargs.get("base_url"),
        str(client_base) if client_base is not None else None,
    )
    return any(isinstance(c, str) and "zonos3" in c.lower() for c in candidates)


def _resolve_trusted_base_url(kwargs: dict[str, Any]) -> Optional[str]:
    client = kwargs.get("client")
    client_base_raw = getattr(client, "base_url", None) if client is not None else None
    client_base = _derive_base_url(str(client_base_raw)) if client_base_raw is not None else None

    arg_raw = kwargs.get("api_base") or kwargs.get("base_url")
    arg_base = _derive_base_url(arg_raw)
    has_arg = isinstance(arg_raw, str) and bool(arg_raw.strip())

    if client_base is not None:
        if has_arg and arg_base != client_base:
            logger.warning("[zonos_fmt] skipping speaker lookup: request api_base diverges from client.base_url")
            return None
        return client_base

    for meta_key in ("litellm_metadata", "metadata"):
        meta = kwargs.get(meta_key)
        if isinstance(meta, dict):
            meta_base = _derive_base_url(meta.get("api_base"))
            if meta_base is not None:
                if has_arg and arg_base != meta_base:
                    logger.warning(
                        "[zonos_fmt] skipping speaker lookup: request api_base diverges from metadata api_base"
                    )
                    return None
                return meta_base

    return arg_base


def _resolve_bearer_token(kwargs: dict[str, Any]) -> Optional[str]:
    token = kwargs.get("api_key")
    if isinstance(token, str) and token:
        return token

    cred_name = kwargs.get("litellm_credential_name")
    if cred_name and CredentialAccessor is not None:
        try:
            values = CredentialAccessor.get_credential_values(cred_name)
        except Exception:
            values = None
        if isinstance(values, dict):
            token = values.get("api_key")
            if isinstance(token, str) and token:
                return token

    client = kwargs.get("client")
    token = getattr(client, "api_key", None) if client is not None else None
    if isinstance(token, str) and token:
        return token
    return None


@dataclass(frozen=True)
class _SpeakerIndex:
    fetched_at: float
    valid_ids: frozenset[str]
    exact_map: dict[str, str]
    norm_map: dict[str, str]

    def resolve(self, voice: str) -> Optional[str]:
        cleaned = voice.strip()
        if not cleaned:
            return None
        if cleaned in self.valid_ids:
            return cleaned
        if cleaned in self.exact_map:
            return self.exact_map[cleaned]
        norm = _normalize_speaker_key(cleaned)
        if norm and norm in self.norm_map:
            return self.norm_map[norm]
        return None


def _build_speaker_index(payload: Any, fetched_at: float) -> _SpeakerIndex:
    if isinstance(payload, dict):
        raw_items = payload.get("speakers")
        items = raw_items if isinstance(raw_items, list) else []
    elif isinstance(payload, list):
        items = payload
    else:
        items = []

    valid_ids: set[str] = set()
    exact_map: dict[str, str] = {}
    norm_map: dict[str, str] = {}

    for item in items:
        if not isinstance(item, dict):
            continue
        speaker_id = item.get("id")
        if not isinstance(speaker_id, str) or not speaker_id:
            continue
        valid_ids.add(speaker_id)

        candidates: list[str] = []
        original_name = item.get("original_name")
        if isinstance(original_name, str) and original_name:
            candidates.append(original_name)
            stem = Path(original_name).stem
            if stem:
                candidates.append(stem)
        label = item.get("label")
        if isinstance(label, str) and label:
            candidates.append(label)

        for candidate in candidates:
            exact_map.setdefault(candidate, speaker_id)
            norm = _normalize_speaker_key(candidate)
            if norm:
                norm_map.setdefault(norm, speaker_id)

    return _SpeakerIndex(
        fetched_at=fetched_at,
        valid_ids=frozenset(valid_ids),
        exact_map=exact_map,
        norm_map=norm_map,
    )


class ZonosFmtHook(CustomLogger):
    """Sanitize Zonos3 speech parameters and translate speaker names to Zonos3 speaker IDs."""

    def __init__(self) -> None:
        super().__init__()
        self._cache: dict[str, _SpeakerIndex] = {}
        self._last_failed_at: dict[str, float] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    def _get_lock(self, base_url: str) -> asyncio.Lock:
        return self._locks.setdefault(base_url, asyncio.Lock())

    async def _fetch_speakers(self, base_url: str, token: Optional[str]) -> Optional[_SpeakerIndex]:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{base_url}/v2/speakers", headers=headers)
                resp.raise_for_status()
                payload = resp.json()
        except Exception as exc:
            logger.warning("[zonos_fmt] failed to fetch %s/v2/speakers: %s", base_url, type(exc).__name__)
            return None
        return _build_speaker_index(payload, fetched_at=time.monotonic())

    async def _get_index(
        self, base_url: str, token: Optional[str], *, force_min_age: Optional[float] = None
    ) -> tuple[Optional[_SpeakerIndex], bool]:
        async with self._get_lock(base_url):
            now = time.monotonic()
            ttl = _cache_ttl_seconds()
            entry = self._cache.get(base_url)

            needs_fetch = entry is None or (now - entry.fetched_at) >= ttl
            if not needs_fetch and force_min_age is not None and entry is not None:
                needs_fetch = (now - entry.fetched_at) > force_min_age

            if not needs_fetch:
                return entry, False

            last_failed = self._last_failed_at.get(base_url)
            if last_failed is not None and (now - last_failed) < MIN_REFRESH_INTERVAL_SECONDS:
                return entry, False

            fresh = await self._fetch_speakers(base_url, token)
            if fresh is not None:
                self._cache[base_url] = fresh
                self._last_failed_at.pop(base_url, None)
                return fresh, True

            self._last_failed_at[base_url] = time.monotonic()
            return entry, True

    async def _resolve_voice(self, voice: Any, base_url: str, token: Optional[str]) -> Any:
        voice_str = voice.strip() or None if isinstance(voice, str) else None
        index, fetched = await self._get_index(base_url, token)

        if index is not None and voice_str is not None:
            resolved = index.resolve(voice_str)
            if resolved is not None:
                return resolved

            if not fetched:
                refreshed, _ = await self._get_index(base_url, token, force_min_age=MIN_REFRESH_INTERVAL_SECONDS)
                if refreshed is not None:
                    index = refreshed
                    resolved = index.resolve(voice_str)
                    if resolved is not None:
                        return resolved

        default_voice = os.getenv("ZONOS_DEFAULT_VOICE", "").strip()
        if default_voice and (index is not None or voice_str is None):
            if index is not None:
                resolved_default = index.resolve(default_voice)
                return resolved_default if resolved_default is not None else default_voice
            return default_voice

        return voice

    async def async_pre_call_deployment_hook(
        self, kwargs: dict[str, Any], call_type: Any = None
    ) -> Optional[dict[str, Any]]:
        if not isinstance(kwargs, dict):
            return kwargs

        resolved_call_type = getattr(call_type, "value", call_type)
        if resolved_call_type not in ("aspeech", "speech"):
            return kwargs

        if not _is_zonos3_deployment(kwargs):
            return kwargs

        fmt = kwargs.get("response_format")
        if fmt not in ALLOWED_RESPONSE_FORMATS:
            kwargs["response_format"] = "wav"
            logger.info("[zonos_fmt] rewrote response_format %r -> 'wav'", fmt)

        stripped = [field for field in STRIPPED_FIELDS if field in kwargs]
        for field in stripped:
            kwargs.pop(field, None)
        if stripped:
            logger.info("[zonos_fmt] stripped unsupported fields %s", stripped)

        base_url = _resolve_trusted_base_url(kwargs)
        if base_url is not None:
            original_voice = kwargs.get("voice")
            token = _resolve_bearer_token(kwargs)
            resolved_voice = await self._resolve_voice(original_voice, base_url, token)
            if resolved_voice != original_voice:
                kwargs["voice"] = resolved_voice
                logger.info("[zonos_fmt] translated voice %r -> %r", original_voice, resolved_voice)

        return kwargs


proxy_handler_instance = ZonosFmtHook()
