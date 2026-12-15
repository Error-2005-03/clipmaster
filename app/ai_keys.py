"""Manage multiple Gemini API keys with automatic rate-limit failover."""
from __future__ import annotations

import os
import threading
from typing import Callable

_lock = threading.Lock()
_active_idx = 0
_alert_fn: Callable[[str, str], None] | None = None


def set_alert_callback(fn: Callable[[str, str], None] | None) -> None:
    global _alert_fn
    _alert_fn = fn


def gemini_keys() -> list[str]:
    """Collect configured Gemini keys in priority order, deduplicated."""
    names = ["GEMINI_API_KEY", "GOOGLE_API_KEY", *(f"GEMINI_API_KEY_{i}" for i in range(1, 11))]
    raw: list[str] = []
    for name in names:
        val = os.environ.get(name, "").strip()
        if val:
            raw.append(val)
    extra = os.environ.get("GEMINI_API_KEYS", "").strip()
    if extra:
        raw.extend(k.strip() for k in extra.split(",") if k.strip())
    seen: set[str] = set()
    out: list[str] = []
    for k in raw:
        if k not in seen:
            seen.add(k)
            out.append(k)
    return out


def active_status() -> dict[str, int]:
    keys = gemini_keys()
    with _lock:
        idx = _active_idx % len(keys) if keys else 0
    return {"total": len(keys), "active_index": (idx + 1) if keys else 0}


def _is_retryable_key_error(exc: BaseException) -> bool:
    low = str(exc).lower()
    tokens = ("429", "resource_exhausted", "quota", "rate", "api_key_invalid", "api key not valid", "403", "401")
    return any(t in low for t in tokens)


def gemini_interaction(prompt: str, schema: dict | None = None, model: str | None = None) -> str:
    """Call Gemini Interactions API, rotating across all configured keys on rate-limit/auth errors."""
    global _active_idx
    from google import genai

    from . import config

    keys = gemini_keys()
    if not keys:
        raise RuntimeError("No GEMINI_API_KEY configured.")

    with _lock:
        start = _active_idx % len(keys)

    last_exc: BaseException | None = None
    for offset in range(len(keys)):
        idx = (start + offset) % len(keys)
        key = keys[idx]
        try:
            client = genai.Client(api_key=key)
            kwargs: dict = {"model": model or config.GEMINI_MODEL, "input": prompt}
            if schema is not None:
                kwargs["response_format"] = {"type": "text", "mime_type": "application/json", "schema": schema}
            interaction = client.interactions.create(**kwargs)
            with _lock:
                _active_idx = idx
            return interaction.output_text
        except Exception as exc:
            last_exc = exc
            if offset < len(keys) - 1 and _is_retryable_key_error(exc):
                next_idx = (idx + 1) % len(keys)
                with _lock:
                    _active_idx = next_idx
                if _alert_fn:
                    try:
                        _alert_fn(f"gemini_rot_{idx}", f"⚠️ Gemini API key #{idx + 1} hit limit/error — switched to backup key #{next_idx + 1}/{len(keys)}.")
                    except Exception:
                        pass
                continue
            if _alert_fn and _is_retryable_key_error(exc):
                try:
                    _alert_fn("gemini_all_dead", f"🚨 ALL {len(keys)} Gemini API key(s) failed or hit quota! Add/refresh keys in .env. Last error: {str(exc)[:180]}")
                except Exception:
                    pass
            raise
    assert last_exc is not None
    raise last_exc
