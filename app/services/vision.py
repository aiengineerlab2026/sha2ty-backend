"""The vision model the site uses to read images into JSON: floor plans (plan/vision_analysis.py) and
vendor product photos before 3D generation (product_details.py).

The admin picks it (GET/PUT /api/admin/vision); the choice is kept in public.app_settings and falls back
to PLAN_VISION_MODEL (default gemini-3.1-pro-preview). gemini-* models go to Google's generateContent with GEMINI_API_KEY, the others to
the OpenAI Responses API with OPENAI_API_KEY.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
import httpx
from fastapi import HTTPException

from app.core.config import Settings
from app.services.auth import service_headers

logger = logging.getLogger(__name__)

MODELS = {"gemini-3.1-pro-preview": "Gemini 3.1 Pro", "gpt-6-astra": "GPT-6 Astra", "gpt-6.1-sol": "GPT-6.1 Sol"}
RETRY_DELAY = 2.0  # seconds, doubled per attempt
RETRIES = 1  # one extra attempt on 429 / 5xx / timeouts


class VisionSettingError(RuntimeError):
    pass


class VisionImageError(RuntimeError):
    """The configured vision model could not return a cleaned photo."""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


CACHE_SECONDS = 30.0  # the choice is re-read this often (no restart; other API hosts follow within 30 s)
_cached: tuple[float, str] | None = None


def _rest(settings: Settings) -> str:
    return f"{settings.supabase_url.rstrip('/')}/rest/v1/app_settings"


async def current_model(settings: Settings, client: httpx.AsyncClient) -> str:
    """The admin's choice from public.app_settings (supabase/app_settings.sql), else PLAN_VISION_MODEL."""
    global _cached
    now = time.monotonic()
    if _cached and _cached[0] > now:
        return _cached[1]
    model = settings.plan_vision_model
    try:
        response = await client.get(f"{_rest(settings)}?key=eq.vision_model&select=value", headers=service_headers(settings), timeout=10)
        rows = response.json() if response.status_code < 400 else []
        if rows and rows[0].get("value") in MODELS:
            model = rows[0]["value"]
        elif response.status_code >= 400:
            logger.warning("Vision model setting unreadable (%s); using %s. Run supabase/app_settings.sql.", response.status_code, model)
    except (httpx.HTTPError, HTTPException, ValueError) as exc:
        logger.warning("Vision model setting unreadable (%s); using %s", exc, model)
    _cached = (now + CACHE_SECONDS, model)
    return model


async def set_model(settings: Settings, client: httpx.AsyncClient, model: str) -> str:
    global _cached
    if model not in MODELS:
        raise VisionSettingError(f"Unknown vision model: {model}")
    response = await client.post(
        _rest(settings), json={"key": "vision_model", "value": model},
        headers={**service_headers(settings), "Prefer": "resolution=merge-duplicates,return=minimal"}, timeout=10,
    )
    if response.status_code >= 400:
        logger.warning("Could not save the vision model: %s %s", response.status_code, response.text[:200])
        raise VisionSettingError("Could not save the vision model. Run supabase/app_settings.sql in Supabase.")
    _cached = (time.monotonic() + CACHE_SECONDS, model)
    return model


def is_gemini(model: str) -> bool:
    return model.startswith("gemini")


def configured(settings: Settings, model: str) -> bool:
    if not model:
        return False
    if is_gemini(model):
        key = settings.gemini_api_key.get_secret_value().strip()
        return bool(key) and not key.startswith("<")
    return settings.astra_configured


def client_for(state, model: str) -> httpx.AsyncClient:
    """Gemini gets the plain client: the OpenAI client carries the OpenAI key in its headers."""
    return state.auth_http if is_gemini(model) else state.openai_http


async def ask_json(content: list[dict], schema: dict, name: str, settings: Settings, client: httpx.AsyncClient, model: str) -> str | None:
    """`content` is OpenAI-style parts (input_text / input_image data URL); returns the model's JSON text."""
    if is_gemini(model):
        parts = []
        for c in content:
            if c["type"] == "input_text":
                parts.append({"text": c["text"]})
            else:
                mime, _, data = c["image_url"].removeprefix("data:").partition(";base64,")
                parts.append({"inline_data": {"mime_type": mime, "data": data}})
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        payload = {"contents": [{"role": "user", "parts": parts}], "generationConfig": {"responseMimeType": "application/json", "responseJsonSchema": schema}}
        headers = {"x-goog-api-key": settings.gemini_api_key.get_secret_value()}
    else:
        url, headers = "https://api.openai.com/v1/responses", {}  # the OpenAI client sends its key
        payload = {
            "model": model,
            "input": [{"role": "user", "content": content}],
            # strict=False: Pydantic's schema (optional fields, defaults) is a guide, and Pydantic validates.
            "text": {"format": {"type": "json_schema", "name": name, "schema": schema, "strict": False}},
        }
    body = await _post(url, payload, headers, settings, client, f"{name} {model}")
    if body is None:
        return None
    try:
        if is_gemini(model):
            return "".join(p.get("text", "") for p in body["candidates"][0]["content"]["parts"] if not p.get("thought"))
        return next(c["text"] for item in body.get("output", []) if item.get("type") == "message" for c in item.get("content", []) if c.get("type") == "output_text")
    except (StopIteration, KeyError, IndexError, TypeError) as exc:
        logger.warning("Vision %s returned no text: %s", name, str(exc)[:200])
        return None


async def clean_image(prompt: str, image: bytes, mime: str, settings: Settings, client: httpx.AsyncClient, model: str) -> bytes:
    """One cleaned product photo from the reference image, drawn by the configured vision model."""
    if not configured(settings, model):
        raise VisionImageError("The vision model is not configured.")
    if is_gemini(model):
        return await _gemini_image(prompt, image, mime, settings, client, model)
    return await _openai_image(prompt, image, settings, client, model)


async def fetch_image(url: str) -> bytes:
    """The photo bytes when generation was given a URL instead of an upload."""
    try:
        async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
            response = await client.get(url)
    except httpx.HTTPError as exc:
        raise VisionImageError("The photo could not be downloaded.") from exc
    if response.status_code >= 400 or not response.content or len(response.content) > 20 * 1024 * 1024:
        raise VisionImageError("The photo could not be downloaded.")
    return response.content


async def _gemini_image(prompt: str, image: bytes, mime: str, settings: Settings, client: httpx.AsyncClient, model: str) -> bytes:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "contents": [{"role": "user", "parts": [
            {"text": prompt},
            {"inline_data": {"mime_type": mime, "data": base64.b64encode(image).decode("ascii")}},
        ]}],
        "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]},
    }
    headers = {"x-goog-api-key": settings.gemini_api_key.get_secret_value()}
    body = await _image_post(url, payload, headers, settings, client, f"image cleaning {model}")
    blocked = (body.get("promptFeedback") or {}).get("blockReason")
    if blocked:
        raise VisionImageError(f"The vision model refused the photo ({blocked}).")
    for part in ((body.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []:
        if part.get("thought"):
            continue
        blob = part.get("inlineData") or part.get("inline_data") or {}
        data = blob.get("data")
        if data:
            try:
                return base64.b64decode(data)
            except ValueError as exc:
                raise VisionImageError("The vision model returned an unreadable image.") from exc
    raise VisionImageError("The vision model returned no image.")


async def _openai_image(prompt: str, image: bytes, settings: Settings, client: httpx.AsyncClient, model: str) -> bytes:
    """The vision model (Astra or Sol) edits the photo through its image tool. The tool's pixel model is openai_image_model."""
    from app.services.image_match import ImageMatchError, ImageMatcher

    try:
        return await ImageMatcher(settings, client, model).edit(prompt, [image])
    except ImageMatchError as exc:
        raise VisionImageError(exc.message) from exc


async def _image_post(url: str, payload: dict, headers: dict, settings: Settings, client: httpx.AsyncClient, what: str) -> dict:
    started = time.monotonic()
    try:
        response = await client.post(url, json=payload, headers=headers, timeout=settings.openai_image_timeout_seconds)
    except httpx.HTTPError as exc:
        logger.warning("Vision %s request failed: %s", what, exc)
        raise VisionImageError("Could not reach the vision model.") from exc
    data = response.json() if response.headers.get("content-type", "").startswith("application/json") else {}
    logger.info("Vision %s: %s in %.1fs", what, response.status_code, time.monotonic() - started)
    if response.status_code < 400 and isinstance(data, dict):
        return data
    message = ""
    if isinstance(data, dict):
        err = data.get("error")
        message = str(err.get("message") if isinstance(err, dict) else err or "")
    message = message or response.text[:300] or f"HTTP {response.status_code}"
    logger.warning("Vision %s refused: %s", what, message[:300])
    raise VisionImageError(message)


async def _post(url: str, payload: dict, headers: dict, settings: Settings, client: httpx.AsyncClient, what: str) -> dict | None:
    for attempt in range(RETRIES + 1):
        started = time.monotonic()
        try:
            response = await client.post(url, json=payload, headers=headers, timeout=settings.openai_plan_timeout_seconds)
        except httpx.HTTPError as exc:
            logger.warning("Vision %s request failed (attempt %d): %s", what, attempt + 1, exc)
        else:
            data = response.json() if response.headers.get("content-type", "").startswith("application/json") else {}
            usage, gemini = data.get("usage") or {}, data.get("usageMetadata") or {}
            logger.info(
                "Vision %s: %s in %.1fs (input %s, output %s tokens)", what, response.status_code, time.monotonic() - started,
                usage.get("input_tokens", gemini.get("promptTokenCount")), usage.get("output_tokens", gemini.get("candidatesTokenCount")),
            )
            if response.status_code < 400:
                return data
            logger.warning("Vision %s refused: %s", what, response.text[:300])
            if (response.status_code != 429 and response.status_code < 500) or any(c in response.text for c in ("insufficient_quota", "credit_balance_exhausted")):
                return None  # a bad request, or no credits left, does not get better by repeating it
        if attempt < RETRIES:
            await asyncio.sleep(RETRY_DELAY * 2**attempt)
    return None


# ── Caches in the database (supabase/vision_cache.sql, supabase/model_cache.sql) ─────────────────
# Callers also keep their disk cache: it still works when the table is missing or Supabase is down.


async def cache_get(settings: Settings, db: httpx.AsyncClient | None, key: str, table: str = "vision_cache") -> dict | None:
    """One cached row's result: `vision_cache` (model answers) or `model_cache` (finished 3D results)."""
    if db is None or not settings.supabase_url:
        return None
    try:
        response = await db.get(f"{settings.supabase_url.rstrip('/')}/rest/v1/{table}?key=eq.{key}&select=result", headers=service_headers(settings), timeout=10)
        rows = response.json() if response.status_code < 400 else []
    except (httpx.HTTPError, HTTPException, ValueError) as exc:
        logger.warning("Vision cache unreadable: %s", exc)
        return None
    if response.status_code >= 400:
        logger.warning("Cache %s unreadable (%s). Run supabase/%s.sql.", table, response.status_code, table)
    if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
        return None  # no row, or not the table's answer: no cache hit
    return rows[0].get("result")


async def cache_put(settings: Settings, db: httpx.AsyncClient | None, key: str, kind: str, model: str, result: dict, table: str = "vision_cache") -> None:
    if db is None or not settings.supabase_url:
        return
    try:
        response = await db.post(
            f"{settings.supabase_url.rstrip('/')}/rest/v1/{table}",
            json={"key": key, "kind": kind, "model": model, "result": result},
            headers={**service_headers(settings), "Prefer": "resolution=merge-duplicates,return=minimal"}, timeout=10,
        )
        if response.status_code >= 400:
            logger.warning("Cache %s not saved (%s): %s", table, response.status_code, response.text[:200])
    except (httpx.HTTPError, HTTPException) as exc:
        logger.warning("Cache %s not saved: %s", table, exc)
