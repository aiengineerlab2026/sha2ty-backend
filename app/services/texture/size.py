"""The texture's real size, estimated by the vision model (no one types it in).

The model sees the photo with the marked region outlined and estimates that region's real width and height from what
is in the picture (thread and weave size, stitching, stripe widths, piping, furniture or objects around it). The tile
then gets its share: a tile cut from a quarter of the region's width is a quarter of its real width. The answer is
checked against the region's measured proportions; without a model (or when it fails) a labelled default is used.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging

import cv2
import numpy as np
from pydantic import BaseModel, Field, ValidationError

from app.core.config import Settings
from app.services import vision

from .common import encode, fit

logger = logging.getLogger(__name__)

DEFAULT_TILE_CM = 30.0
SIZE_VERSION = "size-1"

PROMPT = (
    "The orange outline marks a flat area of a furniture or upholstery material in this photo. Estimate that area's "
    "real-world width and height in centimetres, as precisely as you can, from visible scale cues: thread and weave "
    "size, stitching, stripe or motif sizes typical of such fabrics, wood grain, piping, buttons, and any furniture, "
    "hands or objects in the photo. `cue`: the main cue you used, in a few words. `confidence`: 0 to 1. Answer only "
    "with the JSON object."
)


class SizeAnswer(BaseModel):
    width_cm: float = Field(gt=0, le=2000)
    height_cm: float = Field(gt=0, le=2000)
    confidence: float = Field(default=0.5, ge=0, le=1)
    cue: str = ""


def _outlined(photo: np.ndarray, quad: list[list[float]]) -> bytes:
    img = fit(photo, 1536).copy()
    h, w = img.shape[:2]
    pts = (np.array(quad) * [w - 1, h - 1]).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [pts], True, (0, 140, 255), max(3, w // 250))
    return encode(img, "jpg", 88)


def default(tile_px: tuple[int, int]) -> dict:
    w, h = tile_px
    return {"width_cm": DEFAULT_TILE_CM, "height_cm": round(DEFAULT_TILE_CM * h / w, 1), "source": "default", "confidence": 0.0,
            "cue": "", "region_cm": None}


async def estimate(photo: np.ndarray, quad: list[list[float]], region_px: tuple[int, int], tile_share: tuple[float, float],
                   tile_px: tuple[int, int], settings: Settings, state) -> dict:
    """The tile's width and height in cm (see _estimate); any provider or cache failure gives the labelled default,
    never a failed extraction."""
    try:
        return await _estimate(photo, quad, region_px, tile_share, tile_px, settings, state)
    except Exception as exc:  # noqa: BLE001 - the size is advice: the texture stands without it
        logger.warning("Texture size estimate unavailable: %s", str(exc)[:200])
        return default(tile_px)


async def _estimate(photo: np.ndarray, quad: list[list[float]], region_px: tuple[int, int], tile_share: tuple[float, float],
                   tile_px: tuple[int, int], settings: Settings, state) -> dict:
    """The tile's width and height in cm. `region_px` is the straightened region's size, `tile_share` the share of
    the region's width and height one tile covers."""
    db = getattr(state, "auth_http", None)
    try:
        model = settings.texture_ai_model or await vision.current_model(settings, db)
    except Exception:  # noqa: BLE001 - no settings table: the configured default
        model = settings.texture_ai_model or settings.plan_vision_model
    if not vision.configured(settings, model):
        return default(tile_px)
    image = _outlined(photo, quad)
    key = "texture-size-" + hashlib.sha256(image + json.dumps([SIZE_VERSION, model]).encode()).hexdigest()
    hit = await vision.cache_get(settings, db, key)
    answer: SizeAnswer | None = None
    if hit:
        try:
            answer = SizeAnswer.model_validate(hit)
        except ValidationError:
            answer = None
    if answer is None:
        content = [{"type": "input_text", "text": PROMPT}, {"type": "input_image", "image_url": "data:image/jpeg;base64," + base64.b64encode(image).decode()}]
        try:
            text = await vision.ask_json(content, SizeAnswer.model_json_schema(), "texture_size", settings, vision.client_for(state, model), model)
            answer = SizeAnswer.model_validate_json(text) if text else None
        except (ValidationError, Exception) as exc:  # noqa: BLE001 - any failure falls back to the default
            logger.warning("Texture size estimate failed: %s", str(exc)[:200])
            answer = None
        if answer is None:
            return default(tile_px)
        await vision.cache_put(settings, db, key, "texture_size", model, answer.model_dump())
    # The region's proportions are measured; trust the model's width and keep the measured proportions when its
    # height disagrees by more than a quarter.
    rw, rh = region_px
    width = answer.width_cm
    height = answer.height_cm if abs((answer.width_cm / answer.height_cm) / (rw / rh) - 1) <= 0.25 else width * rh / rw
    tile_w = float(np.clip(width * tile_share[0], 0.5, 500))
    tile_h = tile_w * tile_px[1] / tile_px[0]
    return {"width_cm": round(tile_w, 1), "height_cm": round(tile_h, 1), "source": "ai", "confidence": answer.confidence, "cue": answer.cue,
            "region_cm": [round(width, 1), round(height, 1)], "model": model}
