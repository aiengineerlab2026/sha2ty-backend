"""AI extraction, only when the person chooses it. Three steps, each checked:

1. Read: the vision model looks at the photo and answers in a fixed structure (material, pattern, its directions,
   the best flat representative region, distortions present, whether redrawing is needed). Its answer is advice.
2. Execute: OpenCV does the work with that advice (region, pattern type, direction), so every pixel is still the
   photo's and every transformation is exact. The same quality checks judge the result.
3. Redraw (only when allowed, and only if step 2 is blocked or the model says the photo cannot be recovered by
   transformations): an image model draws a flat texture from the straightened region. That picture is an AI
   approximation and is labelled so; it then goes through the standard pipeline (exact repeat, seamless joins) and
   extra checks against the original photo: colour, proportions, aspect ratio.

A text-only model never "returns pixels". Results are cached by the photo's hash, the options and the models, so the
same request never pays twice. Provider failures raise AiUnavailable; the caller keeps the standard result.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field, ValidationError

from app.core.config import Settings
from app.services import vision

from . import pipeline, quality
from .common import decode, encode, fit

logger = logging.getLogger(__name__)

AI_VERSION = "ai-1"
FULL = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]

RECONSTRUCT = (
    "Extract the actual surface material from the supplied reference photograph. Produce a flat, front-facing material "
    "texture under neutral and uniform lighting. Remove perspective distortion, shadows, reflections and folds. Preserve "
    "the original colors, motifs, spacing, proportions and fine surface details. Do not redesign, simplify or invent "
    "decorative elements. {mode} Return only the material texture, without objects, backgrounds, borders or "
    "presentation mockups."
)
TILE_MODE = "For tile mode, produce one complete repeating unit with seamless opposite boundaries."
SINGLE_MODE = "For single-image mode, preserve the complete selected composition."

ANALYSE = (
    "You are inspecting a photograph of a furniture or upholstery material so that software can extract its texture. "
    "Answer only with the JSON object. Coordinates are fractions of the photo's width and height (0 = left/top, 1 = "
    "right/bottom). `region`: the four corners (top-left, top-right, bottom-right, bottom-left) of the largest flat, "
    "evenly lit area that shows only the material (no background, objects, piping, folds or labels); for a pattern, "
    "it should hold at least two full repeats each way when possible. `pattern`: stripes (one repeating direction), "
    "lattice (a 2D repeat: checks, geometric, floral, staggered or half-drop prints), directional (grain or fibres "
    "without a repeat, e.g. wood), uniform (plain cloth, leather, fine grain), irregular (marble, stone), single (a "
    "picture that does not repeat). `repeats_across` / `repeats_down`: how many full repeats of the pattern are "
    "visible across / down the region (null if it does not repeat). `rotation_degrees`: how far the pattern's main "
    "direction is turned from the region's edges by the camera (counter-clockwise positive), 0 if it is the design's "
    "own angle. Flags: curved, shadows, reflections, folds, background (in the photo as a whole). "
    "`needs_reconstruction`: true only if straightening, cropping and evening the light could not give a clean texture "
    "(the material is mostly hidden, crumpled or out of focus)."
)


class Analysis(BaseModel):
    material: Literal["fabric", "leather", "wood", "stone", "marble", "paper", "plastic", "metal", "other"] = "other"
    pattern: Literal["stripes", "lattice", "directional", "uniform", "irregular", "single"]
    stripe_direction: Literal["vertical", "horizontal", "diagonal", "none"] = "none"
    region: list[list[float]] | None = Field(default=None, min_length=4, max_length=4)
    repeats_across: float | None = None
    repeats_down: float | None = None
    rotation_degrees: float = 0.0
    curved: bool = False
    shadows: bool = False
    reflections: bool = False
    folds: bool = False
    background: bool = False
    needs_reconstruction: bool = False
    notes: str = ""


class AiUnavailable(RuntimeError):
    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


@dataclass
class AiInfo:
    model: str
    image_model: str | None = None
    analysis: dict[str, Any] | None = None
    reconstructed: bool = False
    cached: bool = False
    notes: list[str] = field(default_factory=list)

    def dict(self) -> dict[str, Any]:
        return {"model": self.model, "image_model": self.image_model, "analysis": self.analysis, "reconstructed": self.reconstructed,
                "cached": self.cached, "notes": self.notes}


def cache_key(data: bytes, options: dict[str, Any], model: str, image_model: str) -> str:
    h = hashlib.sha256(data)
    h.update(json.dumps(options, sort_keys=True).encode())
    h.update(f"|{model}|{image_model}|{AI_VERSION}|{pipeline.VERSION}".encode())
    return "texture-" + h.hexdigest()


def _valid_region(region: list[list[float]] | None) -> list[list[float]] | None:
    if not region or len(region) != 4:
        return None
    q = np.clip(np.array(region, np.float64), 0, 1)
    area = cv2.contourArea(q.astype(np.float32))
    return q.tolist() if area >= 0.04 else None


async def _analyse(photo: np.ndarray, settings: Settings, client, model: str) -> Analysis:
    jpeg = encode(fit(photo, 1536), "jpg", 88)
    content = [{"type": "input_text", "text": ANALYSE},
               {"type": "input_image", "image_url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}]
    text = await vision.ask_json(content, Analysis.model_json_schema(), "texture_analysis", settings, client, model)
    if not text:
        raise AiUnavailable("The AI model did not answer. The standard extraction is shown instead.")
    try:
        return Analysis.model_validate_json(text)
    except ValidationError as exc:
        logger.warning("Texture analysis unreadable: %s", str(exc)[:300])
        raise AiUnavailable("The AI model's answer could not be read. The standard extraction is shown instead.") from exc


def _hints(a: Analysis, mode: str, user: dict[str, Any]) -> dict[str, Any]:
    """The model's advice as the standard pipeline's options; the person's own choices always win."""
    kind = a.pattern if a.pattern != "single" else None
    direction = a.stripe_direction if a.stripe_direction in ("vertical", "horizontal") else None
    return {
        "quad": user.get("quad") or _valid_region(a.region),
        "pattern": user.get("pattern") or (kind if mode == "tile" else None),
        "direction": user.get("direction") or direction,
        "rotate": user.get("rotate"),
        "repeat": user.get("repeat"),
    }


def _agreement(a: Analysis, r: pipeline.Result) -> quality.Check | None:
    """The model's count of repeats against the measured one (advice cross-checked, not trusted)."""
    if r.mode != "tile" or a.pattern not in ("stripes", "lattice") or r.rectified is None:
        return None
    w, h = r.rectified.shape[1], r.rectified.shape[0]
    measured = [w / r.period[0] if r.period[0] else None, h / r.period[1] if r.period[1] else None]
    said = [a.repeats_across, a.repeats_down]
    off = [abs(m / s - 1) for m, s in zip(measured, said) if m and s]
    if not off:
        return None
    v = max(off)
    status = "pass" if v <= 0.25 else "warn"
    return quality.Check("ai_agreement", status, v, "within 25%", False,
                         "The measured repeat agrees with the AI's reading." if status == "pass" else "The measured repeat differs from what the AI saw: check the repeat size.")


def _compare(original: np.ndarray, drawn: np.ndarray, mode: str) -> list[quality.Check]:
    """A redrawn texture against the photographed material: colour (chroma and lightness of the medians) and, in
    single-image mode, proportions."""
    a = cv2.cvtColor(fit(original, 512), cv2.COLOR_BGR2LAB).astype(np.float32).reshape(-1, 3)
    b = cv2.cvtColor(fit(drawn, 512), cv2.COLOR_BGR2LAB).astype(np.float32).reshape(-1, 3)
    ma, mb = np.median(a, 0), np.median(b, 0)
    d_ab = float(np.linalg.norm(ma[1:] - mb[1:]))
    d_l = float(abs(ma[0] - mb[0]))
    v = max(d_ab / 6, d_l / 25)
    status = "pass" if v <= 1 else "warn" if v <= 1.6 else "fail"
    checks = [quality.Check("ai_colour", status, d_ab, "Δa*b* ≤ 6, ΔL ≤ 25", True,
                            {"pass": "The redrawn texture keeps the photo's colour.", "warn": "The redrawn texture's colour differs a little from the photo.",
                             "fail": "The redrawn texture's colour differs from the photo."}[status])]
    if mode == "single":
        checks.append(quality.aspect_check(drawn, original.shape[1] / original.shape[0]))
    return checks


def _fit_aspect(img: np.ndarray, aspect: float) -> np.ndarray:
    """An image model returns its own canvas size: cut (never stretch) the centre to the region's proportions."""
    h, w = img.shape[:2]
    if w / h > aspect:
        nw = round(h * aspect)
        return img[:, (w - nw) // 2 : (w - nw) // 2 + nw]
    nh = round(w / aspect)
    return img[(h - nh) // 2 : (h - nh) // 2 + nh]


async def extract(
    data: bytes,
    mode: str,
    user: dict[str, Any],
    flags: dict[str, bool],
    allow_redraw: bool,
    settings: Settings,
    state,
    store,
) -> tuple[pipeline.Result, AiInfo]:
    """`user`: the person's quad/pattern/direction/rotate/repeat; `flags`: light/glare/maps/images; `store` saves a
    redrawn image (store.save) and reads it back (store.load) from file storage, so a cached redraw is reused."""
    db = getattr(state, "auth_http", None)
    model = settings.texture_ai_model or await vision.current_model(settings, db)
    image_model = settings.texture_ai_image_model or model
    if not vision.configured(settings, model):
        raise AiUnavailable("AI extraction is not set up on this server. The standard extraction is shown instead.")
    key = cache_key(data, {"mode": mode, **user, "redraw": allow_redraw}, model, image_model)
    info = AiInfo(model=model)
    photo = decode(data)
    hit = await vision.cache_get(settings, db, key)
    if hit and hit.get("analysis"):
        analysis = Analysis.model_validate(hit["analysis"])
        info.cached = True
    else:
        analysis = await _analyse(photo, settings, vision.client_for(state, model), model)
        hit = {"analysis": analysis.model_dump()}
        await vision.cache_put(settings, db, key, "texture_ai", model, hit)
    info.analysis = analysis.model_dump()
    hints = _hints(analysis, mode, user)
    result = pipeline.run(photo, mode=mode, **hints, **flags)
    extra = _agreement(analysis, result)
    if extra:
        result.checks.append(extra)
    if not allow_redraw or not (result.blocked or analysis.needs_reconstruction):
        if result.blocked and not allow_redraw:
            info.notes.append("The AI's advice still did not give a clean texture. Allow AI redrawing to let the model draw an approximation.")
        return result, info

    # Redraw: from the straightened region only (no background), then the standard pipeline on the drawing.
    info.image_model = image_model
    source = result.rectified if result.rectified is not None else photo
    drawn_bytes = None
    if hit.get("image_key"):
        try:
            drawn_bytes = await store.load(hit["image_key"])
            info.cached = True
        except Exception:  # noqa: BLE001 - a missing cached file is simply drawn again
            drawn_bytes = None
    if drawn_bytes is None:
        prompt = RECONSTRUCT.format(mode=TILE_MODE if mode == "tile" else SINGLE_MODE)
        try:
            drawn_bytes = await vision.clean_image(prompt, encode(fit(source, 1536), "jpg", 90), "image/jpeg", settings, vision.client_for(state, image_model), image_model)
        except vision.VisionImageError as exc:
            raise AiUnavailable(f"The AI image model could not redraw the texture ({exc.message}). The standard extraction is shown instead.") from exc
        image_key = await store.save(key, drawn_bytes)
        hit["image_key"] = image_key
        await vision.cache_put(settings, db, key, "texture_ai", model, hit)
    drawn = decode(drawn_bytes)
    if mode == "single":
        drawn = _fit_aspect(drawn, source.shape[1] / source.shape[0])
    redrawn = pipeline.run(drawn, mode=mode, quad=FULL, pattern=hints["pattern"], direction=hints["direction"], **flags)
    redrawn.checks.extend(_compare(source, drawn, mode))
    redrawn.quad, redrawn.auto_quad = result.quad, result.auto_quad
    redrawn.overlay = result.overlay
    info.reconstructed = True
    info.notes.append("This texture was redrawn by an AI image model from your photo: an approximation, not the photographed material itself.")
    return redrawn, info
