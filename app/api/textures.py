"""Texture Studio (services/texture): a photographed material made into a texture for one part. Stateless for the
standard extraction: the images come back in the response and are stored (POST /api/files) only when the person
applies them. AI extraction runs only when asked for (method=ai), and only on this server."""

from __future__ import annotations

import base64
import json
from typing import Annotated, Any, Literal

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from app.api.designs import User
from app.core.config import get_settings
from app.services.cdn import CdnError
from app.services.texture import TextureError, encode, run
from app.services.texture import ai as texture_ai
from app.services.texture import size as texture_size
from app.services.texture.common import decode
from app.services.texture.common import fit, thumb
from app.services.texture.pipeline import Result

router = APIRouter(prefix="/api/textures", tags=["textures"])

MAX_PHOTO = 15 * 1024 * 1024
MAP_SIDE = 1024  # the relief maps are fine detail: half the colour map's size is plenty


class Extracted(BaseModel):
    method: Literal["standard", "ai"]
    mode: Literal["tile", "single"]
    color: str  # data: URL (JPEG)
    normal: str | None  # approximate relief from the photo, tangent space, green up
    roughness: str | None  # approximate, glTF roughness in green
    width: int
    height: int
    pattern: dict[str, Any]
    checks: list[dict[str, Any]]
    blocked: bool
    reasons: list[str]
    quad: list[list[float]]
    auto_quad: bool
    turn: float
    design_angle: float
    period: tuple[int | None, int | None]
    repeats: tuple[int, int]
    overlay: list[list[list[float]]]
    rectified: str | None
    stages: list[dict[str, Any]]
    size: dict[str, Any]  # the tile's real width/height in cm, estimated by the vision model (source "ai"), or a default
    ai: dict[str, Any] | None = None
    ai_error: str | None = None


def _data_url(img: np.ndarray, side: int | None = None, quality: int = 92) -> str:
    if side:
        img = fit(img, side)
    return "data:image/jpeg;base64," + base64.b64encode(encode(img, "jpg", quality)).decode()


def _json(raw: str | None, name: str) -> Any:
    if not raw:
        return None
    try:
        return json.loads(raw)
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"{name} must be JSON.") from exc


def _quad(raw: str | None) -> list[list[float]] | None:
    quad = _json(raw, "quad")
    if quad is None:
        return None
    try:
        points = [[float(x), float(y)] for x, y in quad]
    except (TypeError, ValueError) as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "quad must be four [x, y] corners.") from exc
    if len(points) != 4:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "quad must be four [x, y] corners.")
    return points


def _repeat(raw: str | None) -> list[float] | None:
    rect = _json(raw, "repeat")
    if rect is None:
        return None
    try:
        values = [float(v) for v in rect]
    except (TypeError, ValueError) as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "repeat must be [x, y, width, height].") from exc
    if len(values) != 4 or not all(0 <= v <= 1 for v in values) or values[2] <= 0.01 or values[3] <= 0.01:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "repeat must be [x, y, width, height], fractions of the straightened photo.")
    return values


async def _size(data: bytes, r: Result, request: Request) -> dict[str, Any]:
    """The tile's real size: the vision model's estimate of the marked region, times the tile's share of it."""
    if r.rectified is None:
        return texture_size.default((r.color.shape[1], r.color.shape[0]))
    rh, rw = r.rectified.shape[:2]
    th, tw = r.color.shape[:2]
    share = (1.0, 1.0) if r.mode == "single" else (min(1.0, tw / rw), min(1.0, th / rh))
    photo = await run_in_threadpool(decode, data)
    return await texture_size.estimate(photo, r.quad, (rw, rh), share, (tw, th), get_settings(), request.app.state)


def _response(r: Result, method: str, debug: bool, size: dict[str, Any], ai: dict | None = None, ai_error: str | None = None) -> Extracted:
    stages = []
    for s in r.stages:
        stages.append({"id": s.id, "title": s.title, "metrics": s.metrics, "image": _data_url(thumb(s.image, 720), quality=80) if debug and s.image is not None else None})
    return Extracted(
        method=method, mode=r.mode,  # type: ignore[arg-type]
        color=_data_url(r.color),
        normal=_data_url(r.normal, MAP_SIDE) if r.normal is not None else None,
        roughness=_data_url(r.roughness, MAP_SIDE) if r.roughness is not None else None,
        width=int(r.color.shape[1]), height=int(r.color.shape[0]),
        pattern=r.pattern, checks=[c.dict() for c in r.checks], blocked=r.blocked, reasons=r.reasons,
        quad=r.quad, auto_quad=r.auto_quad, turn=r.turn, design_angle=r.design_angle, period=r.period, repeats=r.repeats,
        overlay=r.overlay, rectified=_data_url(r.rectified, 1024, 85) if debug and r.rectified is not None else None,
        stages=stages, size=size, ai=ai, ai_error=ai_error,
    )


class _Store:
    """Redrawn AI textures in file storage (R2), so a cached answer reuses its picture."""

    def __init__(self, cdn):
        self.cdn = cdn

    async def save(self, key: str, data: bytes) -> str:
        path = f"texture-ai/{key}.png"
        await run_in_threadpool(self.cdn.upload, path, data, "image/png")
        return path

    async def load(self, path: str) -> bytes:
        obj = await run_in_threadpool(self.cdn.get, path)
        body = obj["Body"]
        try:
            return body.read()
        finally:
            body.close()


@router.post("/extract", response_model=Extracted)
async def extract_texture(
    _user: User,
    request: Request,
    image: Annotated[UploadFile, File()],
    mode: Annotated[Literal["tile", "single"], Form()] = "tile",
    method: Annotated[Literal["standard", "ai"], Form()] = "standard",
    quad: Annotated[str | None, Form()] = None,
    pattern: Annotated[Literal["auto", "stripes", "lattice", "directional", "uniform", "irregular"], Form()] = "auto",
    direction: Annotated[Literal["auto", "vertical", "horizontal"], Form()] = "auto",
    rotate: Annotated[float | None, Form(ge=-45, le=45)] = None,
    repeat: Annotated[str | None, Form()] = None,
    light: Annotated[bool, Form()] = True,
    glare: Annotated[bool, Form()] = True,
    maps: Annotated[bool, Form()] = True,
    debug: Annotated[bool, Form()] = True,
    redraw: Annotated[bool, Form()] = False,
) -> Extracted:
    """Photo → the material's texture with every stage's picture and numbers, and independent quality checks.
    `method=ai` asks the configured vision model for advice first (and, with `redraw`, lets an image model draw an
    approximation when the photo cannot be recovered); without it no AI is called."""
    data = await image.read(MAX_PHOTO + 1)
    if len(data) > MAX_PHOTO:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "Photo is larger than 15 MB.")
    user = {"quad": _quad(quad), "pattern": None if pattern == "auto" else pattern, "direction": None if direction == "auto" else direction,
            "rotate": rotate, "repeat": _repeat(repeat)}
    flags = {"light": light, "glare": glare, "maps": maps, "images": debug}
    if method == "ai":
        try:
            r, info = await texture_ai.extract(data, mode, user, flags, redraw, get_settings(), request.app.state, _Store(getattr(request.app.state, "cdn", None)))
            return _response(r, "ai", debug, await _size(data, r, request), ai=info.dict())
        except TextureError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc
        except (texture_ai.AiUnavailable, CdnError) as exc:
            message = getattr(exc, "message", str(exc))
            # The person keeps a result: the standard extraction, with the reason AI did not run.
            try:
                r = await run_in_threadpool(lambda: run(data, mode=mode, **user, **flags))
            except TextureError as err:
                raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(err)) from err
            return _response(r, "standard", debug, await _size(data, r, request), ai_error=message)
    try:
        r = await run_in_threadpool(lambda: run(data, mode=mode, **user, **flags))
    except TextureError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc
    return _response(r, "standard", debug, await _size(data, r, request))


@router.post("/size")
async def texture_size_of(
    _user: User,
    request: Request,
    image: Annotated[UploadFile, File()],
) -> dict[str, Any]:
    """An image used as it is ("Original image"): its real width and height in cm, from the vision model."""
    data = await image.read(MAX_PHOTO + 1)
    if len(data) > MAX_PHOTO:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "Photo is larger than 15 MB.")
    try:
        photo = await run_in_threadpool(decode, data)
    except TextureError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc
    h, w = photo.shape[:2]
    return await texture_size.estimate(photo, [[0, 0], [1, 0], [1, 1], [0, 1]], (w, h), (1.0, 1.0), (w, h), get_settings(), request.app.state)
