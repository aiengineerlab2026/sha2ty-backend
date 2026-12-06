"""A photographed material made into a texture for one part (services/texture_extract.py). Stateless: the processed
images come back in the response for the editor to preview; they are stored (POST /api/files) only when applied."""

from __future__ import annotations

import base64
import json
from typing import Annotated, Literal

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from app.api.designs import User
from app.services.texture_extract import Extraction, TextureError, encode, extract

router = APIRouter(prefix="/api/textures", tags=["textures"])

MAX_PHOTO = 15 * 1024 * 1024
MAP_SIDE = 1024  # the relief maps are fine detail: half the colour map's size is plenty


class Extracted(BaseModel):
    color: str  # data: URL (JPEG)
    normal: str | None  # data: URL (JPEG), tangent space, green up
    roughness: str | None  # data: URL (JPEG), glTF roughness in green
    width: int
    height: int
    confidence: float
    needs_review: bool
    reasons: list[str]
    quad: list[list[float]]  # the photo's region used: TL TR BR BL, 0..1
    auto_quad: bool
    tilt: float
    period: tuple[float | None, float | None]
    repeats: tuple[int, int]


def _data_url(img: np.ndarray, side: int | None = None) -> str:
    if side and max(img.shape[:2]) > side:
        k = side / max(img.shape[:2])
        img = cv2.resize(img, (round(img.shape[1] * k), round(img.shape[0] * k)), interpolation=cv2.INTER_AREA)
    return "data:image/jpeg;base64," + base64.b64encode(encode(img, "jpg")).decode()


def _quad(raw: str | None) -> list[list[float]] | None:
    if not raw:
        return None
    try:
        quad = json.loads(raw)
        points = [[float(x), float(y)] for x, y in quad]
    except (ValueError, TypeError) as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "quad must be four [x, y] corners.") from exc
    if len(points) != 4:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "quad must be four [x, y] corners.")
    return points


@router.post("/extract", response_model=Extracted)
async def extract_texture(
    _user: User,
    image: Annotated[UploadFile, File()],
    mode: Annotated[Literal["tile", "single"], Form()] = "tile",
    quad: Annotated[str | None, Form()] = None,
    light: Annotated[bool, Form()] = True,
    glare: Annotated[bool, Form()] = True,
    maps: Annotated[bool, Form()] = True,
) -> Extracted:
    """Photo → the material's texture: corrected geometry and light; one seamless repeat ("tile") or the whole
    region ("single"); optional normal and roughness maps; and how sure the extraction is. `quad` (JSON, four
    corners 0..1, TL TR BR BL) replaces the automatic region."""
    data = await image.read(MAX_PHOTO + 1)
    if len(data) > MAX_PHOTO:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "Photo is larger than 15 MB.")
    corners = _quad(quad)
    try:
        r: Extraction = await run_in_threadpool(extract, data, mode, corners, light, glare, maps)
    except TextureError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc
    return Extracted(
        color=_data_url(r.color),
        normal=_data_url(r.normal, MAP_SIDE) if r.normal is not None else None,
        roughness=_data_url(r.roughness, MAP_SIDE) if r.roughness is not None else None,
        width=int(r.color.shape[1]),
        height=int(r.color.shape[0]),
        confidence=r.confidence,
        needs_review=r.needs_review,
        reasons=r.reasons,
        quad=r.quad,
        auto_quad=r.auto_quad,
        tilt=r.tilt,
        period=r.period,
        repeats=r.repeats,
    )
