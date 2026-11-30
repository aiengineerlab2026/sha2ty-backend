"""The work order's appearance reference: the request's own clean render (its materials, sizes and added parts)
through the image model (image_match.ImageMatcher.edit) as a photograph of the same piece, labelled as a reference.
One picture a request revision, cached on disk by the render's hash. A render the model cannot turn into a photo
stays as it is (logged), never failing the download. The technical drawings are never sent: their numbers stay exact."""

from __future__ import annotations

import asyncio
import hashlib
import io
import logging
from typing import Any

from PIL import Image

from app.core.config import Settings
from app.services.image_match import ImageMatcher, ImageMatchError, reference_png

logger = logging.getLogger(__name__)

PIECE = (
    "Image 1 is a plain 3D render of a piece of furniture. Turn it into a real, high-end photograph of exactly this piece: "
    "the same silhouette, proportions, parts, colours, surface patterns and any picture already printed on a surface, and the same camera angle, "
    "with real materials, physically correct light, reflections and soft shadows, on a clean light studio background. Do not redesign it, add or "
    "remove parts, or replace a pattern or picture that is already on a surface. No people or watermarks; a single photo, not a collage."
)
def _size(width: int, height: int) -> str:
    ratio = width / max(height, 1)
    return "1536x1024" if ratio > 1.2 else "1024x1536" if ratio < 0.83 else "1024x1024"


async def _photo(render: bytes, prompt: str, settings: Settings, client: Any, gate: asyncio.Semaphore) -> bytes:
    """`render` as a photo of the same pixel size (JPEG); the render itself when the model fails."""
    source = Image.open(io.BytesIO(render))
    key = hashlib.sha256(prompt.encode() + render).hexdigest()
    # ponytail: local disk cache, move it to R2 if the API runs on several hosts.
    path = settings.storage_dir / "report-photos" / f"{key}.jpg"
    if path.exists():
        return path.read_bytes()
    try:
        async with gate:
            image = await ImageMatcher(settings, client).edit(prompt, [reference_png(render)], size=_size(*source.size), quality=settings.openai_image_quality)
    except ImageMatchError as exc:
        logger.warning("Report photo not made, the render is used: %s", exc)
        return render
    photo = Image.open(io.BytesIO(image)).convert("RGB").resize(source.size, Image.LANCZOS)
    out = io.BytesIO()
    photo.save(out, "JPEG", quality=88, optimize=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(out.getvalue())
    return out.getvalue()


async def appearance(render: bytes | None, settings: Settings, client: Any) -> tuple[bytes | None, bool]:
    """The work order's expected final appearance: the request's own clean render made a photo (one image call,
    cached by the render's hash: a report downloaded again costs nothing). (picture, made by the image model); the
    render itself (False) when the model is not available or fails — never a reason not to make the report."""
    if not render:
        return None, False
    photo = await _photo(render, PIECE, settings, client, asyncio.Semaphore(1))
    return photo, photo is not render
