"""A furnished room photo read into separate pieces of furniture (not the 2D floor plan reader).

The vision model is asked for the room's size, the camera, and every complete piece of furniture: its box in the
photo, what it is, its size, where it stands on the floor of the room (metres, room coordinates), which way it faces,
what it stands on, and which pieces are identical. These are estimates from one photo and stay marked as estimated:
they are cleaned (sizes and places kept physical and inside the room) but never presented as measurements.

Room coordinates (requirements.md §5): metres, origin at the back-left corner of the floor as seen in the photo, x to
the right along the back wall, z towards the camera; a piece's x, z is the centre of its footprint; rotation in
degrees counter-clockwise seen from above, 0 = its front faces the camera (+z).

Each piece is cut out of the photo (GrabCut from its box, background transparent) as the reference for its own
3D model; identical pieces share one model and become separate placed instances.
"""

from __future__ import annotations

import io
import json
import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, ValidationError, field_validator

from app.services import photo_tools

MIN_ROOM, MAX_ROOM = 2.0, 20.0
MAX_OBJECTS = 40


class SceneObject(BaseModel):
    id: str = Field(min_length=1, max_length=40)
    name_en: str = Field(default="", max_length=120)
    name_ar: str = Field(default="", max_length=120)
    # furniture | lighting | decor (the catalogue's categories); kind: what it is exactly ("L-shaped sofa").
    category: Literal["furniture", "lighting", "decor"] = "furniture"
    kind: str = Field(default="", max_length=80)
    # Its box in the photo: fractions of the width and height [x0, y0, x1, y1].
    box: list[float] = Field(min_length=4, max_length=4)
    width_m: float = Field(gt=0, le=10)
    height_m: float = Field(gt=0, le=5)
    depth_m: float = Field(gt=0, le=10)
    x_m: float
    z_m: float
    rotation_deg: float = 0
    # The piece it stands on (a lamp on a side table), else null (the floor). Wall: hung on the wall.
    on: str | None = None
    mount: Literal["floor", "wall", "ceiling"] = "floor"
    # The id of an identical piece (the same model): dining chairs, a pair of poufs.
    same_as: str | None = None
    visible: Literal["full", "partial"] = "full"
    # What could not be seen (the back, legs hidden by a rug…): estimated, never confirmed.
    hidden: str = Field(default="", max_length=300)
    material: str = Field(default="", max_length=120)
    color: str = Field(default="", max_length=60)
    confidence: float = Field(default=0.5, ge=0, le=1)
    placement_confidence: float = Field(default=0.5, ge=0, le=1)

    @field_validator("box")
    @classmethod
    def _box(cls, v: list[float]) -> list[float]:
        x0, y0, x1, y1 = (min(1.0, max(0.0, float(c))) for c in v)
        if x1 - x0 < 0.01 or y1 - y0 < 0.01:
            raise ValueError("empty box")
        return [x0, y0, x1, y1]


class Opening(BaseModel):
    kind: Literal["door", "window"]
    wall: Literal["back", "left", "right", "front"]
    along_m: float = 0
    width_m: float = Field(default=0.9, gt=0, le=10)


class RoomScene(BaseModel):
    room_type: Literal["living_room", "salon", "bedroom", "dining_room", "kids_room", "office", "other"] = "living_room"
    width_m: float = Field(gt=0, le=50)
    depth_m: float = Field(gt=0, le=50)
    height_m: float = Field(default=2.8, gt=0, le=10)
    camera: str = Field(default="", max_length=300)
    openings: list[Opening] = Field(default_factory=list, max_length=20)
    objects: list[SceneObject] = Field(default_factory=list, max_length=MAX_OBJECTS)
    confidence: float = Field(default=0.5, ge=0, le=1)
    scale_confidence: float = Field(default=0.4, ge=0, le=1)
    notes: str = Field(default="", max_length=600)


PROMPT = """You are an interior surveyor. Read this photo of a furnished room and list every COMPLETE piece of
furniture and every lamp, so each can be made separately in 3D and put back where it stands.

Rules:
- One entry per complete piece (a sofa, an armchair, a pouf, a coffee table, a side table, a rug is NOT furniture:
  skip rugs, curtains, plants, small objects, pictures). Cushions, legs, drawers, seat or back cushions belong to
  their piece: never list them separately.
- box: the piece's tight box in the photo as fractions [x0, y0, x1, y1] of the image width and height.
- Sizes in metres (width across its front, height, depth front to back), from the piece's type and the room's
  perspective (doors ~2.0 m high, seats ~0.45 m, tables ~0.75 m). Never 0.
- The room: estimate its floor width (along the back wall) and depth (back wall to the camera) and height.
- Place each piece on the floor in ROOM coordinates, not image pixels: origin at the back-left floor corner as seen
  in the photo, x_m to the right along the back wall, z_m from the back wall towards the camera; x_m, z_m are the
  centre of its footprint. Use perspective (pieces lower in the image are nearer, the floor's vanishing lines) and
  the pieces' real sizes. Keep pieces apart as they are in the photo: a coffee table in front of the sofa, chairs
  around their table, nightstands beside the bed.
- rotation_deg: which way its front faces, counter-clockwise seen from above: 0 = facing the camera, 90 = facing
  right (seen from the camera), 180 = facing the back wall, 270 = facing left.
- on: the id of the piece it stands on (a table lamp on a side table), else null. mount "wall" for wall shelves or
  wall lamps, "ceiling" for pendants.
- same_as: the id of an IDENTICAL piece (same model: dining chairs, a pair of poufs), else null.
- visible "partial" when part is hidden; say in `hidden` what you could not see. Never invent hidden details.
- confidence: how sure you are it is this piece; placement_confidence: how sure its place and size are.
- scale_confidence: how sure the room's metres are (low without a known measurement).
Ids: short and unique ("sofa", "pouf_1"). Names in English and Arabic."""


def schema() -> dict[str, Any]:
    return RoomScene.model_json_schema()


def parse(text: str | None) -> RoomScene | None:
    if not text:
        return None
    try:
        return RoomScene.model_validate(json.loads(text))
    except (json.JSONDecodeError, ValidationError):
        # One bad object should not lose the room: keep the ones that validate.
        try:
            raw = json.loads(text)
            objects = []
            for o in raw.get("objects") or []:
                try:
                    objects.append(SceneObject.model_validate(o))
                except ValidationError:
                    continue
            return RoomScene.model_validate({**raw, "objects": [o.model_dump() for o in objects]})
        except (json.JSONDecodeError, ValidationError, AttributeError):
            return None


def _half_extents(o: SceneObject) -> tuple[float, float]:
    a = math.radians(o.rotation_deg)
    return (abs(math.cos(a)) * o.width_m + abs(math.sin(a)) * o.depth_m) / 2, (abs(math.sin(a)) * o.width_m + abs(math.cos(a)) * o.depth_m) / 2


def sanitize(scene: RoomScene) -> RoomScene:
    """Physical and inside the room: the room holds every piece (it grows rather than squeezing furniture), pieces are
    kept inside its walls, ids unique, `same_as` points at the first of its group, `on` at a piece in the room."""
    objects: list[SceneObject] = []
    seen: set[str] = set()
    for o in scene.objects[:MAX_OBJECTS]:
        oid = o.id
        n = 2
        while oid in seen:
            oid, n = f"{o.id}_{n}", n + 1
        seen.add(oid)
        objects.append(o.model_copy(update={"id": oid, "rotation_deg": o.rotation_deg % 360}))
    ids = {o.id for o in objects}
    root: dict[str, str] = {}

    def find(i: str) -> str:
        while root.get(i, i) != i:
            i = root[i]
        return i

    for o in objects:
        if o.same_as in ids and o.same_as != o.id:
            root[find(o.id)] = find(o.same_as)
    first = {}
    for o in objects:  # the group's first piece in the list names it
        first.setdefault(find(o.id), o.id)
    span_x = max([MIN_ROOM, scene.width_m] + [o.width_m + 0.2 for o in objects])
    span_z = max([MIN_ROOM, scene.depth_m] + [o.depth_m + 0.2 for o in objects])
    width, depth = min(MAX_ROOM, span_x), min(MAX_ROOM, span_z)
    out = []
    for o in objects:
        hx, hz = _half_extents(o)
        x = min(max(o.x_m, hx), max(hx, width - hx))
        z = min(max(o.z_m, hz), max(hz, depth - hz))
        group = first[find(o.id)]
        out.append(o.model_copy(update={
            "x_m": round(x, 3), "z_m": round(z, 3),
            "same_as": None if group == o.id else group,
            "on": o.on if o.on in ids and o.on != o.id else None,
        }))
    return scene.model_copy(update={"objects": out, "width_m": round(width, 2), "depth_m": round(depth, 2),
                                    "height_m": round(min(6.0, max(2.2, scene.height_m)), 2)})


def groups(scene: RoomScene) -> dict[str, list[SceneObject]]:
    """Unique pieces → their instances (identical pieces share one model)."""
    out: dict[str, list[SceneObject]] = {}
    for o in scene.objects:
        out.setdefault(o.same_as or o.id, []).append(o)
    return out


def cutout(photo: bytes, box: list[float]) -> bytes:
    """One piece out of the photo: GrabCut from its box (the existing segmentation), background transparent; pixels
    untouched, so the piece's own shape and colours are what the generator sees."""
    from PIL import Image

    img = Image.open(io.BytesIO(photo)).convert("RGB")
    rgb = photo_tools.to_array(img)
    h, w = rgb.shape[:2]
    mask = photo_tools.silhouette(rgb, box)
    x0, y0, x1, y1 = box
    return photo_tools.cutout(np.ascontiguousarray(rgb), (int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)), mask)


def placed_items(scene: RoomScene, models: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """The planner's placed furniture for every instance whose model is ready (`models`: group id → the saved model
    {model_id, glb_url, title, company?, category}). Estimated sizes and places are marked so; the first, estimated
    arrangement is kept as `original` (never rewritten by later edits). A piece on another stands on its top."""
    by_id = {o.id: o for o in scene.objects}
    out = []
    for o in scene.objects:
        model = models.get(o.same_as or o.id)
        if not model:
            continue
        support = by_id.get(o.on) if o.on else None
        y = round(support.height_m, 3) if support and o.mount == "floor" else 0.0
        if o.mount == "ceiling":
            y = round(max(0.0, scene.height_m - o.height_m), 3)
        out.append({
            "instanceId": f"room-{o.id}", "modelId": model["model_id"], "title": model.get("title") or o.name_en or o.kind,
            "company": model.get("company") or "", "glbUrl": model["glb_url"], "category": model.get("category") or o.category,
            "width_m": o.width_m, "height_m": o.height_m, "depth_m": o.depth_m,
            "x": o.x_m, "y": y, "z": o.z_m, "rotation_y": round(o.rotation_deg, 1), "mount": o.mount,
            # Its support is linked once that piece is in the room too (until then it waits at the support's height).
            **({"support_id": f"room-{support.id}"} if support and models.get(support.same_as or support.id) else {}),
            "measurement": "estimated",
            "original": {"x": o.x_m, "y": y, "z": o.z_m, "rotation_y": round(o.rotation_deg, 1)},
            "warnings": [],
        })
    return out
