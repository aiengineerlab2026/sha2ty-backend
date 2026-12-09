"""Room Collections (requirements.md): bodies of the collections API and the checks on a collection's scene.

The scene is the planner's PlanSnapshot (geometry + placed furniture instances, metres and degrees, Y up, each item
standing on its bottom-centre at x, y, z and turned rotation_y counter-clockwise seen from above)."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

ROOM_TYPES = ("living_room", "salon", "bedroom", "dining_room", "kids_room", "office", "other")
MOUNTS = ("floor", "wall", "ceiling")
MAX_ITEMS = 300
MAX_SPAN = 200.0  # metres: no room is bigger
MAX_SIZE = 20.0  # metres: no piece of furniture is bigger


class CreateCollectionBody(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    room_type: str = Field(default="living_room", pattern=r"^[a-z_]{2,40}$")
    description: str = Field(default="", max_length=4000)
    width: float = Field(default=4.0, gt=0.5, le=50)
    depth: float = Field(default=4.0, gt=0.5, le=50)
    height: float = Field(default=2.8, gt=1.8, le=10)
    # A 2D plan converted to 3D (POST /api/plans/convert-to-3d): its rooms and walls become the collection's room;
    # the sizes above are then read from it.
    geometry: dict[str, Any] | None = None

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Give the collection a name.")
        return v.strip()


class UpdateCollectionBody(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    room_type: str | None = Field(default=None, pattern=r"^[a-z_]{2,40}$")
    description: str | None = Field(default=None, max_length=4000)
    reference_images: list[str] | None = Field(default=None, max_length=20)
    thumbnail_url: str | None = None


class SaveCollectionVersionBody(BaseModel):
    note: str = Field(default="", max_length=500)
    # The version the editor started from: a save based on an older one is refused (409), never overwrites.
    expected_version: int | None = Field(default=None, ge=0)


class PublishBody(BaseModel):
    visibility: Literal["public", "private"] = "public"


class CustomiseBody(BaseModel):
    title: str = Field(default="", max_length=200)


def _finite(v: Any, limit: float) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and abs(v) <= limit


def scene_errors(scene: dict[str, Any]) -> list[str]:
    """What makes a scene unusable: missing or broken transforms, impossible sizes, duplicate instances, a support
    that is not in the room. Positions are metres in the room (|v| ≤ 200), sizes 0–20 m, rotations finite degrees."""
    errors: list[str] = []
    items = scene.get("items")
    if not isinstance(items, list):
        return ["The scene has no furniture list."]
    if len(items) > MAX_ITEMS:
        errors.append(f"A room holds at most {MAX_ITEMS} pieces.")
    ids: set[str] = set()
    for i, item in enumerate(items[:MAX_ITEMS]):
        if not isinstance(item, dict):
            errors.append(f"Item {i + 1} is not a piece of furniture.")
            continue
        name = item.get("title") or item.get("instanceId") or f"item {i + 1}"
        iid = item.get("instanceId")
        if not isinstance(iid, str) or not iid or len(iid) > 120:
            errors.append(f"“{name}” has no instance id.")
        elif iid in ids:
            errors.append(f"“{name}” appears twice with the same instance id.")
        else:
            ids.add(iid)
        if not isinstance(item.get("modelId"), str) or not item.get("modelId"):
            errors.append(f"“{name}” has no model.")
        url = item.get("glbUrl")
        if not isinstance(url, str) or not url.startswith(("https://", "http://localhost", "/")) or ".." in url:
            errors.append(f"“{name}” has no valid 3D file.")
        for key in ("x", "y", "z"):
            if not _finite(item.get(key, 0), MAX_SPAN):
                errors.append(f"“{name}” has an invalid position ({key}).")
        if not _finite(item.get("rotation_y", 0), 1e6) or not _finite(item.get("rotation_x", 0) or 0, 90):
            errors.append(f"“{name}” has an invalid rotation.")
        for key in ("width_m", "height_m", "depth_m"):
            v = item.get(key)
            if not _finite(v, MAX_SIZE) or v <= 0:
                errors.append(f"“{name}” has an invalid size ({key}).")
        if item.get("mount", "floor") not in MOUNTS:
            errors.append(f"“{name}” has an unknown mount.")
        if item.get("measurement", "confirmed") not in ("estimated", "confirmed"):
            errors.append(f"“{name}” has an unknown measurement status.")
    for item in items[:MAX_ITEMS]:
        support = item.get("support_id") if isinstance(item, dict) else None
        if support is not None and (support not in ids or support == item.get("instanceId")):
            errors.append(f"“{item.get('title') or item.get('instanceId')}” stands on a piece that is not in the room.")
    return errors


def inventory(scene: dict[str, Any]) -> list[dict[str, Any]]:
    """The furniture list with quantities: identical pieces (same model, same file, same size) counted together."""
    groups: dict[tuple[Any, ...], dict[str, Any]] = {}
    for item in scene.get("items") or []:
        key = (item.get("modelId"), item.get("designId"), item.get("designVersion"), item.get("glbUrl"),
               round(float(item.get("width_m") or 0), 3), round(float(item.get("height_m") or 0), 3), round(float(item.get("depth_m") or 0), 3))
        entry = groups.setdefault(key, {
            "model_id": item.get("modelId"), "design_id": item.get("designId"), "title": item.get("title") or "",
            "company": item.get("company") or "", "glb_url": item.get("glbUrl"), "category": item.get("category"),
            "width_m": item.get("width_m"), "height_m": item.get("height_m"), "depth_m": item.get("depth_m"),
            "measurement": item.get("measurement", "confirmed"), "quantity": 0, "instances": [],
        })
        entry["quantity"] += 1
        entry["instances"].append(item.get("instanceId"))
    return list(groups.values())
