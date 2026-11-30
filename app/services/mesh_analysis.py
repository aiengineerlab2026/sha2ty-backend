"""Vision AI mesh analysis: the photo read as physical components before Meshy runs, and the generated GLB checked
against them afterwards.

  photo ─ vision model ─▶ MeshAnalysis (validated JSON) ─▶ the Meshy prompt
                                                         ├─ Image to 3D `texture_prompt` (colours, materials; ≤ 800)
                                                         └─ Auto Split `prompt` (the parts to cut, 1–10 names; ≤ 600)
  Meshy GLB ─ match() ─▶ each mesh named after the component it is (geometry untouched), modular / partial / none

Meshy's Image to 3D has no prompt that shapes geometry (docs.meshy.ai/en/api/image-to-3d: `texture_prompt` only,
which guides the texture). So the full prompt is not sent as one text: each part of it goes to the parameter that
acts on it, and `conditioning()` records where each went and what had nowhere to go. Nothing is dropped silently.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

logger = logging.getLogger(__name__)

Ask = Callable[[str, dict], Awaitable[str | None]]

TEXTURE_PROMPT_MAX = 800  # Meshy Image to 3D texture_prompt
SPLIT_PROMPT_MAX = 600  # Meshy Auto Split prompt
SPLIT_MAX_PARTS = 10  # Auto Split reads 1–10 part names; more is a 400
MAX_COMPONENTS = 80  # a wardrobe's boards, fronts, hardware, rails and lights; more are reported, never dropped silently
MIN_IOU = 0.25  # a mesh is that component only when their front boxes overlap at least this much
LAYOUT_VERSION = 1


class Relation(BaseModel):
    type: Literal["attached_to", "inside", "above", "below", "left_of", "right_of", "in_front_of", "behind", "on"]
    target: str


class Dimensions(BaseModel):
    """Fractions of the whole object's width / height / depth (0..1]; None where the photo does not show it."""

    width: float | None = Field(default=None, gt=0, le=1)
    height: float | None = Field(default=None, gt=0, le=1)
    depth: float | None = Field(default=None, gt=0, le=1)


class Motion(BaseModel):
    """How a part really moves (services/animation.py turns it into an animation). `type` "none" for fixed parts.
    hinge: the edge of the part's own box it turns about (rotate / fold / lift). direction: where it slides
    (slide / extend / retract). limit: degrees for turning parts. travel: how far it slides, as a fraction of the
    whole object's size in that direction."""

    type: Literal["none", "rotate", "slide", "fold", "lift", "extend", "retract"] = "none"
    hinge: Literal["left", "right", "top", "bottom", "back", "front"] | None = None
    direction: Literal["front", "back", "left", "right", "up", "down"] | None = None
    limit: float | None = None
    travel: float | None = None
    # How far the photo shows it open (0 closed .. 1 fully open): kept as its authored position, apart from its shape.
    openFraction: float | None = Field(default=None, ge=0, le=1)
    revealsInterior: bool = False
    confidence: float = Field(default=0.0, ge=0, le=1)
    reason: str = ""

    @field_validator("hinge", "direction", mode="before")
    @classmethod
    def _none(cls, v: Any) -> Any:
        return None if v in ("none", "", None) else v

    @field_validator("openFraction", mode="before")
    @classmethod
    def _fraction(cls, v: Any) -> float | None:
        try:
            return None if v is None else min(max(float(v), 0.0), 1.0)
        except (TypeError, ValueError):
            return None

    @field_validator("confidence", mode="before")
    @classmethod
    def _unit(cls, v: Any) -> float:
        try:
            return min(max(float(v), 0.0), 1.0)
        except (TypeError, ValueError):
            return 0.0


class InteriorItem(BaseModel):
    kind: Literal["shelf", "rail", "divider", "drawer_box"]
    count: int = Field(default=1, ge=1, le=8)
    behind: list[str] = []  # the components it sits behind (door ids); empty: the whole interior


class Interior(BaseModel):
    """What is probably inside (the photo shows it closed): simple estimated parts, only when it is a storage piece."""

    hasInterior: bool = False
    confidence: float = Field(default=0.0, ge=0, le=1)
    items: list[InteriorItem] = []


KINDS = ("carcass", "side_panel", "top_panel", "crown_trim", "base_panel", "plinth", "back_panel", "shelf", "divider", "door", "sliding_door",
         "drawer_front", "fixed_panel", "door_frame", "mirror", "glass", "moulding", "handle", "knob", "leg", "rail", "hanging_rail", "track",
         "led_strip", "bracket", "decorative_strip", "headboard", "footboard", "tabletop", "seat", "backrest", "armrest", "cushion", "other")
GEOMETRIES = ("panel", "frame", "pane", "moulding", "trim", "turned", "profile", "organic", "cylinder", "curved")
ACCESSORY_TYPES = ("hanging_rail", "track", "led_strip", "bracket", "decorative_strip", "handle", "knob", "leg", "none")


def _unit(v: Any, default: float = 0.5) -> float:
    try:
        return min(max(float(v), 0.0), 1.0)
    except (TypeError, ValueError):
        return default


def _box01(v: Any) -> list[float] | None:
    """x0, y0, x1, y1 (0..1, ordered), None when malformed or degenerate."""
    try:
        x0, y0, x1, y1 = (min(max(float(n), 0.0), 1.0) for n in v)
    except (TypeError, ValueError):
        return None
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    return [x0, y0, x1, y1] if x1 - x0 > 0.005 and y1 - y0 > 0.005 else None


def _points(v: Any, most: int = 64) -> list[list[float]]:
    """[u, v] points on a part's front face (0..1, origin top left), at most `most`; malformed points dropped."""
    out = []
    for p in v or []:
        try:
            out.append([min(max(float(p[0]), 0.0), 1.0), min(max(float(p[1]), 0.0), 1.0)])
        except (TypeError, ValueError, IndexError):
            continue
    return out[:most]


class Decoration(BaseModel):
    """One decorative feature on a part's front face, as geometry: a line, polyline, polygon, curve or arc through
    `points` (fractions of that face, origin top left). type: groove (cut in), channel (a wide groove), raised (a strip
    standing proud), inlay (a flush strip or region of another material), printed (a pattern on the surface only)."""
    type: Literal["groove", "channel", "raised", "inlay", "printed"] = "groove"
    shape: Literal["line", "polyline", "polygon", "curve", "arc"] = "line"
    points: list[list[float]]
    closed: bool = False
    widthMm: float | None = Field(default=None, gt=0, le=80)
    depthMm: float | None = Field(default=None, gt=0, le=20)
    profile: Literal["v", "u", "square", "round", "flat"] = "square"
    color: str | None = None
    materialClass: str | None = None
    confidence: float = 0.5
    evidence: Literal["visible", "inferred"] = "visible"

    @field_validator("points", mode="before")
    @classmethod
    def _pts(cls, v: Any) -> list[list[float]]:
        pts = _points(v)
        if len(pts) < 2:
            raise ValueError("a decoration needs at least two points")
        return pts

    @field_validator("widthMm", "depthMm", mode="before")
    @classmethod
    def _mm(cls, v: Any) -> float | None:
        try:
            return None if v in (None, "", 0) else float(v)
        except (TypeError, ValueError):
            return None

    @field_validator("confidence", mode="before")
    @classmethod
    def _c(cls, v: Any) -> float:
        return _unit(v)

    @field_validator("color", mode="before")
    @classmethod
    def _col(cls, v: Any) -> str | None:
        m = re.fullmatch(r"#?([0-9a-fA-F]{6})", str(v or "").strip())
        return f"#{m.group(1).upper()}" if m else None


class MaterialRegion(BaseModel):
    """An area of a part's front face in a different finish (a two-tone door): its outline (fractions of the face)."""
    polygon: list[list[float]]
    color: str | None = None
    materialClass: str | None = None
    finish: str = ""
    confidence: float = 0.5

    @field_validator("polygon", mode="before")
    @classmethod
    def _poly(cls, v: Any) -> list[list[float]]:
        pts = _points(v, 32)
        if len(pts) < 3:
            raise ValueError("a region needs at least three points")
        return pts

    @field_validator("color", mode="before")
    @classmethod
    def _col(cls, v: Any) -> str | None:
        m = re.fullmatch(r"#?([0-9a-fA-F]{6})", str(v or "").strip())
        return f"#{m.group(1).upper()}" if m else None

    @field_validator("confidence", mode="before")
    @classmethod
    def _c(cls, v: Any) -> float:
        return _unit(v)


def _quad(v: Any) -> list[list[float]] | None:
    """Four [x, y] corners (image fractions, 0..1), top-left, top-right, bottom-right, bottom-left; None if unusable."""
    try:
        pts = [[min(max(float(p[0]), 0.0), 1.0), min(max(float(p[1]), 0.0), 1.0)] for p in v]
    except (TypeError, ValueError, IndexError):
        return None
    if len(pts) != 4:
        return None
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return pts if max(xs) - min(xs) > 0.003 and max(ys) - min(ys) > 0.003 else None


class Moulding(BaseModel):
    """A rectangular moulding (a frame of trim) on a part's front face: its outer rectangle as fractions of that face
    (0..1, origin top left), its profile, and its border width as a share of the face's shorter side."""
    rect: list[float]
    profile: Literal["raised", "recessed"] = "raised"
    border: float = Field(default=0.04, gt=0, le=0.3)

    @field_validator("rect", mode="before")
    @classmethod
    def _rect(cls, v: Any) -> list[float]:
        x0, y0, x1, y1 = (min(max(float(n), 0.0), 1.0) for n in v)
        return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]

    @field_validator("border", mode="before")
    @classmethod
    def _border(cls, v: Any) -> float:
        try:
            return min(max(float(v), 0.005), 0.3)
        except (TypeError, ValueError):
            return 0.04


class Component(BaseModel):
    id: str
    name: str = Field(min_length=1, max_length=60)
    nameAr: str = Field(default="", max_length=60)
    shape: str = ""
    position: str = ""
    box: list[float] | None = None  # x0, y0, x1, y1 in the object's own box in the photo, 0..1, origin top left
    dimensions: Dimensions | None = None
    color: str | None = None  # #RRGGBB
    material: str = ""
    texture: str = ""
    role: Literal["structural", "functional", "decorative"] = "structural"
    visibility: Literal["visible", "partial", "inferred"] = "visible"
    # The shared material specification (services/material_spec.py): one class per part, read from the photo.
    materialClass: str = "other"
    finish: str = ""
    confidence: float = Field(default=0.5, ge=0, le=1)
    separateMesh: bool = True
    # How its shape can be built (services/hybrid.py): a regular decoration is parametric geometry or the photo's own
    # texture; "complex" (organic carving, sculpted or upholstered form) cannot be built from boxes and is reported.
    decoration: Literal["none", "fluted", "grooved", "raised_panel", "recessed_panel", "arched", "carved", "upholstered", "other"] = "none"
    complexity: Literal["regular", "complex"] = "regular"
    # The assembly reading (services/assembly.py): what the part physically is, the logical assembly it belongs to (a
    # mirrored door holds its frame and its mirror), whether it is only that logical grouping (never a solid of its
    # own), its geometry, the corners of its visible front face in the IMAGE, and the mouldings on that face.
    kind: str = "other"
    assembly: str | None = None
    logical: bool = False
    geometry: str = "panel"
    quad: list[list[float]] | None = None
    sideQuad: list[list[float]] | None = None
    # Hardware (spec v4): a handle's type as seen ("vertical_bar", "horizontal_bar", "knob", "recessed", "edge_pull");
    # a door's opening hardware ("handle", "push", "handleless"). Hints only: sizes are measured in the photo.
    hardwareType: str | None = None
    opening: str | None = None
    mouldings: list[Moulding] = []
    relations: list[Relation] = []
    motion: Motion = Motion()
    # The hierarchical reading (spec v6): the compartment a part belongs to, what an accessory is, the boards a
    # divider / shelf ends on ([start, end]: left / bottom first), a sliding door's track (0 the front one), its
    # decorations as geometry, areas of another finish on its face, and an LED's light colour.
    compartment: str | None = None
    accessoryType: str | None = None
    endsAt: list[str | None] = []
    track: int | None = None
    decorations: list[Decoration] = []
    materialRegions: list[MaterialRegion] = []
    lightColor: str | None = None

    @field_validator("motion", mode="before")
    @classmethod
    def _motion(cls, v: Any) -> Any:
        return v if isinstance(v, dict) else {}

    @field_validator("visibility", mode="before")
    @classmethod
    def _visibility(cls, v: Any) -> str:
        v = str(v or "visible").lower()
        return {"occluded": "partial", "hidden": "inferred"}.get(v, v) if v in ("visible", "partial", "inferred", "occluded", "hidden") else "visible"

    @field_validator("compartment", mode="before")
    @classmethod
    def _compartment(cls, v: Any) -> str | None:
        v = re.sub(r"[^a-z0-9_.]+", "_", str(v or "").lower()).strip("_")[:40]
        return v or None

    @field_validator("accessoryType", mode="before")
    @classmethod
    def _accessory(cls, v: Any) -> str | None:
        v = str(v or "").strip().lower().replace(" ", "_")
        return v if v in ACCESSORY_TYPES and v != "none" else None

    @field_validator("endsAt", mode="before")
    @classmethod
    def _ends(cls, v: Any) -> list[str | None]:
        out = [re.sub(r"[^a-z0-9]+", "_", str(x).lower()).strip("_")[:40] or None if x not in (None, "", "none") else None for x in (v or [])[:2]]
        return out if any(out) else []

    @field_validator("track", mode="before")
    @classmethod
    def _track(cls, v: Any) -> int | None:
        if v in ("front",):
            return 0
        if v in ("back", "rear"):
            return 1
        try:
            return int(v) if v is not None and 0 <= int(v) <= 3 else None
        except (TypeError, ValueError):
            return None

    @field_validator("decorations", mode="before")
    @classmethod
    def _decorations(cls, v: Any) -> list[Any]:
        out = []
        for d in v or []:
            try:
                out.append(Decoration.model_validate(d))
            except (ValueError, TypeError):
                continue
        return out[:24]

    @field_validator("materialRegions", mode="before")
    @classmethod
    def _regions(cls, v: Any) -> list[Any]:
        out = []
        for r in v or []:
            try:
                out.append(MaterialRegion.model_validate(r))
            except (ValueError, TypeError):
                continue
        return out[:8]

    @field_validator("lightColor", mode="before")
    @classmethod
    def _light(cls, v: Any) -> str | None:
        m = re.fullmatch(r"#?([0-9a-fA-F]{6})", str(v or "").strip())
        return f"#{m.group(1).upper()}" if m else None

    @field_validator("kind", mode="before")
    @classmethod
    def _kind(cls, v: Any) -> str:
        v = str(v or "").strip().lower().replace(" ", "_")
        return v if v in KINDS else "other"

    @field_validator("geometry", mode="before")
    @classmethod
    def _geometry(cls, v: Any) -> str:
        v = str(v or "").strip().lower()
        return v if v in GEOMETRIES else "panel"

    @field_validator("quad", "sideQuad", mode="before")
    @classmethod
    def _quads(cls, v: Any) -> list[list[float]] | None:
        return _quad(v) if v else None

    @field_validator("mouldings", mode="before")
    @classmethod
    def _mouldings(cls, v: Any) -> list[Any]:
        out = []
        for m in v or []:
            try:
                out.append(Moulding.model_validate(m))
            except (ValueError, TypeError):
                continue
        return out[:12]

    @field_validator("assembly", mode="before")
    @classmethod
    def _assembly(cls, v: Any) -> str | None:
        v = re.sub(r"[^a-z0-9]+", "_", str(v or "").lower()).strip("_")[:40]
        return v or None

    @field_validator("materialClass", mode="before")
    @classmethod
    def _class(cls, v: Any) -> str:
        from app.services.material_spec import CLASSES

        v = str(v or "").strip().lower().replace(" ", "_").replace("-", "_")
        return v if v in CLASSES else "other"

    @field_validator("confidence", mode="before")
    @classmethod
    def _confidence(cls, v: Any) -> float:
        try:
            return min(max(float(v), 0.0), 1.0)
        except (TypeError, ValueError):
            return 0.5

    @field_validator("id", mode="before")
    @classmethod
    def _id(cls, v: Any) -> str:
        return re.sub(r"[^a-z0-9]+", "_", str(v or "").lower()).strip("_")[:40] or "part"

    @field_validator("color", mode="before")
    @classmethod
    def _color(cls, v: Any) -> str | None:
        m = re.fullmatch(r"#?([0-9a-fA-F]{6})", str(v or "").strip())
        return f"#{m.group(1).upper()}" if m else None

    @field_validator("box", mode="before")
    @classmethod
    def _box(cls, v: Any) -> list[float] | None:
        return _box01(v)


class Exclusion(BaseModel):
    """A photographed region that is NOT furniture material: a reflection in a mirror or glass, a cast shadow, the
    background, an object standing in front. Never sampled for colours or textures."""
    kind: Literal["reflection", "shadow", "background", "object", "highlight"] = "background"
    quad: list[list[float]]

    @field_validator("quad", mode="before")
    @classmethod
    def _q(cls, v: Any) -> list[list[float]]:
        q = _quad(v)
        if q is None:
            raise ValueError("not a quadrilateral")
        return q


_MEASURE = {"type": "object", "properties": {
    "type": {"type": "string"},
    "height": {"type": "number", "description": "As a fraction of the front face's height (0 when none)"},
    "confidence": {"type": "number", "description": "0..1"},
    "evidence": {"type": "string", "description": "What in the photo shows it"}}, "required": ["type", "confidence"]}

DESIGN_SCHEMA = {
    "type": "object",
    "description": "The visible design's proportions, measured on the perspective-corrected FRONT face (fractions of its width / height)",
    "properties": {
        "topTrim": {**_MEASURE, "properties": {**_MEASURE["properties"], "type": {"type": "string", "enum": ["none", "thin_edge", "crown", "overhang", "header_panel", "recessed"]}}},
        "base": {**_MEASURE, "properties": {**_MEASURE["properties"], "type": {"type": "string", "enum": ["none", "thin_edge", "recessed_plinth", "decorative_base", "platform", "legs"]}}},
        "doors": {"type": "object", "properties": {
            "fullHeight": {"type": "boolean", "description": "The doors run from the base to the top edge with no band above them"},
            "mounting": {"type": "string", "enum": ["overlay", "inset", "unknown"]},
            "gap": {"type": "number", "description": "The gap between neighbouring doors, a fraction of the front's width"},
            "confidence": {"type": "number"}}, "required": ["fullHeight", "confidence"]},
        "frameBorder": {"type": "object", "properties": {
            "type": {"type": "string", "enum": ["none", "frameless", "thin", "wide"]},
            "width": {"type": "number", "description": "A mirror / glass door's frame border, a fraction of the door's width"},
            "confidence": {"type": "number"}}, "required": ["type", "confidence"]},
    },
}


class Compartment(BaseModel):
    """One space of the piece as the photo shows it: a section (between full-height partitions) or a compartment
    inside one, nested by `parent`. Its box (fractions of the object's box), the components bounding it, what it
    holds, whether a front closes it, and whether its boundaries are seen or inferred."""
    id: str
    parent: str | None = None
    box: list[float] | None = None
    kind: Literal["section", "hanging", "shelving", "drawers", "open", "closed", "cubby", "mixed", "other"] = "other"
    boundaries: dict[str, str | None] = {}
    contents: list[str] = []
    coveredBy: list[str] = []
    evidence: Literal["visible", "partial", "inferred"] = "visible"
    confidence: float = 0.5

    @field_validator("id", "parent", mode="before")
    @classmethod
    def _ids(cls, v: Any) -> str | None:
        v = re.sub(r"[^a-z0-9_.]+", "_", str(v or "").lower()).strip("_")[:40]
        return v or None

    @field_validator("box", mode="before")
    @classmethod
    def _box(cls, v: Any) -> list[float] | None:
        return _box01(v) if v else None

    @field_validator("kind", mode="before")
    @classmethod
    def _kind(cls, v: Any) -> str:
        v = str(v or "other").lower()
        return v if v in ("section", "hanging", "shelving", "drawers", "open", "closed", "cubby", "mixed") else "other"

    @field_validator("evidence", mode="before")
    @classmethod
    def _evidence(cls, v: Any) -> str:
        v = str(v or "visible").lower()
        return v if v in ("visible", "partial", "inferred") else "visible"

    @field_validator("boundaries", mode="before")
    @classmethod
    def _bounds(cls, v: Any) -> dict[str, str | None]:
        return {k: (str(x) if x else None) for k, x in (v or {}).items() if k in ("left", "right", "top", "bottom")} if isinstance(v, dict) else {}

    @field_validator("confidence", mode="before")
    @classmethod
    def _c(cls, v: Any) -> float:
        return _unit(v)


class HiddenRegion(BaseModel):
    """A part of the piece the photo cannot show (behind a closed door): recorded, never filled with an invented layout."""
    box: list[float] | None = None
    coveredBy: str | None = None
    reason: str = ""

    @field_validator("box", mode="before")
    @classmethod
    def _box(cls, v: Any) -> list[float] | None:
        return _box01(v) if v else None


class Layout(BaseModel):
    version: int = LAYOUT_VERSION
    compartments: list[Compartment] = []
    hiddenRegions: list[HiddenRegion] = []

    @field_validator("compartments", "hiddenRegions", mode="before")
    @classmethod
    def _items(cls, v: Any, info) -> list[Any]:
        model = Compartment if info.field_name == "compartments" else HiddenRegion
        out = []
        for x in v or []:
            try:
                out.append(model.model_validate(x))
            except (ValueError, TypeError):
                continue
        return out[:60]


class MeshAnalysis(BaseModel):
    objectType: str = Field(min_length=1, max_length=80)
    # The object's whole front face in the image (four corners, image fractions) and the camera's side angle in
    # degrees (+ when the object's right side shows): the perspective the assembly corrects for.
    frontQuad: list[list[float]] | None = None
    viewYaw: float = 0.0
    exclusions: list[Exclusion] = []
    # The visible design's measured proportions (spec v5): the top trim / crown, the base / plinth, full-height doors,
    # mirror frame borders. Evidence for the assembly before any construction default (see DESIGN_SCHEMA).
    design: dict[str, Any] = {}
    summary: str = ""
    components: list[Component] = Field(min_length=1)
    movable: bool = False  # the object has parts a person opens, slides or folds
    bodyId: str = ""  # the main structural body (the stationary part everything is attached to)
    interior: Interior = Interior()
    layout: Layout = Layout()
    truncated: int = 0  # components beyond MAX_COMPONENTS the reading listed (reported, not built)

    @field_validator("layout", mode="before")
    @classmethod
    def _layout(cls, v: Any) -> Any:
        return v if isinstance(v, dict) else {}

    @field_validator("frontQuad", mode="before")
    @classmethod
    def _front(cls, v: Any) -> list[list[float]] | None:
        return _quad(v) if v else None

    @field_validator("design", mode="before")
    @classmethod
    def _design(cls, v: Any) -> dict[str, Any]:
        return {k: e for k, e in v.items() if k in DESIGN_SCHEMA["properties"] and isinstance(e, dict)} if isinstance(v, dict) else {}

    @field_validator("viewYaw", mode="before")
    @classmethod
    def _yaw(cls, v: Any) -> float:
        try:
            return min(max(float(v), -80.0), 80.0)
        except (TypeError, ValueError):
            return 0.0

    @field_validator("exclusions", mode="before")
    @classmethod
    def _exclusions(cls, v: Any) -> list[Any]:
        out = []
        for e in v or []:
            try:
                out.append(Exclusion.model_validate(e))
            except (ValueError, TypeError):
                continue
        return out[:20]

    @field_validator("interior", mode="before")
    @classmethod
    def _interior(cls, v: Any) -> Any:
        if not isinstance(v, dict):
            return {}
        v = {**v, "items": [i for i in (v.get("items") or []) if isinstance(i, dict) and i.get("kind") in ("shelf", "rail", "divider", "drawer_box")]}
        return v


from app.services.material_spec import CLASSES as MATERIAL_CLASSES  # noqa: E402

DECORATION_SCHEMA = {"type": "object", "properties": {
    "type": {"type": "string", "enum": ["groove", "channel", "raised", "inlay", "printed"], "description": "groove / channel: cut into the face; raised: a strip standing proud; inlay: flush, another material; printed: surface pattern only"},
    "shape": {"type": "string", "enum": ["line", "polyline", "polygon", "curve", "arc"]},
    "points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}},
               "description": "[u, v] points ON THIS PART'S FRONT FACE (0..1 of its width and height, origin its top-left corner): a line's two ends, a polyline's / polygon's corners in order, points along a curve, an arc's start, middle and end"},
    "closed": {"type": "boolean"},
    "widthMm": {"type": ["number", "null"], "description": "Estimated width of the groove or strip in millimetres"},
    "depthMm": {"type": ["number", "null"], "description": "Estimated depth (grooves) or height (raised strips) in millimetres"},
    "profile": {"type": "string", "enum": ["v", "u", "square", "round", "flat"]},
    "color": {"type": ["string", "null"], "description": "Inlays, raised strips of another material, printed patterns: #RRGGBB"},
    "materialClass": {"type": ["string", "null"]},
    "confidence": {"type": "number"},
    "evidence": {"type": "string", "enum": ["visible", "inferred"]}},
    "required": ["type", "shape", "points", "confidence"]}

LAYOUT_SCHEMA = {"type": "object", "description": "The piece's spaces as a hierarchy, outside in", "properties": {
    "compartments": {"type": "array", "items": {"type": "object", "properties": {
        "id": {"type": "string", "description": "Stable path-like id: section_1, section_1.top, section_1.c2…"},
        "parent": {"type": ["string", "null"], "description": "The enclosing section / compartment's id; null for a top-level section"},
        "box": {"type": ["array", "null"], "items": {"type": "number"}, "description": "x0, y0, x1, y1 as fractions of the whole object's box"},
        "kind": {"type": "string", "enum": ["section", "hanging", "shelving", "drawers", "open", "closed", "cubby", "mixed", "other"]},
        "boundaries": {"type": "object", "properties": {k: {"type": ["string", "null"]} for k in ("left", "right", "top", "bottom")},
                       "description": "The component ids bounding it on each side"},
        "contents": {"type": "array", "items": {"type": "string"}, "description": "Component ids inside it (drawers, rails, lights)"},
        "coveredBy": {"type": "array", "items": {"type": "string"}, "description": "The doors in front of it when they are shut"},
        "evidence": {"type": "string", "enum": ["visible", "partial", "inferred"]},
        "confidence": {"type": "number"}}, "required": ["id", "parent", "box", "kind", "evidence", "confidence"]}},
    "hiddenRegions": {"type": "array", "items": {"type": "object", "properties": {
        "box": {"type": ["array", "null"], "items": {"type": "number"}}, "coveredBy": {"type": ["string", "null"]}, "reason": {"type": "string"}},
        "required": ["box", "reason"]}, "description": "Parts of the inside the photo cannot show (behind a shut door): never invent their layout"}},
    "required": ["compartments", "hiddenRegions"]}

_COMPONENT_SCHEMA = {
    "type": "object",
    "properties": {
        "id": {"type": "string", "description": "snake_case, unique: body, door_left, drawer_1, leg_front_left"},
        "name": {"type": "string", "description": "English name, e.g. 'Left door'"},
        "nameAr": {"type": "string", "description": "The same name in Arabic, e.g. 'الباب الأيسر'"},
        "shape": {"type": "string"},
        "position": {"type": "string", "description": "Where it sits on the object: 'front left', 'main structure'"},
        "box": {"type": ["array", "null"], "items": {"type": "number"}, "description": "x0, y0, x1, y1 as fractions of the WHOLE OBJECT's box in the photo (0..1, origin top left); null if not visible"},
        "dimensions": {
            "type": ["object", "null"],
            "properties": {"width": {"type": ["number", "null"]}, "height": {"type": ["number", "null"]}, "depth": {"type": ["number", "null"]}},
            "description": "Approximate size as fractions (0..1] of the whole object's width, height, depth",
        },
        "color": {"type": ["string", "null"], "description": "#RRGGBB as seen in the photo"},
        "material": {"type": "string"},
        "texture": {"type": "string", "description": "Surface finish or pattern: matte, wood grain, woven fabric…"},
        "role": {"type": "string", "enum": ["structural", "functional", "decorative"]},
        "materialClass": {"type": "string", "enum": list(MATERIAL_CLASSES), "description": "The part's material family as seen"},
        "finish": {"type": "string", "description": "matte, satin, gloss, lacquer, brushed, polished, woven, tufted…"},
        "confidence": {"type": "number", "description": "0..1: how sure you are of this part (its presence, box and size)"},
        "visibility": {"type": "string", "enum": ["visible", "inferred"]},
        "separateMesh": {"type": "boolean", "description": "true for a physical part a person could recolour or move on its own"},
        "kind": {"type": "string", "enum": list(KINDS), "description": "What the part physically is"},
        "assembly": {"type": ["string", "null"], "description": "The id of the logical assembly it belongs to (a mirror and its frame belong to their door)"},
        "logical": {"type": "boolean", "description": "true for a grouping only (a mirrored door made of a frame and a mirror): never a solid of its own"},
        "geometry": {"type": "string", "enum": list(GEOMETRIES), "description": "panel (flat board), frame (a border around an opening), pane (glass / mirror), moulding, trim, turned, profile, organic"},
        "quad": {"type": ["array", "null"], "items": {"type": "array", "items": {"type": "number"}},
                 "description": "Its visible FRONT face's four corners in the IMAGE (fractions of the image, origin top left): top-left, top-right, bottom-right, bottom-left; null if its front is not visible"},
        "sideQuad": {"type": ["array", "null"], "items": {"type": "array", "items": {"type": "number"}}, "description": "A side panel's visible outer face, the same way; null otherwise"},
        "hardwareType": {"type": "string", "enum": ["vertical_bar", "horizontal_bar", "knob", "recessed", "edge_pull", "none"],
                         "description": "Handles and knobs only: the hardware's type as seen; none otherwise"},
        "opening": {"type": "string", "enum": ["handle", "push", "handleless", "none"],
                    "description": "Doors and drawers only: how it is opened (a visible handle, push-to-open, a handleless edge); none otherwise"},
        "mouldings": {"type": "array", "items": {"type": "object", "properties": {
            "rect": {"type": "array", "items": {"type": "number"}, "description": "outer rectangle as fractions of THIS part's front face, x0 y0 x1 y1"},
            "profile": {"type": "string", "enum": ["raised", "recessed"]},
            "border": {"type": "number", "description": "the moulding's width as a share of the face's shorter side (~0.03)"}},
            "required": ["rect", "profile", "border"]}, "description": "Every rectangular moulding on its front face, one entry each"},
        "decoration": {"type": "string", "enum": ["none", "fluted", "grooved", "raised_panel", "recessed_panel", "arched", "carved", "upholstered", "other"]},
        "complexity": {"type": "string", "enum": ["regular", "complex"]},
        "motion": {
            "type": "object",
            "properties": {
                "type": {"type": "string", "enum": ["none", "rotate", "slide", "fold", "lift", "extend", "retract"]},
                "hinge": {"type": "string", "enum": ["none", "left", "right", "top", "bottom", "back", "front"], "description": "The edge of this part it turns about"},
                "direction": {"type": "string", "enum": ["none", "front", "back", "left", "right", "up", "down"], "description": "Where it slides"},
                "limit": {"type": ["number", "null"], "description": "Turning parts: the opening angle in degrees (a door ~100, a fold-down flap ~90)"},
                "travel": {"type": ["number", "null"], "description": "Sliding parts: how far, as a fraction of the whole object's size in that direction (a drawer ~0.6)"},
                "revealsInterior": {"type": "boolean"},
                "confidence": {"type": "number", "description": "0..1: how sure you are it moves this way"},
                "reason": {"type": "string", "description": "What in the photo shows it (hinges, a handle, a gap…)"},
            },
            "required": ["type", "confidence"],
        },
        "relations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": list(Relation.model_fields["type"].annotation.__args__)},
                    "target": {"type": "string", "description": "another component's id"},
                },
                "required": ["type", "target"],
            },
        },
        "compartment": {"type": ["string", "null"], "description": "The id of the layout compartment this part is in (drawers, rails, shelves, lights)"},
        "accessoryType": {"type": "string", "enum": list(ACCESSORY_TYPES), "description": "Accessories only: hanging_rail, track (a sliding door's), led_strip, bracket, decorative_strip…"},
        "endsAt": {"type": "array", "items": {"type": ["string", "null"]},
                   "description": "Dividers and shelves: the ids of the boards its two ends meet, [bottom, top] for a divider, [left, right] for a shelf (a side, the base, the top, a shelf, a divider); null for an end you cannot see"},
        "track": {"type": ["integer", "null"], "description": "Sliding doors: the track it runs on, 0 = the front one, 1 = behind it"},
        "lightColor": {"type": ["string", "null"], "description": "LED strips: the light's colour as #RRGGBB"},
        "decorations": {"type": "array", "items": DECORATION_SCHEMA,
                        "description": "Every decorative line, groove, strip, inlay or pattern on its front face, as geometry in that face's own coordinates"},
        "materialRegions": {"type": "array", "items": {"type": "object", "properties": {
            "polygon": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "[u, v] corners on this part's front face (0..1, origin top left)"},
            "color": {"type": ["string", "null"]}, "materialClass": {"type": ["string", "null"]}, "finish": {"type": "string"}, "confidence": {"type": "number"}},
            "required": ["polygon", "confidence"]}, "description": "Areas of this face in a DIFFERENT finish from the rest (two-tone panels)"},
    },
    "required": ["id", "name", "nameAr", "shape", "position", "box", "dimensions", "color", "material", "materialClass", "finish", "texture", "role", "visibility", "separateMesh", "relations", "motion", "confidence"],
}

SCHEMA = {
    "type": "object",
    "properties": {
        "objectType": {"type": "string"},
        "summary": {"type": "string", "description": "One sentence: the overall structure"},
        "components": {"type": "array", "items": _COMPONENT_SCHEMA},
        "movable": {"type": "boolean", "description": "Does this object have parts a person opens, slides, folds or lifts?"},
        "bodyId": {"type": "string", "description": "The id of the main structural body (stationary; the others attach to it)"},
        "frontQuad": {"type": ["array", "null"], "items": {"type": "array", "items": {"type": "number"}},
                      "description": "The whole object's FRONT face corners in the image (fractions): top-left, top-right, bottom-right, bottom-left"},
        "viewYaw": {"type": "number", "description": "Camera angle in degrees: 0 straight on, positive when the object's right side is visible"},
        "design": DESIGN_SCHEMA,
        "layout": LAYOUT_SCHEMA,
        "exclusions": {"type": "array", "items": {"type": "object", "properties": {
            "kind": {"type": "string", "enum": ["reflection", "shadow", "background", "object", "highlight"]},
            "quad": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}}}, "required": ["kind", "quad"]},
            "description": "Regions on the furniture that are NOT its material: reflections in mirrors or glass, cast shadows, objects in front"},
        "interior": {
            "type": "object",
            "properties": {
                "hasInterior": {"type": "boolean", "description": "A storage piece with a hidden inside (wardrobe, cabinet, chest…)"},
                "confidence": {"type": "number"},
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "kind": {"type": "string", "enum": ["shelf", "rail", "divider", "drawer_box"]},
                            "count": {"type": "integer"},
                            "behind": {"type": "array", "items": {"type": "string"}, "description": "ids of the doors it sits behind; empty for the whole inside"},
                        },
                        "required": ["kind", "count", "behind"],
                    },
                },
            },
            "required": ["hasInterior", "confidence", "items"],
        },
    },
    "required": ["objectType", "summary", "components", "movable", "bodyId", "interior"],
}

PROMPT = """You are preparing a photo of a {what} for 3D reconstruction. List the meaningful PHYSICAL components the 3D
model should have as separate meshes (doors, drawers, shelves, legs, handles, cushions, frame, top, back… whatever
this object really has), plus the main body.

Rules:
- Describe only what this photo shows. A part you cannot see but that must exist (a hidden back panel, a fourth
  leg) is "inferred". Never add a component that is neither visible nor structurally certain.
- One entry per physical part: two doors are door_left and door_right, not "doors". Do not list surface details
  (grain, stitching, shadows) as components; mark ornaments as role "decorative".
- box: the part's rectangle in the photo as fractions of the whole object's own box (not of the image).
- color: the part's real colour in the photo as #RRGGBB (ignore highlights and shadows).
- relations: how parts connect (door_left attached_to body, shelf_1 inside body, drawer_1 below shelf_2…).
- motion: only for parts that really move in use (hinged doors, drawers, sliding doors, fold-down flaps, lids,
  recliner backs…). Everything else, and every part of an object that stays static (a table, a shelf, a framed
  picture), is type "none". Never invent a movable part; give a low confidence when the photo does not show how
  it moves (no hinges or handle visible). Doors: hinge on the side away from the handle; two doors meeting in the
  middle hinge on their outer sides. Do not give every door the same hinge unless the photo shows it.
- hardware: list every visible handle or knob as its own component (kind handle / knob) with its quad around just
  the hardware, hardwareType, and assembly = the door or drawer it is on. A door with no visible handle: opening
  "handleless" or "push"; never invent a handle.
- design: measure what the photo shows on the straightened front. topTrim: "crown" only for a real decorative band
  or cornice across the top front; a plain top edge is "thin_edge" (the top surface seen from above is NOT a crown).
  base: the bottom band (plinth, legs…) and its height. doors.fullHeight: the doors run from the base to the top
  edge. frameBorder: a mirror or glass door's frame width ("frameless" when the mirror reaches the door's edge).
- revealsInterior: true only when opening it shows a hollow inside (a cupboard, a drawer), not a decorative panel.
- interior: only for storage pieces whose inside is hidden. List simple, typical items (shelves, a hanging rail,
  dividers, drawer boxes) with a count, and only what such a piece usually has; hasInterior false otherwise.
- At most {limit} components; the most important first (the main body first).
{hint}"""


async def analyze(ask: Ask, what: str, hint: str = "") -> MeshAnalysis | None:
    """The photo's components (validated; ids unique, relations only between listed parts). None when the vision
    model gave nothing usable: generation then runs as before, and the model's notes say it was not analysed."""
    prompt = PROMPT.format(what=what, limit=MAX_COMPONENTS, hint=f"\nThe vendor says: {hint}" if hint else "")
    try:
        text = await ask(prompt, SCHEMA)
    except Exception as exc:  # noqa: BLE001 - the analysis guides generation; it never blocks it
        logger.warning("Mesh analysis failed: %s", str(exc)[:200])
        return None
    return parse(text)


def parse(text: str | None) -> MeshAnalysis | None:
    if not text:
        return None
    try:
        raw = json.loads(text)
        listed = [c for c in (raw.get("components") or []) if isinstance(c, dict) and str(c.get("name") or "").strip()]
        raw["components"], raw["truncated"] = listed[:MAX_COMPONENTS], max(len(listed) - MAX_COMPONENTS, 0)
        if raw["truncated"]:
            logger.warning("Mesh analysis listed %d components; the first %d are used", len(listed), MAX_COMPONENTS)
        analysis = MeshAnalysis.model_validate(raw)
    except (ValueError, TypeError, AttributeError, ValidationError) as exc:
        logger.warning("Mesh analysis returned invalid JSON: %s", str(exc)[:300])
        return None
    seen: dict[str, int] = {}
    for c in analysis.components:
        seen[c.id] = seen.get(c.id, 0) + 1
        if seen[c.id] > 1:
            c.id = f"{c.id}_{seen[c.id]}"
    ids = {c.id for c in analysis.components}
    for c in analysis.components:
        c.relations = [r for r in c.relations if r.target in ids and r.target != c.id]
        c.endsAt = [x if x in ids and x != c.id else None for x in c.endsAt] if c.endsAt else []
    for comp in analysis.layout.compartments:
        comp.contents = [x for x in comp.contents if x in ids]
        comp.coveredBy = [x for x in comp.coveredBy if x in ids]
    return analysis


# ---- what Meshy gets ----


def _part_text(c: Component) -> str:
    look = " ".join(x for x in (c.color or "", c.material, c.texture) if x).strip()
    return f"{c.name.lower()} ({c.shape or 'part'}, {c.position or 'on the object'}{f', {look}' if look else ''})"


def meshy_prompt(a: MeshAnalysis) -> str:
    """The whole generation prompt, written from the analysis (stored with the model; split by `conditioning`)."""
    separate = [c for c in a.components if c.separateMesh]
    relations = [f"{c.name.lower()} {r.type.replace('_', ' ')} {next(x.name.lower() for x in a.components if x.id == r.target)}" for c in a.components for r in c.relations]
    return " ".join(
        x
        for x in (
            f"Generate a realistic modular 3D {a.objectType}.",
            a.summary,
            f"Components: {'; '.join(_part_text(c) for c in a.components)}." if a.components else "",
            f"Model these as independent meshes: {', '.join(c.name.lower() for c in separate)}." if separate else "",
            f"Layout: {'; '.join(relations)}." if relations else "",
            "Preserve the reference image's proportions, component layout, colors, and materials. "
            "Keep flat panels flat and edges straight. Avoid warped geometry, invented parts, and arbitrary mesh fragmentation.",
        )
        if x
    )


def _fit(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = text[:limit]
    return cut[: cut.rfind(".") + 1] or cut[: cut.rfind(" ")] or cut  # whole sentences (else words) only


def texture_prompt(a: MeshAnalysis, base: str) -> str:
    """Image to 3D `texture_prompt`: the carpenter request stays first, then each part's colour and material, then
    the base brief. Only the text after the carpenter request is cut to Meshy's 800 characters."""
    from app.services.generation_prompt import split_carpenter_lead, _fit_keeping_lead

    lead, rest = split_carpenter_lead(base)
    looks = [f"{c.name.lower()}: {' '.join(x for x in (c.color or '', c.material, c.texture) if x)}" for c in a.components if c.color or c.material or c.texture]
    parts = f"Photorealistic {a.objectType}. Component colors and materials: {'; '.join(looks)}." if looks else ""
    return _fit_keeping_lead(lead, " ".join(x for x in (parts, rest) if x), TEXTURE_PROMPT_MAX)


_POSITION_WORDS = (r"\b(left|right|top|bottom|upper|lower|front|back|rear|middle|centre|center|inner|outer|highest|lowest|"
                   r"first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|\d+)\b")


def _kind(name: str) -> str:
    """"Second upper cupboard door" and "Left door 2" are both a cupboard door / door: one Auto Split name per kind."""
    return " ".join(re.sub(_POSITION_WORDS, " ", name.lower()).replace("-", " ").split()) or name.lower()


def split_parts(a: MeshAnalysis) -> list[str]:
    """The genuine physical components to cut the visual model into: visible (an inferred back panel is not on the
    surface to cut), separate, structural or functional parts (no ornaments), largest first. Same-kind parts share a
    name when there are more than Auto Split's ten ("doors"), handles last: they are the smallest."""
    real = [c for c in a.components if c.separateMesh and c.visibility == "visible" and c.role != "decorative"]
    area = lambda c: (c.box[2] - c.box[0]) * (c.box[3] - c.box[1]) if c.box else 0.0  # noqa: E731
    real.sort(key=lambda c: (bool(re.search(r"handle|knob|pull", c.name.lower())), -area(c)))
    names = [c.name.lower() for c in real]
    if len(names) > SPLIT_MAX_PARTS:
        groups: dict[str, list[str]] = {}
        for n in names:
            groups.setdefault(_kind(n), []).append(n)
        # A part alone of its kind keeps its own name ("top panel"); a kind of several is one plural name.
        names = [v[0] if len(v) == 1 else _plural(k) for k, v in groups.items()][:SPLIT_MAX_PARTS]
    return list(dict.fromkeys(names))


def _plural(name: str) -> str:
    head, _, last = name.rpartition(" ")
    if last.endswith("s"):
        return name
    last = last[:-1] + "ves" if last.endswith("f") else last[:-1] + "ies" if last.endswith("y") and last[-2:-1] not in "aeiou" else last + "s"
    return f"{head} {last}".strip()


def split_prompt(a: MeshAnalysis) -> str | None:
    """Auto Split `prompt` (mode by_parts): 1–10 part names, at most 600 characters; None under two parts."""
    names = split_parts(a)
    if len(names) < 2:
        return None
    return _fit(", ".join(names), SPLIT_PROMPT_MAX).rstrip(", ")


def conditioning(prompt: str, texture: str, split: str | None, split_on: bool, clean: str | None = None) -> dict[str, Any]:
    """Where the prompt went: sent to the parameters that act on it, the rest listed as not sendable (and why)."""
    return {
        "prompt": prompt,
        "sent": {
            **({"image_to_image.prompt": clean} if clean else {}),
            "image_to_3d.texture_prompt": texture,
            **({"auto_split.prompt": split} if split and split_on else {}),
        },
        "notSent": [
            "Geometry, proportions and layout: Meshy Image to 3D has no prompt for geometry (only texture_prompt); "
            f"the {'cleaned image' if clean else 'photo'} alone shapes the mesh. They are used to check and name the result instead.",
            *([] if split_on or not split else ["The part list: Auto Split is turned off (MESHY_AUTO_SPLIT)."]),
        ],
    }


# ---- the GLB against the analysis ----


def _iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _front_boxes(components: list[dict[str, Any]]) -> dict[str, list[float]]:
    """Each mesh's box seen from the front (glTF +Z, Meshy's front) in the whole model's box: x left→right, y top→down."""
    boxes = {c["id"]: c["box"] for c in components if c.get("box")}
    if not boxes:
        return {}
    lo = [min(b[0][i] for b in boxes.values()) for i in range(2)]
    hi = [max(b[1][i] for b in boxes.values()) for i in range(2)]
    w, h = max(hi[0] - lo[0], 1e-6), max(hi[1] - lo[1], 1e-6)
    return {k: [(b[0][0] - lo[0]) / w, (hi[1] - b[1][1]) / h, (b[1][0] - lo[0]) / w, (hi[1] - b[0][1]) / h] for k, b in boxes.items()}


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


# A panel's surface layer, by its own words: a door is often a mirror or glass pane in front of a wooden backing, both
# with the same outline seen from the front. The photo only shows the front layer.
_LAYERS = (("backing", r"\b(backing|back ?board|substrate)\b|ظهر"), ("mirror", r"\bmirror\b|مرآة|مراية"), ("glass", r"\b(glass|glazed|glazing|pane)\b|زجاج"))


def layer(text: str) -> str | None:
    """"backing", "mirror", "glass" or None: the surface layer a part's own name or material says it is."""
    t = _norm(text)
    return next((name for name, pattern in _LAYERS if re.search(pattern, t)), None)


def _fits(mesh: dict[str, Any], c: Component) -> bool:
    """A mesh that says which layer it is (its id or name in the file) only takes a photo component of that layer."""
    own = layer(f"{mesh.get('id') or ''} {mesh.get('name') or ''}")
    return own is None or own == (layer(f"{c.name} {c.material}") or ("mirror" if c.materialClass == "mirror" else "glass" if c.materialClass == "glass" else None))


def match(doc: dict[str, Any], analysis: MeshAnalysis | None) -> dict[str, Any]:
    """The component document with each mesh matched to the analysis component it is: by name when the file's
    mesh carries one (Auto Split names its parts after the prompt), else by where it sits (front boxes, one to one,
    best overlap first, at least MIN_IOU). Matched meshes take the component's English and Arabic names; nothing
    else changes (ids, geometry, UVs and materials stay as generated). `modularity` says how well it went."""
    if analysis is None:
        return doc
    meshes = doc.get("components") or []
    expected = [c for c in analysis.components if c.separateMesh]
    out = {**doc, "analysis": analysis.model_dump(mode="json")}
    if not doc.get("separated") or len(meshes) < 2:
        out["modularity"] = {"level": "none", "matched": [], "missing": [c.id for c in expected], "unmatchedMeshes": [m["id"] for m in meshes],
                             "note": "One fused mesh: the analysed components could not be found as separate parts."}
        return out

    pairs: dict[str, Component] = {}
    by_name = {_norm(c.name): c for c in analysis.components}
    for m in meshes:
        hit = by_name.get(_norm(re.sub(r"\s+\d+$", "", m.get("name") or "")))
        if hit and hit.id not in {p.id for p in pairs.values()}:
            pairs[m["id"]] = hit
    fronts = _front_boxes(meshes)
    # Equal outlines (a mirror and its backing): the front-most layer is what the photo shows, so it is matched first.
    front_z = {m["id"]: float(m["box"][1][2]) for m in meshes if m.get("box")}
    scored = sorted(
        ((_iou(fronts[m["id"]], c.box), m["id"], c) for m in meshes if m["id"] in fronts and m["id"] not in pairs for c in analysis.components if c.box and _fits(m, c)),
        key=lambda s: (-round(s[0], 3), -front_z.get(s[1], 0.0)),
    )
    taken = {c.id for c in pairs.values()}
    for score, mesh_id, c in scored:
        if score < MIN_IOU:
            break
        if mesh_id in pairs or c.id in taken:
            continue
        pairs[mesh_id] = c
        taken.add(c.id)

    components = []
    for m in meshes:
        c = pairs.get(m["id"])
        components.append({**m, "name": c.name, "nameAr": c.nameAr or None, "naming": "vision", "analysisId": c.id} if c else m)
    missing = [c.id for c in expected if c.id not in taken]
    unmatched = [m["id"] for m in meshes if m["id"] not in pairs]
    level = "full" if not missing and not unmatched else "partial"
    out["components"] = components
    out["modularity"] = {
        "level": level, "matched": sorted(pairs[k].id for k in pairs), "missing": missing, "unmatchedMeshes": unmatched,
        "note": None if level == "full" else "Partially modular: some analysed components were not found as separate meshes, "
        "or some meshes match no component. The geometry was left as generated.",
    }
    logger.info("Mesh analysis match: %s matched=%d missing=%s unmatched=%s", level, len(pairs), missing, unmatched)
    return out
