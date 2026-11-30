"""The one vision call per photo: a structured furniture specification, validated and cached.

Before, generation read the same photo twice (product_details: the listing and size; mesh_analysis: the
components), then asked the vision model again to group and to name the generated meshes. Now one call returns
everything both models need, and everything after it is deterministic:

  photo ─ vision model (1 call, cached) ─▶ FurnitureSpec
                                            ├─ details     (ProductDetails: listing, category, estimated size)
                                            ├─ analysis    (MeshAnalysis: components, boxes, materials, motion)
                                            ├─ loose_objects / needs_cleaning (whether the photo must be cleaned)
                                            └─ design_features
  details + analysis ─▶ Meshy / Astra prompt (visual model) and services/structural.py (structural model)

Sizes are estimates unless written on the image (`dimension_source` "annotated"); a single photo never gives
exact measurements, and the spec says so.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field, ValidationError

from app.core.config import Settings
from app.schemas.product_details import Component as DetailComponent
from app.schemas.product_details import ProductDetails
from app.services import mesh_analysis, vision
from app.services.generation_prompt import object_description
from app.services.product_details import LISTING, Lang, clean

logger = logging.getLogger(__name__)

SPEC_VERSION = "furniture-spec-v6"  # bump with PROMPT or the schema: invalidates the cache

PROMPT = """You are a furniture modeller preparing a vendor's product photo for two 3D models: a visual one that must
look exactly like the photo, and a structural one a carpenter can build from. The vendor says it is {what}.
Return ONE JSON object.

The product:
- object_type: what it is, specifically. matches_category: false if the photo shows something else.
- category: its catalogue type: furniture (sofas, beds, chairs, storage), table, wardrobe, door, tv, lighting
  (floor / table lamps), ceiling_light, air_conditioner or wall_art.
- name and description are the shop listing. {listing} No prices, brands or sizes you cannot see.
  Every other field stays in English.
- bbox: the main object's boundary in the image (x_min, y_min, x_max, y_max; 0..1, origin top-left).
- orientation of the camera; proportions width : depth : height with the largest = 1.
- width_m / depth_m / height_m: your ESTIMATE in metres from typical sizes ("inferred"), or sizes written on the
  image ("annotated"); null and "unknown" if you cannot tell. Never present a guess as exact.
- materials, colors: the whole product's. hidden: what the photo cannot show. confidence: 0..1 overall.
- design_features: what makes this design itself (curved headboard, mirrored doors, fluted fronts, tapered legs,
  brass handles, tufted upholstery…), so the 3D model keeps them.

What is not the product:
- loose_objects: every object placed on, in or against it that is NOT part of it and can be lifted off (books,
  phones, vases, plants, lamps, decorations, clothes, boxes, bedding, loose pillows, mattresses, the contents of
  shelves and drawers…). Empty when there is nothing. Never list a permanent part (built-in upholstery, a fixed
  mirror, handles, glass panels).

structure: the meaningful PHYSICAL components the models should have (doors, drawers, shelves, legs, handles,
side panels, top, base, back, frame, headboard, upholstery… whatever this object really has), plus the main body.
- Only what this photo shows. A part you cannot see but that must exist (a hidden back panel, a fourth leg) is
  "inferred". Never add a component that is neither visible nor structurally certain. No loose objects here.
- One entry per physical part: two doors are door_left and door_right, not "doors". No surface details (grain,
  stitching, shadows); ornaments are role "decorative".
- box: the part's rectangle as fractions of the WHOLE OBJECT's box in the photo (not the image), x0 y0 x1 y1.
- dimensions: its size as fractions (0..1] of the whole object's width, height and depth; null where not visible.
- color: its real colour as #RRGGBB (ignore highlights and shadows). materialClass: solid_wood, wood_veneer,
  painted_wood, mdf, laminate, glass, mirror, metal, fabric, leather, stone, plastic or other; material and
  texture in words (e.g. "oak", "wood grain"); finish (matte, satin, gloss, brushed…).
- confidence: 0..1 per part: low when its size or presence is a guess.
- decoration: none, fluted (vertical ribs), grooved, raised_panel, recessed_panel, arched, carved, upholstered or
  other. complexity: "complex" only for a part whose SHAPE is organic or sculpted (floral carving, sculpted leg,
  tufted or shaped upholstery); flat panels, doors, shelves, boxes, regular grooves and flutes are "regular" even when
  decorated. Never call the whole object complex because one part is.
- relations: how parts connect (door_left attached_to body, handle_1 attached_to door_left, shelf_1 inside body…).
- kind: what each part physically is (side_panel, top_panel, crown_trim, plinth, back_panel, door, sliding_door,
  drawer_front, door_frame, mirror, glass, moulding, handle, shelf, leg, tabletop, headboard…). A door that is a frame
  holding a mirror or glass is a LOGICAL assembly: list it with logical true (no solid of its own), then its parts
  with assembly = that door's id: its door_frame (geometry "frame"), its mirror or glass (geometry "pane"). Never list
  the same physical part twice under two names.
- quad: the corners of the part's visible FRONT face in the IMAGE (fractions of the image, not of the object), in
  the order top-left, top-right, bottom-right, bottom-left, following the face's real edges (in perspective they are
  not a rectangle). sideQuad: a visible side panel's outer face the same way.
- mouldings: every rectangular moulding on a part's front face, one entry each (two panels of trim on a door are two
  entries), as fractions of that face, raised or recessed, with the trim's width.
- motion: sliding doors (one or more doors on tracks, no hinges; each its own width, possibly covering only part of
  the front) are kind sliding_door with motion "slide" (direction left / right), track 0 for the front track, 1
  behind it, and motion.openFraction when the photo shows one partly open; hinged doors "rotate" with the hinge side.
  If the photo does not show which, give the motion with confidence below 0.4 and say why: never assume a door turns
  because it is a door.

Read the structure as a hierarchy, outside in, and give every board its TRUE extent:
1. The outer body: its front face (frontQuad), sides, top, base, back.
2. Sections: the full-height partitions (kind divider) and where they stand.
3. Inside each section, every compartment, recursively: each shelf and each partition with the span the photo shows.
   A partition that starts on a shelf or stops under one is partial: its box covers only that height, and endsAt
   names the boards its ends meet. A shelf spans only its own compartment (endsAt: the side / divider at each end).
   layout.compartments lists every section and compartment with its parent, box, boundaries and kind.
4. What each compartment holds: every drawer front (its compartment), every hanging rail (kind hanging_rail, its
   compartment), every integrated light (kind led_strip: each strip, along the board it is on, lightColor), brackets,
   shelf supports. Lights are fittings: never a material or a colour of the boards.
5. Fronts: each door / sliding door with the compartments it covers; drawer fronts inside their compartment.
6. Hardware: every handle and knob with assembly = its own door or drawer, its quad on that front.
7. Decorations as GEOMETRY, on each decorated part: every groove, channel, raised strip, inlay or printed pattern,
   straight, diagonal or curved, as points on that part's own front face (decorations), never only a word. Areas
   of the face in another finish are materialRegions. A decoration you cannot trace exactly gets a low confidence.
8. Never invent an interior behind a shut door: list the hidden space under layout.hiddenRegions instead. Clothes,
   boxes, shoes, books and plants on the shelves are loose objects, never components.
9. visibility: visible, partial (partly hidden behind a front or an object), or inferred (not seen, structurally certain).
- frontQuad: the whole object's front face corners in the image; viewYaw: the camera's side angle.
- exclusions: every region on the furniture that is not its material (the room reflected in a mirror, a cast shadow,
  an object standing in front), as image quads.
- motion: only for parts that really move in use (hinged doors, drawers, sliding doors, flaps, lids); everything
  else is type "none". Never invent a movable part. Doors hinge on the side away from the handle.
- interior: only for storage pieces whose inside is hidden: simple, typical items with a count.
- At most {limit} components, the main body first. If the piece has more, say so in warnings.
- warnings: anything unclear (several objects, cropped, low quality)."""


def schema() -> dict[str, Any]:
    """ProductDetails' fields (without its image-box component list: `structure` lists the parts once) plus the
    component analysis, the loose objects and the design features."""
    out = copy.deepcopy(ProductDetails.model_json_schema())
    props = out["properties"]
    for drop in ("components", "model"):
        props.pop(drop, None)
    props["structure"] = mesh_analysis.SCHEMA
    props["loose_objects"] = {"type": "array", "items": {"type": "string"}, "description": "Objects on or in it that are not part of it"}
    props["design_features"] = {"type": "array", "items": {"type": "string"}}
    out["required"] = sorted({*out.get("required", []), "structure", "loose_objects", "design_features", "width_m", "depth_m", "height_m", "dimension_source", "confidence"})
    return out


class FurnitureSpec(BaseModel):
    version: str = SPEC_VERSION
    details: ProductDetails
    analysis: mesh_analysis.MeshAnalysis | None = None
    loose_objects: list[str] = Field(default_factory=list)
    design_features: list[str] = Field(default_factory=list)

    @property
    def needs_cleaning(self) -> bool:
        """Only a photo with something on or in the product is cleaned; a clean product photo goes to 3D as it is."""
        return bool(self.loose_objects)


def parse(text: str | None, lang: Lang = "ar") -> FurnitureSpec | None:
    if not text:
        return None
    try:
        raw = json.loads(text)
        structure = raw.pop("structure", None)
        loose = [str(x).strip()[:60] for x in raw.pop("loose_objects", None) or [] if str(x).strip()][:20]
        features = [str(x).strip()[:80] for x in raw.pop("design_features", None) or [] if str(x).strip()][:12]
        details = clean(ProductDetails.model_validate(raw), lang)
    except (ValueError, TypeError, AttributeError, ValidationError) as exc:
        logger.warning("Furniture spec returned invalid JSON: %s", str(exc)[:300])
        return None
    analysis = mesh_analysis.parse(json.dumps(structure)) if isinstance(structure, dict) else None
    if analysis and analysis.truncated:
        details.warnings.append(f"The photo has more parts than one reading lists: {analysis.truncated} smaller ones were not included.")
    if analysis:
        # The listing's "visible parts" come from the one component list (no second list to keep in step).
        details.components = [DetailComponent(name=c.name, material=c.material or None, color=c.color, confidence=c.confidence)
                              for c in analysis.components if c.role != "decorative"][:12]
    else:
        details.warnings.append("The components could not be read: the structural model is not built from this photo.")
    return FurnitureSpec(details=details, analysis=analysis, loose_objects=loose, design_features=features)


def _key(image: bytes, model: str, what: str, lang: str) -> str:
    return hashlib.sha256(image + model.encode() + what.encode() + lang.encode() + SPEC_VERSION.encode() + PROMPT.encode()).hexdigest()


async def read(
    image: bytes, mime: str, category: str | None, title: str | None, settings: Settings, client: httpx.AsyncClient, model: str,
    db: httpx.AsyncClient | None = None, kind: str | None = None, lang: Lang = "ar",
) -> FurnitureSpec | None:
    """The photo's spec: from the cache (database, then local file) when this photo, model, type and language were read
    before, else one vision call. None when no vision model is configured or it gave nothing usable."""
    if not vision.configured(settings, model):
        return None
    what = object_description(category, title, kind)
    key = _key(image, model, what, lang)
    path = Path(settings.storage_dir) / "furniture-spec" / f"{key}.json"
    stored = await vision.cache_get(settings, db, key)
    if not stored and path.exists():
        try:
            stored = json.loads(path.read_text())
        except (OSError, ValueError):
            stored = None
    if stored:
        try:
            spec = FurnitureSpec.model_validate(stored)
            logger.info("Furniture spec from the cache (%s): no vision call", model)
            return spec
        except ValidationError:
            pass  # an older shape: read again and overwrite
    content = [
        {"type": "input_text", "text": PROMPT.format(what=what, listing=LISTING[lang], limit=mesh_analysis.MAX_COMPONENTS)
         + (f"\nThe vendor says: {kind.strip()}" if kind and kind.strip() else "")},
        {"type": "input_image", "image_url": f"data:{mime};base64,{base64.b64encode(image).decode('ascii')}"},
    ]
    spec = parse(await vision.ask_json(content, schema(), "furniture_spec", settings, client, model), lang)
    if spec is None:
        return None
    spec.details.model = model
    dumped = spec.model_dump(mode="json")
    await vision.cache_put(settings, db, key, "furniture_spec", model, dumped)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dumped))
    except OSError as exc:
        logger.warning("Could not cache the furniture spec: %s", exc)
    d = spec.details
    logger.info("Furniture spec (%s): %s, %s × %s × %s m (%s), %d components, loose objects %s", model, d.object_type,
                d.width_m, d.depth_m, d.height_m, d.dimension_source, len(spec.analysis.components) if spec.analysis else 0, spec.loose_objects)
    return spec


# ---- the targeted second look: straightened crops of the parts the first reading could not trace ----

DETAIL_VERSION = "furniture-detail-v1"
DETAIL_MAX = 3  # crops in the one call
DETAIL_PROMPT = """Each image is one part of the furniture in the first photo, straightened to face the camera:
{parts}
For each, trace what its face shows, as fractions of THAT image (origin top left): decorations (grooves, channels,
raised strips, inlays, printed patterns: type, shape line / polyline / polygon / curve / arc, points) and areas in
another finish (materialRegions: polygon, #RRGGBB). Only what the image shows; an empty list when it shows nothing."""
DETAIL_SCHEMA = {"type": "object", "properties": {"parts": {"type": "array", "items": {"type": "object", "properties": {
    "id": {"type": "string"}, "decorations": {"type": "array", "items": mesh_analysis.DECORATION_SCHEMA},
    "materialRegions": {"type": "array", "items": {"type": "object", "properties": {
        "polygon": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}}, "color": {"type": "string"}}, "required": ["polygon"]}}},
    "required": ["id", "decorations"]}}}, "required": ["parts"]}


def needs_detail(spec_doc: dict[str, Any], image: bytes) -> list[dict[str, Any]]:
    """The parts worth a second look (at most DETAIL_MAX, largest first): the reading names a decoration on a visible
    face but traced none, and the photo's own lines (services/decor.py) find none either. Each with its crop."""
    import io

    import cv2
    import numpy as np
    from PIL import Image

    from app.services import decor, materials

    analysis = (spec_doc or {}).get("analysis") or {}
    obj = ((spec_doc or {}).get("details") or {}).get("bbox")
    candidates = [c for c in analysis.get("components") or [] if c.get("decoration") in ("grooved", "other") and c.get("quad")
                  and not c.get("decorations") and not c.get("materialRegions")]
    if not candidates:
        return []
    rgb = np.asarray(Image.open(io.BytesIO(image)).convert("RGB"))
    out = []
    for c in candidates:
        quad = materials.quad_of(c, obj)
        face, valid = decor.face_of(rgb, quad) if quad else (None, None)
        if face is None or decor.detect(face, valid):
            continue  # the photo's lines already trace it: no call
        ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(face, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        if ok:
            out.append({"id": c["id"], "name": c.get("name") or c["id"], "area": face.shape[0] * face.shape[1], "jpg": jpg.tobytes()})
    return sorted(out, key=lambda x: -x["area"])[:DETAIL_MAX]


async def detail(spec_doc: dict[str, Any], image: bytes, mime: str, settings: Settings, client: httpx.AsyncClient, model: str,
                 todo: list[dict[str, Any]] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """The reading with the traced decorations of the parts it could not trace (needs_detail, or `todo` when the
    caller already looked), from ONE call with their straightened crops; cached per photo and parts. (spec doc, what
    was done). Nothing to look at, no call."""
    from starlette.concurrency import run_in_threadpool

    if not settings.hybrid_detail_crops or not vision.configured(settings, model):
        return spec_doc, {"called": False, "reason": "off"}
    todo = todo if todo is not None else await run_in_threadpool(needs_detail, spec_doc, image)
    if not todo:
        return spec_doc, {"called": False, "reason": "nothing the reading and the photo's lines could not trace"}
    key = hashlib.sha256(image + model.encode() + DETAIL_VERSION.encode() + "|".join(t["id"] for t in todo).encode()).hexdigest()
    path = Path(settings.storage_dir) / "furniture-spec" / f"{key}.detail.json"
    raw = path.read_text() if path.exists() else None
    called = raw is None
    if called:
        content = [{"type": "input_text", "text": DETAIL_PROMPT.format(parts="\n".join(f"- image {i + 1}: {t['id']} ({t['name']})" for i, t in enumerate(todo)))},
                   *({"type": "input_image", "image_url": f"data:image/jpeg;base64,{base64.b64encode(t['jpg']).decode('ascii')}"} for t in todo)]
        try:
            raw = await vision.ask_json(content, DETAIL_SCHEMA, "furniture_detail", settings, client, model)
        except Exception as exc:  # optional: the reading stands as it is
            logger.warning("Detail crops failed: %s", str(exc)[:200])
            return spec_doc, {"called": True, "error": str(exc)[:200]}
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(raw or "")
        except OSError:
            pass
    try:
        parts = (json.loads(raw or "{}") or {}).get("parts") or []
    except ValueError:
        parts = []
    out = copy.deepcopy(spec_doc)
    comps = {c["id"]: c for c in out["analysis"].get("components") or []}
    traced = []
    for p in parts:
        c = comps.get(p.get("id")) if isinstance(p, dict) else None
        if c is None or p["id"] not in {t["id"] for t in todo}:
            continue
        decos, regions = [], []
        for d in p.get("decorations") or []:
            try:
                decos.append(mesh_analysis.Decoration.model_validate(d).model_dump(exclude_none=True))
            except ValidationError:
                continue
        for r in p.get("materialRegions") or []:
            try:
                regions.append(mesh_analysis.MaterialRegion.model_validate(r).model_dump(exclude_none=True))
            except ValidationError:
                continue
        if decos or regions:
            c["decorations"], c["materialRegions"] = decos, regions
            traced.append(p["id"])
    return out, {"called": called, "cached": not called, "parts": [t["id"] for t in todo], "traced": traced}
