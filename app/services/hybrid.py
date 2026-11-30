"""Hybrid furniture reconstruction: the visual model built from the photo's structured spec, not from a mesh generator.

  original photo ─ vision model (furniture_spec: 1 call, cached) ─▶ components (box in the photo, size, material,
                                                                    decoration, complexity, relations, motion)
      ├─ structure   structural.build → carpenter boards: flat, straight, closed solids, one board thickness
      ├─ appearance  each part textured with ITS OWN region of the original photo (perspective as photographed),
      │              the parts mounted on it (handles, knobs) painted out so they are not baked into the panel;
      │              glass and mirrors keep their material, never a photo of their reflections
      ├─ decoration  fluted fronts as real ribs; other regular decoration (grooves, raised / recessed / arched
      │              panels) shown by the photo's own pixels on the flat panel; complex (organic) parts reported
      ├─ movement    animation.configure from the spec's motion, with each door's handles attached by relation AND
      │              geometry (never the nearest box); estimated interior marked as estimated
      └─ checks      closed, flat, thickness, floating, handle ownership: structured errors / warnings
  → one GLB: one named node and mesh per physical part, partId in its extras, metres, y up, +z front.

Modes (config GENERATION_MODE or the vendor's choice): "deterministic" and "hybrid" use this engine; "hybrid" is
meant to send complex parts to a mesh provider one by one, which is not implemented yet: such parts are built as a
photo-textured block and listed in `limits`. "meshy" is the existing generator pipeline (Meshy / GPT Astra / Sol).
A photo whose furniture is mostly complex or upholstered is not rebuilt from boards: the caller falls back to the
generator and says why.

ponytail: boxes only (no CadQuery / boolean engine installed): grooves and arches are texture, not cut geometry.
"""

from __future__ import annotations

import io
import logging
import re
from typing import Any

import numpy as np

from app.services import animation, assembly, carpenter, geometry, materials, photo_tools, solids, structural
from app.services.generation_prompt import furniture_family
from app.services.glb_size import write_glb

logger = logging.getLogger(__name__)

MODES = ("hybrid", "deterministic", "meshy")
TEXTURE_MAX = 512  # px per part texture: the photo region of one part is rarely larger
COMPLEX_SHARE_MAX = 0.6  # complex parts covering more of the front than this: one whole-model generation is cheaper
COMPLEX_MAX = 4  # distinct complex components sent to the mesh provider (each one a paid task); more: whole model
FLUTE_PITCH = 0.03  # m between flutes
TOUCH = 0.02  # m: a part this close to another is held by it (a reveal read from a photo is about this wide)
HANDLE_WORDS = ("handle", "knob", "pull", "grip")
PANE_CLASSES = ("glass", "mirror")


def _words(c: dict[str, Any]) -> str:
    return f"{c.get('id') or ''} {c.get('name') or ''}".lower().replace("_", " ")


def _area(box: list[float] | None) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1]) if box and len(box) == 4 else 0.0


def is_complex(c: dict[str, Any]) -> bool:
    """A part whose SHAPE boards cannot make: organic, carved, sculpted or upholstered. It goes to the mesh provider."""
    return c.get("complexity") == "complex" or c.get("decoration") in ("carved", "upholstered") or str(c.get("materialClass") or "") in ("fabric", "leather")


def group_key(c: dict[str, Any], size: np.ndarray) -> str:
    """Repeated components (four identical carved feet, two matching cushions) share one generated mesh: the same
    decoration, the same name without its side or number, and the same size to the centimetre."""
    stem = re.sub(r"\b(left|right|front|back|rear|top|bottom|upper|lower|inner|outer|\d+)\b|[_\d]+", " ", str(c.get("name") or c.get("id")).lower())
    return f"{' '.join(stem.split())}|{c.get('decoration')}|{c.get('materialClass')}|" + "x".join(str(int(round(v * 100))) for v in sorted(size)[::-1])


def unsuitable(analysis: dict[str, Any] | None) -> str | None:
    """Why this furniture should go to the whole-model generator instead (None: rebuild it here). Complex parts
    covering most of it (a sofa that is all cushion), or too many distinct ones to generate one by one."""
    comps = [c for c in (analysis or {}).get("components") or [] if c.get("box")]
    if not comps:
        return "The photo reading found no located components."
    # The whole body (a part covering most of the object's box) says nothing about complexity; the largest part of a
    # table, its top, does: it is a board, and its legs are what may be sculpted.
    parts = [c for c in comps if _area(c.get("box")) < 0.64] or comps
    total = sum(_area(c["box"]) for c in parts) or 1.0
    soft = sum(_area(c["box"]) for c in parts if is_complex(c))
    if soft / total > COMPLEX_SHARE_MAX:
        return f"{soft / total:.0%} of its visible parts are upholstered, carved or sculpted: one whole-model generation suits it better."
    distinct = {group_key(c, np.array([c["box"][2] - c["box"][0], c["box"][3] - c["box"][1], 0])) for c in parts if is_complex(c)}
    if len(distinct) > COMPLEX_MAX:
        return f"{len(distinct)} different sculpted or upholstered parts: more than {COMPLEX_MAX} separate generations would cost more than one."
    return None


# ---- appearance: each part's own pixels from the photo ----


def _photo(photo: bytes):
    from PIL import Image

    return Image.open(io.BytesIO(photo)).convert("RGB")


def _rect(obj: list[float], box: list[float], size: tuple[int, int]) -> tuple[int, int, int, int] | None:
    """A component's box (fractions of the object's box) in photo pixels."""
    W, H = size
    ox0, oy0, ox1, oy1 = obj
    x0, y0, x1, y1 = box
    r = (int((ox0 + x0 * (ox1 - ox0)) * W), int((oy0 + y0 * (oy1 - oy0)) * H), int((ox0 + x1 * (ox1 - ox0)) * W), int((oy0 + y1 * (oy1 - oy0)) * H))
    return r if r[2] - r[0] >= 4 and r[3] - r[1] >= 4 else None


# ---- geometry ----


def box_mesh(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A closed box with flat faces: 24 vertices (4 per face, own normals), UVs projected from the front (x, y)."""
    faces = [((0, 1), 2, 1), ((0, 1), 2, -1), ((2, 1), 0, 1), ((2, 1), 0, -1), ((0, 2), 1, 1), ((0, 2), 1, -1)]
    pos, nrm, idx = [], [], []
    for (a, b), axis, sign in faces:
        base = len(pos)
        for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
            p = np.empty(3)
            p[axis] = hi[axis] if sign > 0 else lo[axis]
            p[a] = lo[a] + u * (hi[a] - lo[a])
            p[b] = lo[b] + v * (hi[b] - lo[b])
            pos.append(p)
            n = np.zeros(3)
            n[axis] = sign
            nrm.append(n)
        quad = [base, base + 1, base + 2, base, base + 2, base + 3]
        # Counter-clockwise seen from outside.
        e1, e2 = pos[base + 1] - pos[base], pos[base + 2] - pos[base]
        if np.dot(np.cross(e1, e2), nrm[base]) < 0:
            quad = [base, base + 2, base + 1, base, base + 3, base + 2]
        idx += quad
    pos, nrm = np.array(pos), np.array(nrm)
    return pos, nrm, solids.face_uv(pos, nrm), np.array(idx)


def write(parts: list[dict[str, Any]], assemblies: list[dict[str, Any]] | None = None) -> bytes:
    """One node and mesh per physical part (partId in its extras), under its logical assembly's node: an assembly is a
    parent with no mesh of its own (a mirrored door is its frame and its mirror, never a third solid)."""
    views: list[bytes] = []
    accessors, meshes, nodes, materials, images, textures = [], [], [], [], [], []

    def view(blob: bytes) -> int:
        views.append(blob)
        return len(views) - 1

    for part in parts:
        pos, nrm, uv, idx = part["mesh"]
        a0 = len(accessors)
        for data, kind in ((pos, "VEC3"), (nrm, "VEC3"), (uv, "VEC2")):
            arr = np.ascontiguousarray(data, dtype=np.float32)
            acc = {"bufferView": view(arr.tobytes()), "componentType": 5126, "count": len(arr), "type": kind}
            if kind == "VEC3" and data is pos:
                acc.update(min=arr.min(0).tolist(), max=arr.max(0).tolist())
            accessors.append(acc)
        accessors.append({"bufferView": view(np.ascontiguousarray(idx, dtype=np.uint32).tobytes()), "componentType": 5125, "count": int(idx.size), "type": "SCALAR"})
        # glTF base-colour factors are LINEAR; the colours here are sRGB (as photographed): converted, or a viewer shows
        # every plain-colour part washed out. Textures stay sRGB images (the viewer decodes them as such).
        linear = [srgb_to_linear(c) for c in part["colour"]]
        pbr: dict[str, Any] = {"baseColorFactor": [*linear, part.get("alpha", 1.0)], "metallicFactor": part["metallic"], "roughnessFactor": part["roughness"]}
        if part.get("texture"):
            images.append({"bufferView": view(part["texture"]), "mimeType": "image/jpeg"})
            textures.append({"source": len(images) - 1, "sampler": 0})
            pbr = {**pbr, "baseColorFactor": [1, 1, 1, 1], "baseColorTexture": {"index": len(textures) - 1}}
        material = {"name": part["name"], "pbrMetallicRoughness": pbr, **({"alphaMode": "BLEND"} if part.get("alpha", 1.0) < 1 else {}),
                    **({"emissiveFactor": [srgb_to_linear(c) for c in part["emissive"]]} if part.get("emissive") else {})}
        materials.append(material)
        meshes.append({"name": part["name"], "primitives": [{"attributes": {"POSITION": a0, "NORMAL": a0 + 1, "TEXCOORD_0": a0 + 2}, "indices": a0 + 3, "material": len(materials) - 1}]})
        nodes.append({"name": part["name"], "mesh": len(meshes) - 1, "extras": part["extras"]})
    groups: dict[str, list[int]] = {}
    for i, part in enumerate(parts):
        groups.setdefault(part.get("assembly") or "", []).append(i)
    root_children = list(groups.pop("", []))
    known = {a["id"]: a for a in assemblies or []}
    for asm_id, members in groups.items():
        a = known.get(asm_id, {"id": asm_id, "name": asm_id})
        nodes.append({"name": a.get("name") or asm_id, "children": members, "extras": {"assemblyId": asm_id, "logical": True, "kind": a.get("kind")}})
        root_children.append(len(nodes) - 1)
    nodes.append({"name": "Furniture", "children": root_children})
    doc: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "sha2ty hybrid assembly"}, "scene": 0,
        "scenes": [{"nodes": [len(nodes) - 1]}],
        "nodes": nodes, "meshes": meshes, "materials": materials, "accessors": accessors, "buffers": [{}],
        "bufferViews": [{} for _ in views],
        **({"images": images, "textures": textures, "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]} if images else {}),
    }
    return write_glb(doc, views)


# ---- the build ----


def _delta_e(a, b) -> float:
    import cv2

    lab = cv2.cvtColor(np.uint8([[np.clip(np.asarray(a) * 255, 0, 255), np.clip(np.asarray(b) * 255, 0, 255)]]), cv2.COLOR_RGB2LAB).astype(float)[0]
    return float(np.linalg.norm(lab[0] - lab[1]))


def srgb_to_linear(c: float) -> float:
    c = min(max(float(c), 0.0), 1.0)
    return round(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4, 5)


def _finish(spec: dict[str, Any] | None, cls: str) -> tuple[float, float]:
    """(metallic, roughness) from the part's class and finish words."""
    finish = f"{(spec or {}).get('finish') or ''}".lower()
    rough = 0.25 if "gloss" in finish or "lacquer" in finish else 0.45 if "satin" in finish else 0.7
    if cls == "metal":
        return 1.0, 0.35 if "brush" in finish else 0.25
    if cls == "mirror":
        return 1.0, 0.03
    if cls == "glass":
        return 0.0, 0.05
    return 0.0, rough


def _hex(value: str | None) -> list[float] | None:
    if not value or not re.fullmatch(r"#?[0-9a-fA-F]{6}", value.strip()):
        return None
    v = value.strip().lstrip("#")
    return [int(v[i: i + 2], 16) / 255 for i in (0, 2, 4)]


def _inside(inner: list[float], outer: list[float], share: float = 0.8) -> bool:
    w = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    h = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    return w * h >= share * max(_area(inner), 1e-9)


def with_vendor_size(details: dict[str, Any], width: float | None, height: float | None, depth: float | None) -> dict[str, Any]:
    """The vendor's measurements over the photo's estimate (each one given wins; the rest stay estimated)."""
    given = {k: v for k, v in (("width_m", width), ("height_m", height), ("depth_m", depth)) if v}
    if not given:
        return details
    complete = len(given) == 3
    return {**details, **given, "dimension_source": "vendor" if complete else details.get("dimension_source"),
            "vendorSize": sorted(given)}


def details_from(analysis: dict[str, Any], size: tuple[float | None, float | None, float | None]) -> dict[str, Any] | None:
    """The reading's details rebuilt from what a model keeps (its analysis and its confirmed sizes) when an older save
    lost them: the object's box in the image from its front and side corners. None without all three sizes."""
    if not all(size):
        return None
    pts = [p for q in [analysis.get("frontQuad")] + [c.get(k) for c in analysis.get("components") or [] for k in ("quad", "sideQuad")] if q for p in q]
    bbox = [min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)] if pts else None
    return {"width_m": size[0], "height_m": size[1], "depth_m": size[2], "dimension_source": "vendor", "bbox": bbox}


def build(photo: bytes, spec_doc: dict[str, Any] | None, category: str | None, kind: str | None, mode: str = "hybrid",
          size: tuple[float | None, float | None, float | None] = (None, None, None)) -> tuple[bytes | None, dict[str, Any]]:
    """(the GLB, its part document) or (None, {"reason": why not}). `size`: the vendor's width, height and depth in
    metres, which win over the photo's estimate. Physical parts come from the constraint assembly (services/
    assembly.py), their shapes from the solids engine, their materials from clean samples of the photo."""
    details = with_vendor_size((spec_doc or {}).get("details") or {}, *size)
    analysis = (spec_doc or {}).get("analysis") or {}
    why = unsuitable(analysis)
    if why:
        return None, {"reason": why}
    dims, known, size_notes = structural.size(details)
    if dims is None:
        return None, {"reason": " ".join(size_notes) or "The overall size could not be read."}
    W, H, D = dims
    family = furniture_family(category, kind)
    img = _photo(photo)
    rgb = np.asarray(img)
    analysis = measure_hardware(analysis, details, rgb)
    plan = assembly.assemble(analysis, details, (W, H, D), family)
    if len(plan["parts"]) < 2:
        return None, {"reason": "Too few located parts to assemble the furniture from."}
    # The carcass parts hang under the reading's own carcass id when it has one (never a second invented carcass).
    carcass = next((a["id"] for a in plan["assemblies"] if a.get("kind") == "carcass" and a["id"] != "carcass"), None)
    if carcass:
        plan["assemblies"] = [a for a in plan["assemblies"] if a["id"] != "carcass"]
        for p in plan["parts"]:
            if p.get("assembly") == "carcass":
                p["assembly"] = carcass
    spec_by_id = {c["id"]: c for c in analysis.get("components") or []}
    silhouette = photo_tools.silhouette(rgb, details.get("bbox"))
    bands = line_bands(spec_by_id, rgb, details.get("bbox") or [0, 0, 1, 1])
    geo_ctx = {"bands": bands, **photo_faces(analysis, details, rgb), "_paths": {}, "_finish": {}}
    # A part the photo does not show takes the finish of the visible part of the same structure.
    # A carcass panel the photo does not show takes the finish of a visible side or top panel; never of a trim (a plinth
    # or crown often has its own finish, and its strip in the photo takes in the floor or ceiling); else the reading's
    # colour for the carcass itself (an estimate, recorded as such).
    visible_carcass = next((p["spec"] for p in plan["parts"] if p.get("assembly") in (carcass, "carcass") and p.get("spec") and not p["estimated"]
                            and p["kind"] in ("side_panel", "top_panel") and (p["spec"].get("quad") or p["spec"].get("sideQuad"))), None) \
        or spec_by_id.get(carcass or "") or None
    built, decorations, fallbacks, recesses = [], [], [], []
    cast = materials.scene_cast(rgb)
    dominant = _hex((spec_by_id.get(carcass or "") or {}).get("color")) or _hex((visible_carcass or {}).get("color"))
    for p in plan["parts"]:
        lo, hi, spec = p["lo"], p["hi"], p.get("spec")
        source_spec = spec_by_id.get(p.get("material_from") or "") or spec
        if p["estimated"] or source_spec is None or not (source_spec.get("quad") or source_spec.get("sideQuad") or source_spec.get("box")):
            source_spec = source_spec if (source_spec or {}).get("color") and not p["estimated"] else (visible_carcass or source_spec or spec_by_id.get(carcass or "", {}))
        cls = str((source_spec or {}).get("materialClass") or "other")
        _, rough = _finish(source_spec, cls)
        if source_spec is not None and (source_spec.get("logical") or assembly.kind_of(source_spec) == "carcass"):
            # The whole object's entry: its box is everything (mirrors, the room in them); its colour is the reading's.
            source_spec = {k: v for k, v in source_spec.items() if k not in ("box", "quad", "sideQuad")}
        mat = materials.extract(rgb, source_spec, analysis, silhouette, rough, details.get("bbox"), dominant, cast)
        if p["kind"] in ("mirror", "glass"):
            mat = materials.extract(rgb, {"kind": p["kind"]}, analysis, None, rough)
        said = _hex((source_spec or {}).get("color"))
        if said and mat["source"] == "colour sample" and (source_spec or {}).get("sideQuad") and not (source_spec or {}).get("quad") \
                and _delta_e(mat["color"], said) > 15:
            # A side seen edge-on, in its own shadow and the room's coloured light: its pixels are not its finish. The
            # reading's colour for it is used, as an estimate.
            mat = {**mat, "color": said, "source": "reading colour", "confidence": 0.5, "reason": "its visible face is in shadow in the photo"}
        override = _hex((spec or {}).get("colorOverride"))
        if override:  # a validated correction (the photo's own clean pixels, or a vision review checked against them)
            mat = {**mat, "color": override, "texture": None, "source": "colour sample", "confidence": 0.7, "fused": "corrected against the photo"}
        if mat["source"] == "reading colour":
            fallbacks.append({"component": p["id"], "name": p["name"], "reason": mat.get("reason") or "no clean surface in the photo", "used": "reading colour"})
        if p["geometry"] == "hardware":
            measured = (spec or {}).get("measured") or {}
            if measured.get("colour") and mat["source"] != "colour sample":
                mat = {**mat, "color": measured["colour"], "source": "colour sample", "confidence": measured.get("confidence", 0.6)}
                fallbacks = [f for f in fallbacks if f["component"] != p["id"]]
        if p["geometry"] in ("hardware", "rail") or p["kind"] == "track":
            if cls == "metal" or (spec or {}).get("materialClass") == "metal" or p["geometry"] == "rail" or p["kind"] == "track":
                finish = str((spec or {}).get("finish") or "").lower()
                mat = {**mat, "metallic": 0.85, "roughness": 0.25 if "polish" in finish or "chrome" in finish else 0.4}
        if p["geometry"] == "led":
            glow = _hex(p.get("emissive")) or [1.0, 0.89, 0.71]
            mat = {**mat, "color": glow, "texture": None, "metallic": 0.0, "roughness": 0.5, "emissive": glow, "source": "light", "confidence": 0.6}
            fallbacks = [f for f in fallbacks if f["component"] != p["id"]]
        # geometry: the handler the part's semantic properties select (services/geometry.py)
        shape = geometry.build(p, spec, geo_ctx)
        solid = shape["solid"]
        finish = geo_ctx["_finish"].get(p["id"])
        sampled = [float(c) for c in mat["color"]]
        if finish and not mat.get("texture"):  # the part's own colour is its main finish, not the whole face's mix
            mat = {**mat, "color": _relative(sampled, finish["main"], finish["face"]), "fused": "main finish of its face"}
        decorations += shape["decorations"]
        if solid is None:
            recesses.append(p)
            continue
        if p.get("mouldings"):
            solid, made = solids.with_mouldings(solid, lo, p["hi"], [m if isinstance(m, dict) else m.model_dump() for m in p["mouldings"]])
            decorations += [{"component": p["id"], "decoration": f"{m['profile']} moulding", **m} for m in made]
        built.append({
            "name": p["name"], "id": p["id"], "kind": p["kind"], "assembly": p.get("assembly"), "lo": lo, "hi": hi,
            "mesh": solids.mesh_arrays(solid), "solid": solid, "texture": mat.get("texture"), "colour": [float(c) for c in mat["color"]],
            "alpha": mat.get("alpha", 1.0), "metallic": mat["metallic"], "roughness": mat["roughness"], "spec": spec, "estimated": p["estimated"],
            "material": {k: mat.get(k) for k in ("class", "source", "confidence", "grain", "fused", "reason") if mat.get(k) is not None}, "mover_of": p.get("mover_of"), "host": p.get("host"),
            "evidence": p.get("evidence"), "frameless": p.get("frameless"), "said": said, "front_sample": bool((source_spec or {}).get("quad")) and mat["source"] in ("colour sample", "texture sample"),
            **({"hardware": {k: v for k, v in p["hardware"].items() if k not in ("x0", "x1", "y0", "y1")}} if p.get("hardware") else {}),
            "emissive": mat.get("emissive"), "handler": shape["handler"], "compartment": p.get("compartment"), "track": p.get("track"),
            "travel_max": p.get("travel_max"),
            "extras": {"partId": p["id"], "kind": p["kind"], "assembly": p.get("assembly"), "source": "inferred" if p["estimated"] else "observed",
                       "generation": "procedural", "geometry": shape["handler"], **({"specId": spec["id"]} if spec else {}),
                       **({"estimated": True} if p["estimated"] else {}), **({"compartment": p["compartment"]} if p.get("compartment") else {})},
        })
        for i, inlay in enumerate(shape["inlays"]):  # an inlay / printed area: its own flush part in the pocket cut for it
            d = inlay["decoration"]
            colour = _hex(d.get("color")) or (_relative(sampled, d["photoRgb"], finish["face"]) if d.get("photoRgb") and finish else [max(0.0, c * 0.8) for c in mat["color"]])
            isolid = solids.inlay_solid(inlay["section"], inlay["z0"], inlay["z1"])
            bb = isolid.bounding_box()
            ilo, ihi = np.array(bb[:3]), np.array(bb[3:])
            iid = f"{p['id']}_{'region' if d.get('region') else 'inlay'}_{i + 1}"
            built.append({
                "name": f"{p['name']} {'finish area' if d.get('region') else 'inlay'} {i + 1}", "id": iid, "kind": "inlay", "assembly": p.get("assembly"),
                "lo": ilo, "hi": ihi, "mesh": solids.mesh_arrays(isolid), "solid": isolid, "texture": None, "colour": colour, "alpha": 1.0,
                "metallic": 0.85 if d.get("materialClass") == "metal" else 0.0, "roughness": 0.4, "spec": None, "estimated": False,
                "material": {"class": d.get("materialClass") or cls, "source": "reading colour" if d.get("color") else "colour sample" if d.get("photoRgb") else "material group",
                             "confidence": d.get("confidence") or 0.5},
                "mover_of": None, "host": p["id"], "evidence": None, "frameless": None, "said": None, "front_sample": False, "handler": "paths",
                "extras": {"partId": iid, "kind": "inlay", "assembly": p.get("assembly"), "source": "observed", "generation": "procedural", "host": p["id"], "geometry": "paths"},
            })
            decorations.append({"component": iid, "decoration": "inlay", "method": "geometry", "host": p["id"]})
    material_groups(built, fallbacks)
    for r in recesses:  # finger recesses are cut into their door (the door stays one editable part)
        host = next((b for b in built if b["id"] == r.get("host")), None)
        if host is not None:
            host["solid"] = host["solid"] - solids.recess(r["lo"], r["hi"])
            host["mesh"] = solids.mesh_arrays(host["solid"])
            decorations.append({"component": host["id"], "decoration": "recessed handle", "method": "geometry"})
    glb = write(built, plan["assemblies"])
    components = [{
        "id": b["id"], "name": b["name"], "kind": b["kind"], "assembly": b["assembly"], "mesh": i, "node": i,
        "nameAr": (b["spec"] or {}).get("nameAr") or None, "editable": True,
        "box": [[round(float(v), 4) for v in b["lo"]], [round(float(v), 4) for v in b["hi"]]],
        **({"analysisId": b["spec"]["id"]} if b["spec"] and not b["estimated"] else {}),
        **({"frameless": True} if b.get("frameless") else {}),
        **({"evidenceId": b["evidence"]} if b.get("evidence") and not (b["spec"] and not b["estimated"]) else {}),
        **({"estimated": True, "naming": "estimated"} if b["estimated"] else {}),
        "material": {**b["material"], "color": "#%02X%02X%02X" % tuple(int(255 * min(max(c, 0), 1)) for c in b["colour"]),
                     "fromPhoto": b["material"].get("source") in ("texture sample", "colour sample"), "confirmed": False},
        "generation": "procedural", "geometry": b["handler"], **({"class": "decorative"} if b["kind"] == "inlay" else {}),
        **({"hardware": b["hardware"]} if b.get("hardware") else {}),
        **({"host": b["host"]} if b.get("host") else {}),
        **({"compartment": b["compartment"]} if b.get("compartment") else {}),
        **({"track": b["track"]} if b.get("track") is not None else {}),
        **({"light": {"color": "#%02X%02X%02X" % tuple(int(255 * c) for c in b["emissive"]), "optional": True, "wiring": False}} if b.get("emissive") else {}),
    } for i, b in enumerate(built)]
    size_m = {"width": round(W, 3), "height": round(H, 3), "depth": round(D, 3)}
    doc: dict[str, Any] = {
        "version": 2, "separated": True, "method": mode, "modelType": family, "components": components, "analysis": analysis,
        "assemblies": [{"id": a["id"], "name": a.get("name"), "kind": a.get("kind"), "children": [b["id"] for b in built if b["assembly"] == a["id"]]}
                       for a in plan["assemblies"]],
        "specDetails": {k: details.get(k) for k in ("bbox", "width_m", "height_m", "depth_m", "dimension_source", "proportions", "object_type") if k in details},
        "sizeM": size_m, "scaleKnown": known,
        "sizeSource": "vendor" if details.get("dimension_source") == "vendor" else "photo" if known else "estimated",
        "hybrid": {"mode": mode, "engine": "assembly", "decorations": decorations, "materialFallbacks": fallbacks, "notes": plan["notes"],
                   "frontPlane": plan.get("frontPlane"),
                   "note": "Sizes are estimated from the photo unless the vendor confirmed them; inferred parts are marked estimated."},
    }
    pending = pending_components(analysis, details, rgb, (W, H, D))
    for c in pending:
        movable = {x["id"] for x in components if any(b["mover_of"] and b["id"] == x["id"] for b in built)}
        c["attachedTo"] = host_of(c, components, movable)
    if pending:
        doc["pendingComponents"] = [{k: v for k, v in c.items() if k != "image"} for c in pending]
        doc["hybrid"]["complex"] = [c["id"] for c in pending]
    if plan.get("layout"):
        doc["layout"] = plan["layout"]
    lights = [c for c in components if c.get("light")]
    if lights:
        doc["lighting"] = {"strips": [{"component": c["id"], "color": c["light"]["color"], "mountedOn": next((p.get("mounted_on") for p in plan["parts"] if p["id"] == c["id"]), None)}
                                      for c in lights], "optional": True, "defaultOn": True,
                           "note": "Integrated light strips are shown lit; they are optional and carry no wiring."}
    doc["coverage"] = coverage(analysis, plan, built, pending, decorations)
    doc["animation"] = motions(built, plan["assemblies"], (W, H, D), plan.get("layout"))
    doc["attachments"] = {f: a["component"] for a in doc["animation"]["animations"] for f in a["follow"]}
    doc["validation"] = validate(doc, family)
    doc["_pendingImages"] = {c["group"]: c["image"] for c in pending}  # popped by the caller: never stored or sent
    logger.info("Hybrid %s (assembly): %d parts, %d assemblies, %d textured, %d fallbacks, %d motions", family, len(built), len(plan["assemblies"]),
                sum(bool(b["texture"]) for b in built), len(fallbacks), len(doc["animation"]["animations"]))
    return glb, doc


COVERAGE = ("reconstructed", "approximate", "inferred", "unsupported", "excluded")


def coverage(analysis: dict[str, Any], plan: dict[str, Any], built: list[dict[str, Any]], pending: list[dict[str, Any]],
             decorations: list[dict[str, Any]]) -> dict[str, Any]:
    """What became of every component the reading lists: reconstructed (its own geometry), approximate (built, but
    moved, split, simplified or partly hidden), inferred (built where the photo implies it), unsupported (not built:
    why) or excluded (deliberately not a mesh: a logical grouping, a duplicate). Each built status is checked against
    the parts actually written to the GLB."""
    outcomes = plan.get("outcomes") or {}
    parts_of: dict[str, list[str]] = {}
    for b in built:
        for owner in {(b.get("spec") or {}).get("id"), b.get("mover_of"), b.get("assembly")} - {None, "carcass"}:
            parts_of.setdefault(owner, []).append(b["id"])  # a logical door is the parts it is made of
    by_host = {d["component"]: d for d in decorations if d.get("method") == "not built"}
    sent = {c["specId"]: c for c in pending}
    rows = []
    for c in analysis.get("components") or []:
        cid = c["id"]
        o = dict(outcomes.get(cid) or {})
        parts = sorted({*parts_of.get(cid, []), *(o.pop("parts", None) or [])} & {b["id"] for b in built}) or parts_of.get(cid, [])
        if cid in sent:
            o = {"status": "approximate", "reason": "complex shape: generated on its own by the mesh provider" if sent[cid].get("status") == "generated"
                 else "complex shape: a placeholder until its own mesh is generated"}
        elif not o:
            if parts:
                o = {"status": "reconstructed"}
            elif c.get("logical") or any(x.get("assembly") == cid for x in analysis.get("components") or []):
                o = {"status": "excluded", "reason": "a grouping of other parts (no mesh of its own)"}
            else:
                o = {"status": "unsupported", "reason": "no geometry was made for it"}
        if o["status"] in ("reconstructed", "approximate", "inferred") and not parts and cid not in sent:
            o = {"status": "unsupported", "reason": f"expected {o['status']}, but no part of it is in the model"}
        deco = next((by_host[p] for p in parts if p in by_host), None)
        if deco and o["status"] == "reconstructed":
            o = {"status": "approximate", "reason": f"its {deco['decoration']} decoration is not built: {deco['reason']}"}
        rows.append({"component": cid, "name": c.get("name"), "kind": c.get("kind"), **o, "parts": parts,
                     "visibility": c.get("visibility") or "visible"})
    counts = {s: sum(r["status"] == s for r in rows) for s in COVERAGE}
    added = [b["id"] for b in built if not b.get("spec") and b["kind"] not in ("inlay",)]
    return {"version": 1, "components": rows, "counts": counts, "detected": len(rows), "built": len(built),
            "inferredParts": added, "truncated": bool(analysis.get("truncated")),
            **({"note": "The photo reading listed more components than it could return; some may be missing."} if analysis.get("truncated") else {})}


HARDWARE_KINDS = ("handle", "knob")
TRIM_KINDS = ("plinth", "crown_trim")  # a trim often has its own finish: never folded into a panel's group
GROUP_AB, GROUP_L = 8.0, 12.0  # reading colours this close in hue (a*b*) and lightness: one physical finish (a vision colour's lightness varies ~±8 with the light; a two-tone design differs more)


def _lab1(rgb: list[float]) -> np.ndarray:
    import cv2

    return cv2.cvtColor(np.uint8([[[int(round(v * 255)) for v in rgb]]]), cv2.COLOR_RGB2LAB)[0, 0].astype(float) * [100 / 255, 1, 1] - [0, 128, 128]


def material_groups(built: list[dict[str, Any]], fallbacks: list[dict[str, Any]]) -> None:
    """Parts sharing one physical finish keep one colour. The reliable samples (a front face seen straight, enough
    clean pixels: a door, a panel) anchor a group; a part whose own sample is weak (a side edge-on in shadow, a thin
    frame ring around a mirror, a part not seen) joins the anchor whose READING colour matches its own (same class,
    a*b* within GROUP_AB, lightness within GROUP_L: lighting changes lightness more than hue) and takes its colour.
    Different finishes stay different: two reliable samples are never merged, trims keep their own, hardware, mirrors
    and glass are physical. Each part keeps its own material in the editor; `group` records the shared finish."""
    def weak(b):
        return not b["front_sample"] or b["kind"] == "door_frame" or (b["material"].get("confidence") or 0) < 0.5

    special = lambda b: b.get("hardware") or b.get("emissive") or b["kind"] in HARDWARE_KINDS + TRIM_KINDS + ("mirror", "glass", "inlay", "hanging_rail", "track", "led_strip") \
        or b["material"].get("class") in ("metal", "mirror", "glass")  # noqa: E731
    anchors = [b for b in built if not special(b) and not weak(b) and b.get("said")]
    for b in built:
        b["material"]["group"] = b["id"]
        if special(b) or not weak(b) or not b.get("said"):
            continue
        mine = _lab1(b["said"])
        near = [(np.hypot(*(_lab1(a["said"])[1:] - mine[1:])), a) for a in anchors
                if a["material"].get("class") == b["material"].get("class") and abs(_lab1(a["said"])[0] - mine[0]) <= GROUP_L]
        near = [(d, a) for d, a in near if d <= GROUP_AB]
        if not near:
            continue
        a = min(near, key=lambda t: t[0])[1]
        b["colour"], b["texture"] = list(a["colour"]), a.get("texture")
        b["material"].update(source="material group", group=a["id"], reason=f"same finish as {a['name']}")
        for f in fallbacks:
            if f["component"] == b["id"]:
                f.update(used="material group", reason=f"same finish as {a['name']}")


def measure_hardware(analysis: dict[str, Any], details: dict[str, Any], rgb: np.ndarray) -> dict[str, Any]:
    """Each handle the reading lists, found and measured on its owner's straightened face in the photo (photo_tools.
    find_bar): its exact place, length, orientation, thickness when the photo resolves it, and its own colour. Only
    hardware the reading lists is measured (a reflection in a mirror is never taken for a handle); panes and excluded
    regions are masked out of the search. No extra AI call."""
    import copy

    import cv2

    analysis = copy.deepcopy(analysis)
    comps = analysis.get("components") or []
    by_id = {c["id"]: c for c in comps}
    obj = details.get("bbox")
    h, w = rgb.shape[:2]
    for c in comps:
        if assembly.kind_of(c) not in HARDWARE_KINDS and not any(x in _words(c) for x in HANDLE_WORDS):
            continue
        owner_id = c.get("assembly") or next((r.get("target") for r in c.get("relations") or [] if r.get("type") in ("attached_to", "on")), None)
        owner = by_id.get(owner_id or "")
        quad = materials.quad_of(owner, obj) if owner else None
        if not quad:
            continue
        mask = np.full((h, w), 255, np.uint8)
        for o in comps:  # panes of the owner and everything excluded: never searched for a handle
            if o is not c and (o.get("assembly") == owner_id and assembly.kind_of(o) in ("mirror", "glass")):
                q = materials.quad_of(o, obj)
                if q:
                    cv2.fillPoly(mask, [np.array([[p[0] * w, p[1] * h] for p in q], np.int32)], 0)
        for e in analysis.get("exclusions") or []:
            cv2.fillPoly(mask, [np.array([[p[0] * w, p[1] * h] for p in e["quad"]], np.int32)], 0)
        face, valid = materials.rectify(rgb, mask, quad)
        declared = str(c.get("hardwareType") or "").lower()
        expect = "knob" if "knob" in declared or assembly.kind_of(c) == "knob" else ("horizontal" if "horizontal" in declared else "vertical" if "vertical" in declared or "bar" in declared else None)
        found = photo_tools.find_bar(face, valid, expect)
        if not found:
            continue
        fh, fw = face.shape[:2]
        x0, y0, x1, y1 = found["rect"]
        src = np.array([[0, 0], [fw - 1, 0], [fw - 1, fh - 1], [0, fh - 1]], np.float32)
        dst = np.array([[p[0] * w, p[1] * h] for p in quad], np.float32)
        M = cv2.getPerspectiveTransform(src, dst)  # the face back into the image
        corners = np.array([[[x0 * fw, y0 * fh], [x1 * fw, y0 * fh], [x1 * fw, y1 * fh], [x0 * fw, y1 * fh]]], np.float32)
        img_pts = cv2.perspectiveTransform(corners, M)[0]
        c["quad"] = [[float(p[0] / w), float(p[1] / h)] for p in img_pts]
        c["assembly"] = c.get("assembly") or owner_id
        short_px = min((x1 - x0) * fw, (y1 - y0) * fh)
        c["measured"] = {"orientation": found["orientation"], "aspect": found["aspect"], "colour": found["colour"], "pixels": found["pixels"],
                         "shortPx": round(float(short_px), 1), "confidence": found["confidence"], "owner": owner_id}
    return analysis


MOVING_KINDS = ("door", "sliding_door", "drawer_front", "door_frame")


def motions(built: list[dict[str, Any]], assemblies: list[dict[str, Any]], size: tuple[float, float, float],
            layout: dict[str, Any] | None = None) -> dict[str, Any]:
    """One movement per movable assembly (a door, a drawer, a mirrored door: its frame moves and its pane, decorations
    and hardware go with it), written at build time.

    What the photo does not show clearly is filled with a sensible, editable default and recorded as a NOTE, never as an
    issue (an issue disables the movement in the editor): an unknown hinge is taken from the handle (the hinge is on the
    other side), else from the door's place in its row (a pair of doors opens from the seam between them). A door the
    reading saw but gave no motion still opens when it is clearly a door, with that note."""
    W, H, D = size
    whole = ([-W / 2, 0.0, -D / 2], [W / 2, H, D / 2])
    asm = {a["id"]: a for a in assemblies}
    movers = [b for b in built if b.get("mover_of")]
    hinged_row = sorted([b for b in movers if b["kind"] in ("door", "door_frame")], key=lambda b: b["lo"][0])
    entries, uncertain = [], []
    for b in movers:
        owner = b["mover_of"]
        spec = asm.get(owner, {}).get("spec") or b.get("spec") or {}
        motion = dict(spec.get("motion") or {})
        notes: list[str] = []
        kind = (asm.get(owner) or {}).get("kind") or b["kind"]
        if motion.get("type") in (None, "none"):
            # A door the reading confidently says is fixed stays fixed; an unclear one gets a usual, editable movement.
            if kind not in ("door", "sliding_door", "drawer_front") or float(motion.get("confidence") or 0) >= 0.6:
                continue
            motion = {"type": "slide" if kind in ("sliding_door", "drawer_front") else "rotate", "confidence": 0.2}
            notes.append("The photo does not show how it opens: a usual movement for its kind is set; change it if needed.")
        follow = [o["id"] for o in built if o is not b and (o.get("assembly") == owner and owner in asm or o.get("host") in (b["id"], owner))]
        if motion["type"] == "rotate" and motion.get("hinge") in (None, "none"):
            handles = [o for o in built if o["id"] in follow and o["kind"] in ("handle", "knob")]
            cx = (b["lo"][0] + b["hi"][0]) / 2
            if handles:
                hx = (handles[0]["lo"][0] + handles[0]["hi"][0]) / 2
                motion["hinge"] = "left" if hx > cx else "right"
                notes.append("Hinge side taken from the handle (the hinge is opposite it).")
            else:
                i = hinged_row.index(b) if b in hinged_row else -1
                left_n = hinged_row[i - 1] if i > 0 else None
                right_n = hinged_row[i + 1] if 0 <= i < len(hinged_row) - 1 else None
                has_handle = lambda d: any(o.get("host") in (d["id"], d.get("mover_of")) or (o.get("assembly") == d.get("mover_of") and o["kind"] in ("handle", "knob")) for o in built)  # noqa: E731
                # Two handleless doors side by side open from the seam between them: each hinges on its outer edge.
                if right_n is not None and not has_handle(right_n) and (left_n is None or has_handle(left_n) or i % 2 == (1 if hinged_row and has_handle(hinged_row[0]) else 0)):
                    motion["hinge"] = "left"
                elif left_n is not None and not has_handle(left_n):
                    motion["hinge"] = "right"
                else:
                    motion["hinge"] = "left" if cx < 0 else "right"
                notes.append("Hinge side not visible: set from the door's place in its row.")
        chosen = motion.get("direction") not in (None, "none", "front")
        if motion["type"] == "slide" and not chosen:
            motion["direction"] = "front" if kind == "drawer_front" or b["kind"] == "drawer_front" else "right" if (b["lo"][0] + b["hi"][0]) / 2 < 0 else "left"
        if motion["type"] == "slide" and motion["direction"] in ("left", "right"):
            free = _slide_room(b, built, W)
            if not chosen and free[motion["direction"]] < 0.05 <= free["left" if motion["direction"] == "right" else "right"]:
                motion["direction"] = "left" if motion["direction"] == "right" else "right"
            travel = min((b["hi"][0] - b["lo"][0]) - 0.04, free[motion["direction"]])
            if travel < 0.05:
                notes.append("Its track leaves almost no room to slide: a short travel is set.")
            motion["travel"] = max(0.05, travel) / W
        elif motion["type"] == "slide" and b.get("travel_max"):
            motion["travel"] = float(b["travel_max"]) / D  # a drawer runs out on its box, not past it
        entry = animation._entry({"id": b["id"], "box": [b["lo"].tolist(), b["hi"].tolist()]}, motion, whole, spec.get("name") or b["name"], spec.get("nameAr") or None, "assembly")
        entry["follow"] = follow
        notes += [i for i in entry["issues"] if not i.startswith("The hinge side was not detected")]
        entry["issues"] = []  # nothing here is a defect: the movement is set, editable, and checked for collisions
        entry["notes"] = notes
        entry["enabled"] = True
        if motion.get("openFraction") is not None:  # as photographed (a door half open): kept apart, the model stays closed
            entry["authored"] = {"openFraction": round(float(np.clip(motion["openFraction"], 0, 1)), 3), "source": "photo"}
        if b.get("track") is not None:
            entry["track"] = b["track"]
        if float(motion.get("confidence") or 0) < 0.4 or notes:
            entry["uncertain"] = True
            uncertain.append(entry["label"])
        entries.append(entry)
    return {"version": 1, "movable": bool(entries), "animations": entries, "flagged": [], "source": "assembly", "authoritative": True,
            **({"uncertain": uncertain} if uncertain else {})}


def _slide_room(b: dict[str, Any], built: list[dict[str, Any]], W: float) -> dict[str, float]:
    """How far a sliding door can run each way on its own track: to the next door on the same track or the end of
    the track (doors on other tracks pass it)."""
    tracks = [o for o in built if o["kind"] == "track"]
    x0 = min((float(o["lo"][0]) for o in tracks), default=-W / 2)
    x1 = max((float(o["hi"][0]) for o in tracks), default=W / 2)
    same = [o for o in built if o is not b and o.get("mover_of") and o.get("track") is not None and o.get("track") == b.get("track")]
    lo, hi = float(b["lo"][0]), float(b["hi"][0])
    left = lo - max([x0] + [float(o["hi"][0]) for o in same if float(o["hi"][0]) <= lo + 0.01])
    right = min([x1] + [float(o["lo"][0]) for o in same if float(o["lo"][0]) >= hi - 0.01]) - hi
    return {"left": max(0.0, left), "right": max(0.0, right)}


def line_bands(spec_by_id: dict[str, dict[str, Any]], rgb: np.ndarray, obj: list[float]) -> dict[str, dict[str, Any]]:
    """Where the photo shows the flutes / grooves the reading names, per component; a component whose own crop shows
    none takes the band of a sibling with the same decoration and size (three doors fluted alike)."""
    found: dict[str, dict[str, Any]] = {}
    lined = [c for c in spec_by_id.values() if c.get("decoration") in ("fluted", "grooved") and c.get("box")]
    for c in lined:
        rect = _rect(obj, c["box"], (rgb.shape[1], rgb.shape[0]))
        band = photo_tools.pattern_band(photo_tools.rectified(rgb, rect)[0]) if rect else None
        if band:
            found[c["id"]] = band
    for c in lined:
        if c["id"] in found:
            continue
        w, h = c["box"][2] - c["box"][0], c["box"][3] - c["box"][1]
        twin = next((found[o["id"]] for o in lined if o["id"] in found and o.get("decoration") == c.get("decoration")
                     and abs((o["box"][2] - o["box"][0]) - w) <= 0.15 * w and abs((o["box"][3] - o["box"][1]) - h) <= 0.15 * h), None)
        if twin:
            found[c["id"]] = {**twin, "fromSibling": True}
    return found


def photo_faces(analysis: dict[str, Any], details: dict[str, Any], rgb: np.ndarray) -> dict[str, Any]:
    """The photo's decoration lines and finish areas on a component's straightened face (services/decor.py), its
    mounted hardware, panes and the reading's excluded regions masked out; each face straightened once."""
    from app.services import decor

    comps = analysis.get("components") or []
    obj = details.get("bbox")
    faces: dict[str, Any] = {}

    def face(spec: dict[str, Any]):
        sid = spec.get("id")
        if sid not in faces:
            quad = materials.quad_of(spec, obj) if spec.get("quad") else None
            mounted = [o for o in comps if o is not spec and (o.get("assembly") == sid or any(r.get("target") == sid for r in o.get("relations") or []))
                       and (assembly.kind_of(o) in HARDWARE_KINDS + ("mirror", "glass") or any(w in _words(o) for w in HANDLE_WORDS))]
            excl = [{"quad": q} for q in (materials.quad_of(o, obj) for o in mounted) if q] + list(analysis.get("exclusions") or [])
            f, valid = decor.face_of(rgb, quad, excl) if quad else (None, None)
            faces[sid] = {"face": f, "valid": valid, "lines": decor.detect(f, valid) if f is not None else []}
        return faces[sid]

    return {"lines": lambda spec: face(spec)["lines"],
            "regions": lambda spec, lines: decor.finishes(face(spec)["face"], face(spec)["valid"], lines) if face(spec)["face"] is not None else None}


def _relative(colour: list[float], rgb: list[float], ref: list[float]) -> list[float]:
    """A finish area's colour: the part's sampled colour scaled as the photo's area differs from the whole face."""
    return [float(np.clip(c * (a + 0.02) / (r + 0.02), 0, 1)) for c, a, r in zip(colour, rgb, ref)]


def pending_components(analysis: dict[str, Any], details: dict[str, Any], rgb: np.ndarray, size: tuple[float, float, float]) -> list[dict[str, Any]]:
    """The complex parts, each with its box in the model (placed like any other part: its perspective-corrected front
    rectangle, its role's depth), and its cutout from the original photo for the mesh provider."""
    W, H, D = size
    quad = assembly.front_quad(analysis, details)
    Hm = assembly.homography(quad) if quad else None
    obj = details.get("bbox") or [0, 0, 1, 1]
    mask = photo_tools.silhouette(rgb, obj)
    complex_comps = [c for c in analysis.get("components") or [] if is_complex(c) and (c.get("box") or c.get("quad")) and c.get("visibility") != "inferred"]
    placed = assembly._loose(complex_comps, lambda c: assembly.front_rect(c, Hm, obj), W, H, D)
    out = []
    for p in placed:
        c = p["spec"]
        if c.get("quad"):
            xs, ys = [q[0] for q in c["quad"]], [q[1] for q in c["quad"]]
            rect = (int(min(xs) * rgb.shape[1]), int(min(ys) * rgb.shape[0]), int(max(xs) * rgb.shape[1]), int(max(ys) * rgb.shape[0]))
        else:
            rect = _rect(obj, c["box"], (rgb.shape[1], rgb.shape[0]))
        if rect is None or rect[2] - rect[0] < 4 or rect[3] - rect[1] < 4:
            continue
        lo, hi = p["lo"], p["hi"]
        out.append({"id": re.sub(r"[^a-z0-9]+", "_", f"{c.get('name') or c['id']}".lower()).strip("_") + "_generated", "specId": c["id"],
                    "name": c.get("name") or c["id"], "nameAr": c.get("nameAr") or None, "decoration": c.get("decoration"),
                    "box": [[round(float(v), 4) for v in lo], [round(float(v), 4) for v in hi]],
                    "relatedTo": [r.get("target") for r in c.get("relations") or [] if r.get("type") in ("attached_to", "on")] + ([c["assembly"]] if c.get("assembly") else []),
                    "group": group_key(c, hi - lo), "status": "pending", "image": photo_tools.cutout(rgb, rect, mask)})
    return out


def _gap(a: list[list[float]], b: list[list[float]]) -> float:
    """The distance between two boxes (0 when they touch or overlap)."""
    d = np.maximum(0, np.maximum(np.subtract(a[0], b[1]), np.subtract(b[0], a[1])))
    return float(np.linalg.norm(d))


def host_of(part: dict[str, Any], components: list[dict[str, Any]], movable: set[str] = frozenset()) -> str | None:
    """The part a generated component is attached to: the one the reading relates it to, when it has one; else the
    FIXED part (never a door, drawer or handle: it would carry the ornament away) it touches or is nearest to."""
    related = [c for c in components if c.get("analysisId") in part.get("relatedTo", [])]
    if related:
        return min(related, key=lambda c: _gap(c["box"], part["box"]))["id"]
    fixed = [c for c in components if c["id"] not in movable and not any(w in _words(c) for w in HANDLE_WORDS)]
    if not fixed:
        return None
    # Touching first; among those touching, the one sharing the most of the part's outline (the top for a crest).
    def overlap(c):
        return float(np.prod(np.maximum(0, np.minimum(c["box"][1], part["box"][1]) - np.maximum(c["box"][0], part["box"][0]))[:2]))
    return min(fixed, key=lambda c: (round(_gap(c["box"], part["box"]), 3), -overlap(c)))["id"]


def _within_face(host: list[list[float]], child: list[list[float]]) -> bool:
    """`child` lies over `host`'s front (x and y overlap ≥ 80%) and in front of its back face."""
    (hx0, hy0, hz0), (hx1, hy1, hz1) = host
    (cx0, cy0, cz0), (cx1, cy1, cz1) = child
    ox, oy = max(0, min(hx1, cx1) - max(hx0, cx0)), max(0, min(hy1, cy1) - max(hy0, cy0))
    return ox >= 0.8 * max(cx1 - cx0, 1e-9) and oy >= 0.8 * max(cy1 - cy0, 1e-9) and cz0 >= hz0


def attach(doc: dict[str, Any], spec_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Each moving part's own mounted parts follow it: a spec relation the geometry confirms, or a small part lying on
    its face. A part is given to one mover only (the smallest face it lies on)."""
    comps = {c["id"]: c for c in doc["components"]}
    by_spec = {c.get("analysisId"): c["id"] for c in doc["components"] if c.get("analysisId")}
    anims = [a for a in (doc.get("animation") or {}).get("animations") or [] if a.get("component") in comps]
    movers = {a["component"] for a in anims}
    owner: dict[str, str] = {}
    for cid, c in comps.items():
        if cid in movers or c.get("estimated"):
            continue
        size = np.subtract(c["box"][1], c["box"][0])
        hosts = [a["component"] for a in anims if _within_face(comps[a["component"]]["box"], c["box"])
                 and np.prod(size[:2]) < 0.5 * np.prod(np.subtract(comps[a["component"]]["box"][1], comps[a["component"]]["box"][0])[:2])]
        spec = spec_by_id.get(c.get("analysisId") or "") or {}
        said = [by_spec.get(r.get("target")) for r in spec.get("relations") or [] if r.get("type") in ("attached_to", "on")]
        agreed = [h for h in hosts if h in said]
        pick = agreed or hosts
        if pick:
            owner[cid] = min(pick, key=lambda h: np.prod(np.subtract(comps[h]["box"][1], comps[h]["box"][0])[:2]))
    for a in anims:
        a["follow"] = sorted({*[f for f in a.get("follow") or [] if f not in owner or owner[f] == a["component"]],
                              *[cid for cid, h in owner.items() if h == a["component"]]})
    doc["attachments"] = owner
    return doc


def validate(doc: dict[str, Any], family: str) -> dict[str, Any]:
    """Structured checks of the built parts. Boxes are closed, flat and straight by construction; what can still be
    wrong is thickness, floating parts, overlaps, a handle on two movers or on none, and pivots off their part."""
    errors, warnings = [], []
    comps = doc["components"]
    board = carpenter.BOARD_CM / 100
    boxes = {c["id"]: (np.array(c["box"][0]), np.array(c["box"][1])) for c in comps}
    movers = {a["component"] for a in (doc.get("animation") or {}).get("animations") or []}
    for c in comps:
        lo, hi = boxes[c["id"]]
        size = hi - lo
        if (size <= 0).any():
            errors.append(f"{c['name']}: has no volume.")
        cls = (c.get("material") or {}).get("class")
        thin = float(size.min())
        if cls not in ("glass", "mirror", "metal") and c.get("kind") not in ("back_panel", "mirror", "glass") and not any(w in _words(c) for w in HANDLE_WORDS) and thin < 0.5 * board:
            warnings.append(f"{c['name']}: {thin * 100:.1f} cm thick, thinner than a board.")
        near = any(o != c["id"] and np.all(lo <= boxes[o][1] + TOUCH) and np.all(boxes[o][0] <= hi + TOUCH) for o in boxes)
        if not near and len(comps) > 1 and c["id"] not in movers:  # a door or drawer hangs on hinges / runners
            errors.append(f"{c['name']}: floats, touching no other part.")
    followers: dict[str, list[str]] = {}
    for a in (doc.get("animation") or {}).get("animations") or []:
        for f in a.get("follow") or []:
            followers.setdefault(f, []).append(a["component"])
        if a.get("type") == "rotation" and a.get("pivot") and a["component"] in boxes:
            lo, hi = boxes[a["component"]]
            if not np.all((np.array(a["pivot"]) >= lo - 0.01) & (np.array(a["pivot"]) <= hi + 0.01)):
                errors.append(f"{a.get('label')}: its hinge pivot is off the part.")
    for cid, hosts in followers.items():
        if len(hosts) > 1:
            errors.append(f"{cid}: moves with {len(hosts)} parts ({', '.join(hosts)}).")
    for c in comps:
        if any(w in _words(c) for w in HANDLE_WORDS) and c["id"] not in followers and any(_within_face(next(x["box"] for x in comps if x["id"] == m), c["box"]) for m in movers):
            errors.append(f"{c['name']}: lies on a moving part but does not move with it.")
    estimated = [c["name"] for c in comps if c.get("estimated")]
    if estimated:
        warnings.append(f"Estimated, not seen in the photo: {', '.join(estimated)}.")
    return {"ok": not errors, "errors": errors, "warnings": warnings, "confidence": "measured" if doc.get("scaleKnown") else "estimated",
            "checks": ["volume", "thickness", "floating", "handle ownership", "pivots"], "furniture": family}


# ---- the visual correction loop: build, compare with the photo, adjust the assembly, keep the best ----

MAX_ROUNDS = 2  # each round is one deterministic rebuild (about a second): never a regeneration, never an AI call
CORRECTION_OPS = ("remove", "front_extent", "plinth_height", "frame_border", "recolour",
                  # structural: the assembly graph itself
                  "compartment_boundary", "divider_endpoint", "shelf_span", "shelf_height", "drawer_position", "reassign",
                  "add_component", "sliding_coverage", "decoration_path", "material_region")
RECT_OPS = ("front_extent", "compartment_boundary", "shelf_height", "drawer_position", "sliding_coverage")
ADDABLE = ("shelf", "divider", "drawer_front", "hanging_rail", "led_strip", "handle", "knob")


def _rect_ok(r) -> bool:
    return isinstance(r, list) and len(r) == 4 and all(isinstance(v, (int, float)) and -0.05 <= v <= 1.05 for v in r) and r[0] < r[2] and r[1] < r[3]


def check_correction(c: dict[str, Any], ids: set[str]) -> dict[str, Any] | None:
    """A correction reduced to its well-formed fields, or None (unknown operation or part, values out of range).
    The one gate for the visual check's own corrections and a vision review's."""
    if not isinstance(c, dict) or c.get("op") not in CORRECTION_OPS:
        return None
    op, cid = c["op"], c.get("component")
    if op == "add_component":
        ok = isinstance(cid, str) and re.fullmatch(r"[a-z0-9_]{2,48}", cid) is not None and cid not in ids and c.get("kind") in ADDABLE and _rect_ok(c.get("rect"))
    elif cid not in ids:
        return None
    elif op == "remove":
        ok = c.get("kind") in ("crown_trim", "plinth")
    elif op in RECT_OPS:
        ok = _rect_ok(c.get("rect")) and (op != "sliding_coverage" or c.get("track") is None or c["track"] in (0, 1, 2))
    elif op == "plinth_height":
        ok = isinstance(c.get("height"), (int, float)) and 0 < c["height"] < 0.3
    elif op == "frame_border":
        ok = isinstance(c.get("border"), (int, float)) and 0 <= c["border"] <= 0.15
    elif op == "recolour":
        ok = _hex(c.get("color")) is not None
    elif op in ("divider_endpoint", "shelf_span"):
        ok = isinstance(c.get("endsAt"), list) and 0 < len(c["endsAt"]) <= 2 and all(x is None or x in ids for x in c["endsAt"])
    elif op == "reassign":
        ok = any(isinstance(c.get(k), str) and c[k] for k in ("compartment", "assembly", "host"))
    elif op == "decoration_path":
        ok = isinstance(c.get("decorations"), list) and 0 < len(c["decorations"]) <= 12
    elif op == "material_region":
        ok = isinstance(c.get("materialRegions"), list) and 0 < len(c["materialRegions"]) <= 8
    else:
        ok = False
    if not ok:
        return None
    keep = ("op", "component", "kind", "rect", "height", "border", "color", "reason", "endsAt", "compartment", "assembly", "host", "track", "name",
            "decorations", "materialRegions", "full_height")
    return {k: v for k, v in c.items() if k in keep}


def apply_corrections(analysis: dict[str, Any], corrections: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """A copy of the reading with structured corrections applied (visual_check.check_design, or a validated vision
    review): measured overrides the assembly reads (frontRect, border, design), never free-form geometry. Unknown
    operations or components are ignored and returned as rejected."""
    import copy

    out = copy.deepcopy(analysis)
    comps = {c["id"]: c for c in out.get("components") or []}
    design = out.setdefault("design", {})
    applied = []
    for c in corrections:
        op, cid = c.get("op"), c.get("component")
        target = comps.get(cid or "") or comps.get(str(cid or "").split("__")[0])  # a piece of a split board: its board
        if op in ("compartment_boundary", "shelf_height", "drawer_position") and target is not None and _rect_ok(c.get("rect")):
            target["frontRect"] = [float(np.clip(v, -0.02, 1.02)) for v in c["rect"]]
        elif op == "sliding_coverage" and target is not None and _rect_ok(c.get("rect")):
            target["frontRect"] = [float(np.clip(v, -0.02, 1.02)) for v in c["rect"]]
            if c.get("track") is not None:
                target["track"] = int(c["track"])
        elif op in ("divider_endpoint", "shelf_span") and target is not None and c.get("endsAt"):
            target["endsAt"] = [x if x in comps else None for x in c["endsAt"]]
        elif op == "reassign" and target is not None:
            for k in ("compartment", "assembly"):
                if c.get(k):
                    target[k] = c[k]
            if c.get("host"):
                target["relations"] = [r for r in target.get("relations") or [] if r.get("type") not in ("attached_to", "on")] + [{"type": "attached_to", "target": c["host"]}]
        elif op == "add_component" and target is None and cid and _rect_ok(c.get("rect")) and c.get("kind") in ADDABLE:
            new = {"id": cid, "name": c.get("name") or cid.replace("_", " "), "kind": c["kind"], "frontRect": [float(v) for v in c["rect"]],
                   "visibility": "visible", "confidence": 0.5, "evidence": "visual correction", "relations": []}
            if c.get("compartment"):
                new["compartment"] = c["compartment"]
            out["components"].append(new)
            comps[cid] = new
        elif op == "decoration_path" and target is not None and c.get("decorations"):
            from pydantic import ValidationError

            from app.services.mesh_analysis import Decoration

            decos = []
            for d in c["decorations"]:
                try:
                    decos.append(Decoration.model_validate(d).model_dump(exclude_none=True))
                except ValidationError:  # a malformed path is dropped, the rest kept
                    continue
            if not decos:
                continue
            target["decorations"] = decos
        elif op == "material_region" and target is not None and c.get("materialRegions"):
            from pydantic import ValidationError

            from app.services.mesh_analysis import MaterialRegion

            regions = []
            for r in c["materialRegions"]:
                try:
                    regions.append(MaterialRegion.model_validate(r).model_dump(exclude_none=True))
                except ValidationError:
                    continue
            if not regions:
                continue
            target["materialRegions"] = regions
        elif op == "remove":
            kind = c.get("kind") or (target or {}).get("kind")
            if kind == "crown_trim":
                design["topTrim"] = {"type": "none", "height": 0, "confidence": 1.0, "evidence": "visual correction: not in the photo"}
            elif kind == "plinth":
                design["base"] = {"type": "none", "height": 0, "confidence": 1.0, "evidence": "visual correction: not in the photo"}
            else:
                continue  # only invented trims are removed automatically; a listed part is the reading's to drop
            if target is not None:
                out["components"] = [x for x in out["components"] if x["id"] != cid]
        elif op == "front_extent" and target is not None and len(c.get("rect") or []) == 4:
            rect = [float(np.clip(v, -0.02, 1.02)) for v in c["rect"]]
            target["frontRect"] = rect
            if target.get("assembly") in comps and comps[target["assembly"]].get("logical"):
                comps[target["assembly"]]["frontRect"] = rect  # the door assembly is what is placed
            if c.get("full_height", True):
                design["doors"] = {**(design.get("doors") or {}), "fullHeight": rect[1] < 0.02 and rect[3] > 0.95, "confidence": 0.6}
        elif op == "plinth_height" and target is not None and 0 < float(c.get("height") or 0) < 0.3:
            target["frontRect"] = [0.0, 1.0 - float(c["height"]), 1.0, 1.0]
        elif op == "frame_border" and target is not None and float(c.get("border") if c.get("border") is not None else -1) >= 0:
            target["border"] = float(c["border"])
        elif op == "recolour" and target is not None and _hex(c.get("color")):
            target["colorOverride"] = c["color"]
        else:
            continue
        applied.append(c)
    return out, applied


def _score(vc: dict[str, Any]) -> float:
    """How closely the model matches its photo: part overlap, the reference-view outline, fewer discrepancies, and
    the assembly graph against the reading's (a component missing costs more than a board the photo implies)."""
    sil = (vc.get("silhouette") or {}).get("iou") or 0.0
    graph = vc.get("structure") or {}
    structural = 0.05 * len(graph.get("missing") or []) + 0.01 * len(graph.get("unexpected") or []) \
        + 0.03 * sum(1 for e in graph.get("ends") or [] if not e["agrees"])
    return float(vc.get("meanIoU") or 0.0) + 0.5 * sil - 0.03 * len(vc.get("issues") or []) - structural


def _candidate(photo: bytes, spec_doc: dict[str, Any], category, kind, mode, size) -> tuple[bytes | None, dict[str, Any], dict[str, Any] | None]:
    from app.services import model_validation, visual_check

    glb, doc = build(photo, spec_doc, category, kind, mode, size)
    if glb is None:
        return None, doc, None
    images = doc.pop("_pendingImages", {})
    glb, doc = model_validation.validate_and_repair(glb, doc)
    doc["_pendingImages"] = images
    vc = visual_check.compare(glb, photo, doc)
    vc.pop("_images", None)
    return glb, doc, vc


def _acceptable(new: dict[str, Any], old: dict[str, Any]) -> str | None:
    """Why a corrected build may not replace the current one (None: it may): no new geometry error, every movable
    part still moves, every part the current one had (bar a removed invented trim) kept under its id."""
    if len((new.get("validation") or {}).get("errors") or []) > len((old.get("validation") or {}).get("errors") or []):
        return "it introduced geometry errors"
    enabled = lambda d: {a["component"] for a in (d.get("animation") or {}).get("animations") or [] if a.get("enabled")}  # noqa: E731
    if not enabled(old) <= enabled(new):
        return "a door or drawer stopped moving"
    gone = {c["id"] for c in old["components"]} - {c["id"] for c in new["components"]}
    if any(next(c for c in old["components"] if c["id"] == g).get("kind") not in ("crown_trim", "plinth") for g in gone):
        return "it lost a part"
    return None


def refine(photo: bytes, spec_doc: dict[str, Any], category, kind, mode, size, current: tuple[bytes, dict[str, Any], dict[str, Any]],
           corrections: list[dict[str, Any]], source: str) -> tuple[tuple[bytes, dict[str, Any], dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """One correction round: the corrections applied to the reading, the model rebuilt and compared again; kept only
    when it matches the photo better and breaks nothing. ((glb, doc, check), spec used, round log)."""
    ids = {c["id"] for c in spec_doc["analysis"].get("components") or []} | {c["id"] for c in current[1].get("components") or []}
    analysis, applied = apply_corrections(spec_doc["analysis"], [v for v in (check_correction(c, ids) for c in corrections) if v])
    log: dict[str, Any] = {"source": source, "corrections": applied, "before": round(_score(current[2]), 3)}
    if not applied:
        return current, spec_doc, {**log, "accepted": False, "reason": "nothing applicable"}
    trial = {**spec_doc, "analysis": analysis}
    glb, doc, vc = _candidate(photo, trial, category, kind, mode, size)
    if glb is None:
        return current, spec_doc, {**log, "accepted": False, "reason": doc.get("reason") or "it could not be rebuilt"}
    log["after"] = round(_score(vc), 3)
    why = _acceptable(doc, current[1]) or (None if _score(vc) > _score(current[2]) + 1e-3 else "it did not match the photo better")
    if why:
        return current, spec_doc, {**log, "accepted": False, "reason": why}
    return (glb, doc, vc), trial, {**log, "accepted": True}


def build_corrected(photo: bytes, spec_doc: dict[str, Any] | None, category: str | None, kind: str | None, mode: str = "hybrid",
                    size: tuple[float | None, float | None, float | None] = (None, None, None),
                    rounds: int = MAX_ROUNDS) -> tuple[bytes | None, dict[str, Any]]:
    """build(), then up to `rounds` deterministic corrections from the comparison with the photo (an invented crown
    removed, a door's height restored, a plinth or a mirror frame resized), each kept only when it improves the match
    without breaking geometry or movement. The best model is returned with its check and the rounds' log
    (doc["visualCorrection"]); a discrepancy left over is recorded there as a note, never a blocker."""
    if not spec_doc:
        return build(photo, spec_doc, category, kind, mode, size)
    glb, doc, vc = _candidate(photo, spec_doc, category, kind, mode, size)
    if glb is None:
        return None, doc
    current, spec, log = (glb, doc, vc), spec_doc, []
    for _ in range(rounds):
        todo = current[2].get("corrections") or []
        if not todo:
            break
        current, spec, entry = refine(photo, spec, category, kind, mode, size, current, todo, "visual check")
        log.append(entry)
        if not entry["accepted"]:
            break
    glb, doc, vc = current
    doc["visualCheck"] = vc
    doc["visualCorrection"] = {"rounds": log, "maxRounds": rounds, "remaining": vc.get("issues") or []}
    if spec is not spec_doc:
        doc["analysis"] = spec["analysis"]  # the corrected reading: a later rebuild starts from it
    return glb, doc
