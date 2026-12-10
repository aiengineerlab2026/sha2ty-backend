"""Printed room names and dimensions from a floor plan, plus scale calibration. No LLMs.

OCR always runs on the ORIGINAL image (independent of wall detection), on a few variants
(original, 2x upscale, rotated 90° for vertical labels); results are merged by overlap,
keeping the higher-confidence reading, and mapped back to original pixel coordinates.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

logger = logging.getLogger(__name__)

FT = 0.3048
INCH = 0.0254

# (needle, display name, kind). Needles are matched on folded text (lowercase, accents removed). A display name of
# None keeps the name as printed ("Séjour", "Chambre 2", "WC"): English labels get their usual short names.
ROOM_NAMES = (
    ("living room", "Living Room", "living"),
    ("living", "Living Room", "living"),
    ("family", "Family Room", "living"),
    ("dining", "Dining", "dining"),
    ("kitchen", "Kitchen", "kitchen"),
    ("master bedroom", "Master Bedroom", "bedroom"),
    ("bedroom", "Bedroom", "bedroom"),
    ("bed room", "Bedroom", "bedroom"),
    ("bathroom", "Bathroom", "bathroom"),
    ("bath", "Bathroom", "bathroom"),
    ("wc", None, "bathroom"),
    ("powder", "Bathroom", "bathroom"),
    ("patio", "Patio", "patio"),
    ("deck", "Patio", "patio"),
    ("balcony", "Balcony", "patio"),
    ("terrace", "Terrace", "patio"),
    ("garden", "Garden", "patio"),
    ("closet", "Closet", "closet"),
    ("wardrobe", "Closet", "closet"),
    ("laundry", "Laundry", "laundry"),
    ("hall", "Hall", "hall"),
    ("foyer", "Foyer", "hall"),
    ("entry", "Entry", "hall"),
    ("stair", "Stairs", "stairs"),
    ("garage", "Garage", "garage"),
    ("office", "Office", "room"),
    ("study", "Study", "room"),
    # French architectural labels.
    ("salle a manger", None, "dining"),
    ("salle de bain", None, "bathroom"),
    ("salle d eau", None, "bathroom"),
    ("sdb", None, "bathroom"),
    ("toilettes", None, "bathroom"),
    ("sejour", None, "living"),
    ("salon", None, "living"),
    ("cuisine", None, "kitchen"),
    ("suite parentale", None, "bedroom"),
    ("chambre", None, "bedroom"),
    ("degagement", None, "hall"),
    ("couloir", None, "hall"),
    ("circulation", None, "hall"),
    ("entree", None, "hall"),
    ("palier", None, "hall"),
    ("escalier", None, "stairs"),
    ("terrasse", None, "patio"),
    ("balcon", None, "patio"),
    ("loggia", None, "patio"),
    ("jardin", None, "patio"),
    ("dressing", None, "closet"),
    ("placard", None, "closet"),
    ("rangement", None, "closet"),
    ("cellier", None, "laundry"),
    ("buanderie", None, "laundry"),
    ("bureau", None, "room"),
    # Arabic.
    ("غرفة نوم", None, "bedroom"),
    ("نوم", None, "bedroom"),
    ("ريسبشن", None, "living"),
    ("معيشة", None, "living"),
    ("صالة", None, "living"),
    ("سفرة", None, "dining"),
    ("مطبخ", None, "kitchen"),
    ("حمام", None, "bathroom"),
    ("بلكونة", None, "patio"),
    ("شرفة", None, "patio"),
    ("ممر", None, "hall"),
    ("طرقة", None, "hall"),
    ("مكتب", None, "room"),
)

# Normalise the many glyphs OCR and drawings use for feet, inches and "by".
_GLYPHS = str.maketrans({"’": "'", "‘": "'", "`": "'", "´": "'", "′": "'", "”": '"', "“": '"', "″": '"', "×": "x", "✕": "x", "*": "x", "X": "x", "–": "-", "—": "-"})

_FT_IN = re.compile(
    r"""^\s*
    (?P<ft>\d+(?:\.\d+)?)\s*(?:ft\.?|feet|foot|')
    \s*-?\s*
    (?:(?P<inch>\d+(?:\.\d+)?)\s*(?:in\.?|inch(?:es)?|"|'')?)?
    \s*$""",
    re.IGNORECASE | re.VERBOSE,
)
_INCH = re.compile(r'^\s*(?P<v>\d+(?:\.\d+)?)\s*(?:in\.?|inch(?:es)?|"|\'\')\s*$', re.IGNORECASE)
_METRIC = re.compile(r"^\s*(?P<v>\d+(?:[.,]\d+)?)\s*(?P<u>mm|cm|m|meters?|metres?|متر|سم)\s*$", re.IGNORECASE)
_BARE = re.compile(r"^\s*(?P<v>\d+(?:[.,]\d+)?)\s*$")
# "12 6" — OCR lost both marks of 12'6"
_FT_IN_BARE = re.compile(r"^\s*(?P<ft>\d{1,2})\s+(?P<inch>\d{1,2})\s*$")
_PAIR = re.compile(r"\s*(?:x|by)\s*", re.IGNORECASE)


@dataclass
class OcrBox:
    text: str
    x: float
    y: float
    width: float
    height: float
    score: float = 1.0
    rotated: bool = False


@dataclass
class Dimension:
    a: float  # metres
    b: float
    unit: str  # "ft" | "m" | "unknown"
    uncertain: bool
    text: str


@dataclass
class OcrMeasurement:
    text: str
    meters: float
    unit: str
    x: float
    y: float
    width: float
    height: float
    pair: tuple[float, float] | None = None
    label: str | None = None
    uncertain: bool = False
    area_m2: float | None = None


def normalize(text: str) -> str:
    return text.translate(_GLYPHS).replace("''", '"')


def parse_length(token: str) -> tuple[float, str, bool] | None:
    """One length → (metres, unit, uncertain). None when it is not a length."""
    t = normalize(token).strip().strip(",;")
    if not t:
        return None
    if m := _FT_IN.match(t):
        return float(m["ft"]) * FT + float(m["inch"] or 0) * INCH, "ft", False
    if m := _METRIC.match(t):
        v = float(m["v"].replace(",", "."))
        u = m["u"].lower()
        if u == "mm":
            return v / 1000, "m", False
        if u in ("cm", "سم"):
            return v / 100, "m", False
        return v, "m", False
    if m := _FT_IN_BARE.match(t):
        if float(m["inch"]) < 12:
            return float(m["ft"]) * FT + float(m["inch"]) * INCH, "ft", True
    if m := _INCH.match(t):
        return float(m["v"]) * INCH, "in", False
    if m := _BARE.match(t):
        if re.fullmatch(r"\d{1,3},\d{3}", m["v"]):
            return float(m["v"].replace(",", "")), "unknown", True  # "1,500": a thousands separator
        if "," in m["v"]:
            return float(m["v"].replace(",", ".")), "m", True  # "4,20": a decimal comma is a European drawing, metres
        return float(m["v"]), "unknown", True
    return None


def parse_dimension(text: str, drawing_unit: str | None = None) -> Dimension | None:
    """'13'x 12'', '12'6" x 10'', '13 × 12', '4m x 3m', '12 6 × 10"' (OCR-mangled) → Dimension."""
    t = normalize(text)
    # Keep only the dimension part of "Bedroom 13'x12'"
    m = re.search(r"\d[\d\s'\".,\-]*(?:ft|feet|in|m|cm|mm)?\s*(?:x|by)\s*\d[\d\s'\".,\-]*(?:ft|feet|in|m|cm|mm)?", t, re.IGNORECASE)
    if not m:
        return None
    parts = _PAIR.split(m.group(0).strip())
    if len(parts) != 2:
        return None
    pa, pb = parse_length(parts[0]), parse_length(parts[1])
    if pa is None or pb is None:
        return None
    (va, ua, xa), (vb, ub, xb) = pa, pb
    # Uncertain = OCR evidently mangled the marks, or no unit is printed on either side.
    uncertain = (xa and ua != "unknown") or (xb and ub != "unknown")
    # A lone inch mark next to a feet value is a misread foot mark: 12'6" x 10" means 10'.
    if ua == "ft" and ub == "in" and vb / INCH >= 4:
        vb, ub, uncertain = vb / INCH * FT, "ft", True
    if ub == "ft" and ua == "in" and va / INCH >= 4:
        va, ua, uncertain = va / INCH * FT, "ft", True
    units = {u for u in (ua, ub) if u != "unknown"}
    if len(units) > 1:
        return None
    if not units and min(va, vb) >= 100 and va == int(va) and vb == int(vb):
        # Unitless 3–5 digit sizes ("3963 x 4008") are millimetres on architectural drawings, or centimetres
        # when millimetres would make a room under 0.6 m ("450 x 380"). calibrate() checks them against the drawing.
        factor = 0.001 if min(va, vb) >= 600 else 0.01
        return Dimension(va * factor, vb * factor, "m", True, m.group(0).strip()) if max(va, vb) * factor <= 60 else None
    if not units:
        uncertain = True
    unit = next(iter(units)) if units else (drawing_unit or "unknown")
    if ua == "unknown":
        va = _apply_unit(va, unit)
    if ub == "unknown":
        vb = _apply_unit(vb, unit)
    if unit == "unknown" or va <= 0 or vb <= 0 or va > 60 or vb > 60:
        return None
    return Dimension(va, vb, unit, bool(uncertain), m.group(0).strip())


def _apply_unit(value: float, unit: str) -> float:
    return value * FT if unit == "ft" else value if unit == "m" else 0.0


# "25.12 m²", "25,12 m2", "25.12 sqm", "25.12 sq m", "270 sq ft", "270 ft²" (OCR often reads ² as 2 or ?).
_AREA = re.compile(
    r"(?P<v>\d+(?:[.,]\d+)?)\s*(?:(?P<m>m\s*[²2?]|m\^2|sq\.?\s*m(?:etres?|eters?)?\b|sqm|mq)|(?P<f>ft\s*[²2]|sq\.?\s*f(?:ee)?t\b|sqft|sf\b))",
    re.IGNORECASE,
)
SQFT = FT * FT


def parse_area(text: str) -> tuple[float, str] | None:
    """A printed floor area → (square metres, the text as written). Never a length: '25.12 m²' is 25.12 m², not 25.12 m."""
    m = _AREA.search(normalize(text))
    if not m:
        return None
    value = float(m["v"].replace(",", "."))
    area = value if m["m"] else value * SQFT
    if not 0.5 <= area <= 2000:
        return None
    return area, m.group(0).strip()


def parse_length_to_meters(token: str) -> float | None:
    parsed = parse_length(token)
    if parsed is None or parsed[1] == "unknown":
        return None
    return parsed[0]


def parse_dimension_pair(text: str) -> tuple[float, float] | None:
    """Back-compat helper. Bare numbers ('13 x 12') are read as feet only here; the pipeline instead
    infers the unit from the other labels on the drawing (see room_labels)."""
    dim = parse_dimension(text) or parse_dimension(text, drawing_unit="ft")
    return (dim.a, dim.b) if dim else None


def fold(text: str) -> str:
    """Matching form of a label: lowercase, accents removed (é → e), anything but letters and spaces dropped."""
    decomposed = unicodedata.normalize("NFKD", normalize(text).lower())
    letters = "".join(c for c in decomposed if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[\W\d_]+", " ", letters)).strip()


_SMALL_WORDS = {"de", "du", "des", "d", "la", "le", "les", "l", "a", "à", "et", "and", "of", "en"}


def printed_name(text: str) -> str:
    """The room name as printed, without its size or area: "SALLE DE BAINS 12,22 m²" → "Salle de Bains",
    "CHAMBRE 2" → "Chambre 2". All-caps labels are title-cased (abbreviations such as WC, SDB stay as they are)."""
    t = normalize(text)
    t = _AREA.sub(" ", t)
    t = re.sub(r"\d[\d\s'\".,\-]*(?:ft|feet|in|m|cm|mm)?\s*(?:x|by)\s*\d[\d\s'\".,\-]*(?:ft|feet|in|m|cm|mm)?", " ", t, flags=re.IGNORECASE)
    t = re.sub(r"\b\d+[.,]\d+\b|\b\d{3,}\b", " ", t)  # stray measurements; a room number (1, 2, 12) stays
    t = re.sub(r"\s+", " ", t).strip(" -/:,;")
    if t != t.upper():
        return t
    words = []
    for i, w in enumerate(t.split()):
        low = w.lower()
        if not re.search(r"[aeiouyéèêàâîôû]", low) or not w.isalpha() and len(w) <= 3 and not w[0].isdigit():
            words.append(w)  # WC, SDB, CH.
        elif i and (low in _SMALL_WORDS or re.fullmatch(r"[dl]'\w+", low)):
            words.append(low if low in _SMALL_WORDS else low[:2] + low[2:].capitalize())
        else:
            words.append(w.capitalize())
    return " ".join(words)


def parse_room_label(text: str) -> tuple[str, str] | None:
    lower = fold(text)
    hits = [(name or printed_name(text), kind) for needle, name, kind in ROOM_NAMES if re.search(rf"(?<!\w){re.escape(needle)}", lower)]
    if not hits:
        return None
    kinds = list(dict.fromkeys(k for _, k in hits))
    if len(kinds) > 1 and len(lower.split()) <= 6:  # "Living Room and Kitchen", "Séjour / Cuisine": one open space, its own name
        return printed_name(text), kinds[0]
    return hits[0]


# ── OCR engines ────────────────────────────────────────────────────────────────────────────


def run_ocr(image_bgr: np.ndarray) -> tuple[list[OcrBox], list[str]]:
    """All text on the original drawing, merged across preprocessing variants."""
    notes: list[str] = []
    engine = _engine()
    if engine is None:
        notes.append(
            "No OCR engine is available (macOS Vision via ocrmac, PaddleOCR, RapidOCR or Tesseract). "
            "Room names and printed dimensions could not be read; confirm the scale manually."
        )
        return [], notes
    name, fn = engine
    boxes: list[OcrBox] = []
    for variant, scale, rotated in _variants(image_bgr):
        try:
            found = fn(variant)
        except Exception as exc:  # engine failure is reported, never silently swallowed
            notes.append(f"OCR ({name}) failed on a variant: {exc}")
            continue
        h, w = image_bgr.shape[:2]
        for b in found:
            if rotated:
                # variant = original rotated 90° clockwise: (x', y') = (h - 1 - y, x)
                x, y = b.y / scale, h - (b.x + b.width) / scale
                box = OcrBox(b.text, x, y, b.height / scale, b.width / scale, b.score, True)
                if box.height < box.width * 1.5:
                    continue  # only keep text that really runs vertically on the drawing
            else:
                box = OcrBox(b.text, b.x / scale, b.y / scale, b.width / scale, b.height / scale, b.score)
            boxes.append(box)
    merged = _merge_variants(boxes)
    logger.info("OCR %s: %d boxes", name, len(merged))
    return merged, notes


def _variants(image_bgr: np.ndarray):
    import cv2

    yield image_bgr, 1.0, False
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    if max(gray.shape) < 2400:
        up = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        yield cv2.cvtColor(up, cv2.COLOR_GRAY2BGR), 2.0, False
    yield cv2.rotate(image_bgr, cv2.ROTATE_90_CLOCKWISE), 1.0, True


def _merge_variants(boxes: list[OcrBox]) -> list[OcrBox]:
    """Same text region read by several variants: keep the reading that parses best / scores highest."""

    def quality(b: OcrBox) -> tuple:
        has_dim = parse_dimension(b.text) is not None or parse_area(b.text) is not None
        has_name = parse_room_label(b.text) is not None
        return (has_dim or has_name, b.score, len(b.text.strip()))

    kept: list[OcrBox] = []
    for b in sorted(boxes, key=quality, reverse=True):
        if not b.text.strip():
            continue
        if any(_iou(b, k) > 0.3 for k in kept):
            continue
        kept.append(b)
    return sorted(kept, key=lambda b: (b.y, b.x))


def _iou(a: OcrBox, b: OcrBox) -> float:
    x0, y0 = max(a.x, b.x), max(a.y, b.y)
    x1, y1 = min(a.x + a.width, b.x + b.width), min(a.y + a.height, b.y + b.height)
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = a.width * a.height + b.width * b.height - inter
    return inter / union if union > 0 else 0.0


@lru_cache(maxsize=1)
def _engine():
    """First engine that actually loads. Cached: PaddleOCR model init costs seconds."""
    for name, probe in (("macos-vision", _probe_vision), ("paddleocr", _probe_paddle), ("rapidocr", _probe_rapid), ("tesseract", _probe_tesseract)):
        try:
            fn = probe()
        except Exception as exc:
            logger.info("OCR engine %s unavailable: %s", name, exc)
            continue
        if fn is not None:
            return name, fn
    return None


def _probe_vision():
    import Vision  # noqa: F401  (pyobjc-framework-Vision)

    return _ocr_vision


def _ocr_vision(image_bgr: np.ndarray) -> list[OcrBox]:
    import Vision
    from Foundation import NSData
    from PIL import Image
    import io

    buf = io.BytesIO()
    Image.fromarray(image_bgr[:, :, ::-1]).save(buf, format="PNG")
    data = NSData.dataWithBytes_length_(buf.getvalue(), len(buf.getvalue()))
    request = Vision.VNRecognizeTextRequest.alloc().init()
    request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    request.setUsesLanguageCorrection_(False)  # language correction "fixes" 13'x12' into words
    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
    ok, err = handler.performRequests_error_([request], None)
    if not ok:
        raise RuntimeError(str(err))
    h, w = image_bgr.shape[:2]
    out = []
    for obs in request.results() or []:
        cand = obs.topCandidates_(1)
        if not cand:
            continue
        text = str(cand[0].string())
        bb = obs.boundingBox()  # normalised, origin bottom-left
        x, bw, bh = bb.origin.x * w, bb.size.width * w, bb.size.height * h
        y = (1 - bb.origin.y - bb.size.height) * h
        out.append(OcrBox(text, float(x), float(y), float(bw), float(bh), float(cand[0].confidence())))
    return out


def _probe_paddle():
    from paddleocr import PaddleOCR  # type: ignore

    try:  # PaddleOCR 3.x
        engine = PaddleOCR(lang="en", use_textline_orientation=True)
        v3 = True
    except (TypeError, ValueError):  # 2.x: `show_log` / `use_angle_cls`
        engine = PaddleOCR(lang="en", use_angle_cls=True)
        v3 = False

    def run(image_bgr: np.ndarray) -> list[OcrBox]:
        out = []
        if v3:
            for page in engine.predict(image_bgr) or []:
                for text, score, poly in zip(page["rec_texts"], page["rec_scores"], page["rec_polys"]):
                    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
                    out.append(OcrBox(str(text), min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys), float(score)))
            return out
        result = engine.ocr(image_bgr, cls=True) or []
        for line in (result[0] if result and isinstance(result[0], list) else result) or []:
            poly, (text, score) = line[0], line[1]
            xs, ys = [p[0] for p in poly], [p[1] for p in poly]
            out.append(OcrBox(str(text), min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys), float(score)))
        return out

    return run


def _probe_rapid():
    try:
        from rapidocr import RapidOCR  # type: ignore
    except ImportError:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore
    engine = RapidOCR()

    def run(image_bgr: np.ndarray) -> list[OcrBox]:
        result = engine(image_bgr)
        rows = result[0] if isinstance(result, tuple) else list(zip(result.boxes, result.txts, result.scores))
        out = []
        for poly, text, score in rows or []:
            xs, ys = [p[0] for p in poly], [p[1] for p in poly]
            out.append(OcrBox(str(text), min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys), float(score or 0)))
        return out

    return run


def _probe_tesseract():
    import pytesseract  # type: ignore

    pytesseract.get_tesseract_version()

    def run(image_bgr: np.ndarray) -> list[OcrBox]:
        from PIL import Image

        data = pytesseract.image_to_data(Image.fromarray(image_bgr[:, :, ::-1]), output_type=pytesseract.Output.DICT, config="--psm 11")
        words = [
            OcrBox(str(t), float(l), float(tp), float(w), float(h), max(0.0, float(c)) / 100)
            for t, l, tp, w, h, c in zip(data["text"], data["left"], data["top"], data["width"], data["height"], data["conf"])
            if str(t).strip()
        ]
        return _join_words(words)

    return run


def _join_words(words: list[OcrBox]) -> list[OcrBox]:
    """Word-level engines only: join words on one baseline separated by less than ~one glyph height."""
    words = sorted(words, key=lambda b: (b.y, b.x))
    lines: list[list[OcrBox]] = []
    for w in words:
        for line in lines:
            last = line[-1]
            same_row = abs((w.y + w.height / 2) - (last.y + last.height / 2)) < max(w.height, last.height) * 0.5
            if same_row and 0 <= w.x - (last.x + last.width) < max(w.height, last.height) * 1.2:
                line.append(w)
                break
        else:
            lines.append([w])
    out = []
    for line in lines:
        x0, y0 = min(b.x for b in line), min(b.y for b in line)
        x1, y1 = max(b.x + b.width for b in line), max(b.y + b.height for b in line)
        out.append(OcrBox(" ".join(b.text for b in line), x0, y0, x1 - x0, y1 - y0, float(np.mean([b.score for b in line]))))
    return out


# ── Labels ─────────────────────────────────────────────────────────────────────────────────


def room_labels(boxes: list[OcrBox]):
    """Room-name boxes paired with the dimension printed with them (same box, or just below)."""
    from app.services.plan.room_segmenter import RoomLabel

    explicit = [d.unit for b in boxes if (d := parse_dimension(b.text)) and d.unit != "unknown"]
    drawing_unit = max(set(explicit), key=explicit.count) if explicit else None
    dims = []
    for b in boxes:
        d = parse_dimension(b.text, drawing_unit)
        if d:
            dims.append((b, d))
    areas = [(b, a) for b in boxes if (a := parse_area(b.text))]
    used: set[int] = set()
    used_areas: set[int] = set()
    labels = []
    for b in boxes:
        named = parse_room_label(b.text)
        if not named or _is_title(b, boxes):
            continue
        name, kind = named
        dim = parse_dimension(b.text, drawing_unit)
        dim_box = b if dim else None
        if dim is None:
            best = None
            for i, (db, d) in enumerate(dims):
                if i in used or db is b:
                    continue
                dy = db.y - (b.y + b.height)
                overlap = min(b.x + b.width, db.x + db.width) - max(b.x, db.x)
                if -b.height * 0.3 <= dy <= b.height * 2.5 and overlap > -b.height:
                    if best is None or dy < best[0]:
                        best = (dy, i, db, d)
            if best:
                used.add(best[1])
                dim_box, dim = best[2], best[3]
        area = parse_area(b.text)
        if area is None:
            near = _below(b, [ab for ab, _ in areas], used_areas)
            if near is not None:
                used_areas.add(near)
                area = areas[near][1]
        x, y = b.x + b.width / 2, b.y + b.height / 2
        if dim_box is not None and dim_box is not b:
            # Anchor between name and dimension: the label block's centre.
            x = (min(b.x, dim_box.x) + max(b.x + b.width, dim_box.x + dim_box.width)) / 2
            y = (b.y + dim_box.y + dim_box.height) / 2
        labels.append(
            RoomLabel(
                name=name,
                kind=kind,
                x=x,
                y=y,
                box=(b.x, b.y, b.width, b.height),
                text=b.text,
                dims_m=(dim.a, dim.b) if dim else None,
                dims_text=dim.text if dim else None,
                dims_uncertain=dim.uncertain if dim else False,
                area_m2=area[0] if area else None,
                area_text=area[1] if area else None,
            )
        )
    return labels, drawing_unit


def _below(label: OcrBox, candidates: list[OcrBox], used: set[int]) -> int | None:
    """The nearest unused box printed just under (or on the line of) a room name: its size or area."""
    best = None
    for i, c in enumerate(candidates):
        if i in used or c is label:
            continue
        dy = c.y - (label.y + label.height)
        overlap = min(label.x + label.width, c.x + c.width) - max(label.x, c.x)
        if -label.height * 0.3 <= dy <= label.height * 2.5 and overlap > -label.height and (best is None or dy < best[0]):
            best = (dy, i)
    return best[1] if best else None


def _is_title(b: OcrBox, boxes: list[OcrBox]) -> bool:
    """Drawing titles ('3 Bedroom Apartment Floor Plan') are larger text than room labels."""
    heights = sorted(x.height for x in boxes if not x.rotated)
    if len(heights) < 3:
        return False
    median = heights[len(heights) // 2]
    # Larger text alone is not enough: "Living Room and Kitchen" is a room label set a bit bigger.
    titled = re.search(r"\b(plan|floor|apartment|flat|layout|level|unit|house|residence)\b", b.text, re.IGNORECASE)
    return b.height > median * 1.5 and len(b.text.split()) >= 3 and bool(titled)


def measurements_from_boxes(boxes: list[OcrBox], warnings: list[str] | None = None):
    """Flat list of names/dimensions per OCR box (used by the debug overlay and API payload)."""
    warnings = warnings if warnings is not None else []
    explicit = [d.unit for b in boxes if (d := parse_dimension(b.text)) and d.unit != "unknown"]
    unit = max(set(explicit), key=explicit.count) if explicit else None
    found = []
    for b in boxes:
        d = parse_dimension(b.text, unit)
        named = parse_room_label(b.text)
        area = parse_area(b.text)
        if not d and not named and not area:
            continue
        found.append(
            OcrMeasurement(
                text=b.text,
                meters=d.a if d else 0.0,
                unit=d.unit if d else "",
                x=b.x,
                y=b.y,
                width=b.width,
                height=b.height,
                pair=(d.a, d.b) if d else None,
                label=named[0] if named else None,
                uncertain=d.uncertain if d else False,
                area_m2=area[0] if area else None,
            )
        )
    if boxes and not any(m.pair or m.area_m2 for m in found):
        warnings.append("OCR read text but no printed room dimensions or areas.")
    return found, warnings


# ── Unitless dimension lines ───────────────────────────────────────────────────────────────

_BARE_NUMBER = re.compile(r"^\s*(\d{2,6}(?:[.,]\d+)?)\s*$")
LINE_UNITS = (("mm", 0.001), ("cm", 0.01), ("m", 1.0))
TYPICAL_PLAN_WIDTH_M = 20.0  # what a drawing usually spans when nothing printed anchors the unit


def bare_number(text: str | None) -> float | None:
    """A dimension written without its unit ("3963", "22424", "4,20"): the number, else None."""
    m = _BARE_NUMBER.match(text or "")
    return float(m[1].replace(",", ".")) if m else None


def resolve_line_units(refs: list[dict], printed: dict, image_width_px: float) -> str | None:
    """Give unitless dimension lines (refs with "printed_value" and "length_px") the unit the drawing agrees on.

    One unit for the whole drawing: the one whose scale matches the printed areas / room sizes (calibrate());
    without those, the one under which the drawing spans a plausible building (geometric consistency between
    the lines is unit-independent, so it cannot choose). Updates each ref's mpp and label; returns the unit."""
    bare = [r for r in refs if r.get("printed_value") and r.get("length_px")]
    if not bare:
        return None
    anchor = printed.get("meters_per_pixel") or printed.get("area_mpp")

    def cost(factor: float) -> float:
        mpps = np.array([r["printed_value"] * factor / r["length_px"] for r in bare])
        if anchor:
            return float(np.median(np.abs(np.log(mpps / anchor))))
        return abs(float(np.log(np.median(mpps) * image_width_px / TYPICAL_PLAN_WIDTH_M)))

    unit, factor = min(LINE_UNITS, key=lambda u: cost(u[1]))
    for r in bare:
        metres = r["printed_value"] * factor
        r["mpp"] = metres / r["length_px"]
        r["label"] = f"Dimension {r['printed_value']:g} ({unit}) = {metres:.2f} m"
    logger.info("Unitless dimension lines read as %s (%d lines, anchor %s)", unit, len(bare), "printed sizes" if anchor else "plan size")
    return unit


# ── Scale ──────────────────────────────────────────────────────────────────────────────────


AREA_AGREEMENT = 0.08  # printed lengths and printed areas within 8 % (linear) of each other agree


def calibrate(zones: list[dict]) -> dict:
    """Metres-per-pixel from what is printed on the plan, checked against the drawing.

    Printed room sizes (W × L) give one candidate per axis, the pair matched to (width, depth) in the orientation
    that agrees best. Printed floor areas give one isotropic candidate each, √(area m² / polygon px²), on the room's
    real interior polygon (never its bounding box). Lengths come first; areas calibrate alone when no length is
    printed and otherwise cross-check them: a disagreement is reported, never silently resolved. Outliers within
    each kind are rejected with a median/MAD test; X and Y are compared to detect non-uniform scaling.
    """
    candidates = [c for z in zones if (c := _length_candidate(z))]
    areas = [c for z in zones if (c := _area_candidate(z))]
    result = {"meters_per_pixel": None, "confidence": 0.0, "candidates": candidates, "area_candidates": areas, "inliers": [], "warnings": [], "uniform": True}
    lengths = _calibrate_lengths(candidates, result) if candidates else None
    by_area = _calibrate_areas(areas, result) if areas else None
    if lengths and by_area:
        gap = abs(lengths - by_area) / lengths
        result["agreement"] = round(1 - gap, 3)
        if gap > AREA_AGREEMENT:
            result["conflict"] = True
            result["confidence"] = min(result["confidence"], 0.5)
            result["warnings"].append(
                f"The printed room sizes and the printed room areas disagree by {gap:.0%}: the sizes are used. Check the plan's measurements."
            )
        else:
            result["confidence"] = round(min(0.95, result["confidence"] + 0.05), 2)
            result["source"] = "printed dimensions + printed areas"
    elif by_area:
        result["meters_per_pixel"] = by_area
        result["source"] = "printed areas"
    return result


def _length_candidate(z: dict) -> dict | None:
    dims = z.get("dims_m")
    m = z.get("measure_px") or {}
    if not dims or not m.get("width") or not m.get("depth") or z.get("boundary") == "inferred":
        return None  # a cut we chose is not evidence of size
    wx, wy = m["width"], m["depth"]
    a, b = dims
    options = [((a / wx), (b / wy)), ((b / wx), (a / wy))]
    mx, my = min(options, key=lambda o: abs(o[0] - o[1]) / max(o[0], o[1]))
    swapped = options.index((mx, my)) == 1
    return {"zone_id": z["id"], "name": z["name"], "printed": z.get("dims_text"), "printed_m": [b, a] if swapped else [a, b],
            "measured_px": [wx, wy], "mpp_x": mx, "mpp_y": my, "uncertain": bool(z.get("dims_uncertain"))}


def _area_candidate(z: dict) -> dict | None:
    from shapely.geometry import Polygon

    area = z.get("printed_area_m2")
    if not area or len(z.get("polygon") or []) < 3 or z.get("boundary") == "inferred":
        return None
    px2 = Polygon(z["polygon"]).buffer(0).area  # the interior polygon itself, not its bounding box
    if px2 <= 0:
        return None
    return {"zone_id": z["id"], "name": z["name"], "printed": z.get("area_text"), "printed_m2": area, "polygon_px2": round(px2, 1),
            "mpp": float(np.sqrt(area / px2)), "source": z.get("area_source") or "printed",
            "weight": 1.0 if z.get("area_source", "printed") == "printed" else 0.6}  # OCR'd text outweighs the model's reading


def _calibrate_lengths(candidates: list[dict], result: dict) -> float | None:
    values = np.array([[c["mpp_x"], c["mpp_y"]] for c in candidates])
    flat = values.ravel()
    med = float(np.median(flat))
    mad = float(np.median(np.abs(flat - med))) or med * 0.02
    inlier_rows = [i for i, (vx, vy) in enumerate(values) if abs(vx - med) <= 3 * mad * 1.4826 + med * 0.04 and abs(vy - med) <= 3 * mad * 1.4826 + med * 0.04]
    for i, c in enumerate(candidates):
        c["inlier"] = i in inlier_rows
    if not inlier_rows:
        result["warnings"].append("Printed dimensions disagree with each other and with the drawing; the scale is estimated instead.")
        return None
    inl = values[inlier_rows]
    mpp = float(np.median(inl))
    mx, my = float(np.median(inl[:, 0])), float(np.median(inl[:, 1]))
    spread = float(np.std(inl) / mpp) if len(inl) > 1 else 0.0
    result.update(meters_per_pixel=mpp, inliers=[candidates[i]["zone_id"] for i in inlier_rows], spread=round(spread, 3), source="printed dimensions")
    result["mpp_x"], result["mpp_y"] = mx, my
    if abs(mx - my) / mpp > 0.06:
        result["uniform"] = False
        result["warnings"].append(
            f"Horizontal and vertical scales differ by {abs(mx - my) / mpp:.0%}. The image may be stretched."
        )
    rejected = [c["name"] for i, c in enumerate(candidates) if i not in inlier_rows]
    if rejected:
        result["warnings"].append(f"Ignored inconsistent printed dimensions for: {', '.join(rejected)}.")
    n = len(inlier_rows)
    conf = 0.5 if n == 1 else min(0.95, 0.6 + 0.1 * n - spread)
    if not result["uniform"]:
        conf = min(conf, 0.5)
    if all(candidates[i]["uncertain"] for i in inlier_rows):
        conf = min(conf, 0.5)
    result["confidence"] = round(max(conf, 0.0), 2)
    if n == 1:
        result["warnings"].append("Scale comes from a single printed dimension.")
    return mpp


def _calibrate_areas(areas: list[dict], result: dict) -> float | None:
    """Weighted median of the area candidates after dropping the ones far from it (a mislabelled or mis-cut room)."""
    values = np.array([a["mpp"] for a in areas])
    weights = np.array([a["weight"] for a in areas])
    med = _weighted_median(values, weights)
    mad = float(np.median(np.abs(values - med)))
    keep = np.abs(values - med) <= max(3 * 1.4826 * mad, 0.06 * med)
    for a, k in zip(areas, keep):
        a["inlier"] = bool(k)
    if not keep.any():
        return None
    mpp = _weighted_median(values[keep], weights[keep])
    n = int(keep.sum())
    spread = float(np.std(values[keep]) / mpp) if n > 1 else 0.0
    rejected = [a["name"] for a in areas if not a["inlier"]]
    if rejected:
        result["warnings"].append(f"Ignored printed areas that do not match their drawn room: {', '.join(rejected)}.")
    if n == 1:
        result["warnings"].append("Scale comes from a single printed room area.")
    printed = all(a["source"] == "printed" for a in areas if a["inlier"])
    # An area fixes the scale but not each side: a little below printed lengths. One area alone stays moderate.
    conf = 0.55 if n == 1 else min(0.9, 0.6 + 0.1 * n - spread)
    result["area_mpp"] = mpp
    result["area_inliers"] = [a["zone_id"] for a in areas if a["inlier"]]
    if not result.get("meters_per_pixel"):
        result["confidence"] = round(max(conf if printed else conf - 0.1, 0.0), 2)
    return mpp


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cum = np.cumsum(w)
    return float(v[np.searchsorted(cum, cum[-1] / 2)])
