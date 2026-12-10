"""Regression: a French plan with unitless millimetre dimensions (tests/fixtures/french_mm_plan.png, drawn by
make_french_mm_plan.py): SÉJOUR, CUISINE, three rooms all printed "CHAMBRE", SALLE DE BAINS, WC, DÉGAGEMENT, BUREAU,
GARAGE; areas as "12,22 m²"; dimension lines 8000 / 3963 / 4008 / 4008 / 2445 and 22424 overall. The drawing is
60 px per metre (0.06 px/mm).

It used to come back as "Could not read the floor plan.": any failure after the conversion (extents, GLB/DXF export,
cache write, serialisation) cut the NDJSON stream without an error line. OCR is replayed from a macOS Vision
recording so the test runs on any OS.
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path

import pytest
from PIL import Image

from app.core.config import get_settings
from app.schemas.plan_analysis import PlanAnalysis
from app.services.plan import image_processor
from app.services.plan.dimension_ocr import OcrBox, resolve_line_units
from app.services.plan.geometry_builder import build_room_glb

FIXTURES = Path(__file__).parent / "fixtures"
IMAGE = FIXTURES / "french_mm_plan.png"
OCR = [OcrBox(**r) for r in json.loads((FIXTURES / "french_mm_plan.ocr.json").read_text(encoding="utf-8"))]
MPP = 1 / 60  # metres per pixel as drawn
SIZE = (1525, 770)
OX, OY, PX, W, H = 90, 110, 0.06, 22424, 9000  # make_french_mm_plan.py
ROOMS = [
    ("SÉJOUR", "living", 0, 0, 8000, 5000), ("CUISINE", "kitchen", 8000, 0, 11963, 5000), ("CHAMBRE", "bedroom", 11963, 0, 15971, 5000),
    ("CHAMBRE", "bedroom", 15971, 0, 19979, 5000), ("SALLE DE BAINS", "bathroom", 19979, 0, 22424, 5000), ("DÉGAGEMENT", "hall", 0, 5000, 22424, 6400),
    ("CHAMBRE", "bedroom", 0, 6400, 4008, 9000), ("WC", "bathroom", 4008, 6400, 5600, 9000), ("BUREAU", "office", 5600, 6400, 9563, 9000),
    ("GARAGE", "other", 9563, 6400, 22424, 9000),
]


def recorded_ocr(_image):
    return list(OCR), []


def n(x: float, y: float) -> list[float]:
    return [round((OX + x * PX) / SIZE[0], 4), round((OY + y * PX) / SIZE[1], 4)]


def model_answer(mm_as_metres: bool) -> PlanAnalysis:
    """What the vision model returns for the drawing. mm_as_metres: it copied "3963" as 3963 m (no unit printed)."""
    rooms = []
    for i, (name, kind, x0, y0, x1, y1) in enumerate(ROOMS, 1):
        area = (x1 - x0) * (y1 - y0) / 1e6
        rooms.append({"id": f"r{i}", "name": name, "type": kind, "polygon": [n(x0, y0), n(x1, y0), n(x1, y1), n(x0, y1)], "area_m2": round(area, 2),
                      "area_source": "annotated", "area_text": f"{area:.2f}".replace(".", ",") + " m²", "area_confidence": 0.9,
                      "connects_to": [] if i == 6 else ["r6"]})
    xs = [0, 8000, 11963, 15971, 19979, W]
    lines = [(a, b, -750) for a, b in zip(xs, xs[1:])] + [(0, W, H + 900)]
    refs = [{"kind": "dimension_annotation", "start": n(a, y), "end": n(b, y), "text": str(b - a), "real_m": (b - a) if mm_as_metres else (b - a) / 1000,
             "dimension_source": "annotated", "confidence": 0.8} for a, b, y in lines]
    edges = [((0, 0), (W, 0)), ((0, H), (W, H)), ((0, 0), (0, H)), ((W, 0), (W, H)), ((0, 5000), (W, 5000)), ((0, 6400), (W, 6400)),
             *(((x, 0), (x, 5000)) for x in (8000, 11963, 15971, 19979)), *(((x, 6400), (x, H)) for x in (4008, 5600, 9563))]
    walls = [{"id": f"w{i}", "start": n(*a), "end": n(*b), "exterior": i < 4} for i, (a, b) in enumerate(edges)]
    return PlanAnalysis.model_validate({"rooms": rooms, "walls": walls, "scale_references": refs, "image": {"width": SIZE[0], "height": SIZE[1]}})


@pytest.fixture(scope="module")
def opencv_plan():
    mp = pytest.MonkeyPatch()
    mp.setattr(image_processor, "run_ocr", recorded_ocr)
    try:
        return image_processor.plan_from_image(IMAGE.read_bytes())
    finally:
        mp.undo()


@pytest.fixture(scope="module", params=[False, True], ids=["model-metres", "model-mm-as-metres"])
def vision_plan(request):
    mp = pytest.MonkeyPatch()
    mp.setattr(image_processor, "run_ocr", recorded_ocr)
    try:
        return image_processor.plan_from_image(IMAGE.read_bytes(), analysis=model_answer(request.param))
    finally:
        mp.undo()


def test_ocr_alone_reads_french_names_areas_and_scale(opencv_plan):
    names = [z["name"] for z in opencv_plan["zones"]]
    assert {"Séjour", "Cuisine", "Salle de Bains", "Dégagement", "WC", "Bureau", "Garage"} <= set(names)
    assert names.count("Chambre") == 3  # repeated rooms stay three spaces
    assert len({z["id"] for z in opencv_plan["zones"]}) == len(opencv_plan["zones"])
    assert opencv_plan["scale"]["source"].startswith("printed areas")
    assert abs(opencv_plan["meters_per_pixel"] / MPP - 1) < 0.03


def test_vision_rooms_keep_printed_names_and_unique_ids(vision_plan):
    rooms = vision_plan["rooms"]
    assert len(rooms) == 10 and len({r["id"] for r in rooms}) == 10
    names = [r["name"] for r in rooms]
    assert names.count("Chambre") == 3 and {"Séjour", "Salle de Bains", "Dégagement", "WC"} <= set(names)


def test_unitless_millimetre_dimension_lines_set_the_scale(vision_plan):
    scale = vision_plan["scale"]
    assert scale["line_unit"] == "mm" and "dimension lines" in scale["source"] and not scale.get("conflict")
    assert abs(vision_plan["meters_per_pixel"] / MPP - 1) < 0.03


def test_unit_inference_without_printed_areas_uses_the_plan_size():
    # 22424 over 1345 px with nothing else printed: millimetres (22 m), not centimetres (224 m) or metres.
    refs = [{"source": "annotation", "printed_value": 22424.0, "length_px": 1345.4, "mpp": 22424 / 1345.4, "weight": 1.5}]
    assert resolve_line_units(refs, {}, SIZE[0]) == "mm" and abs(refs[0]["mpp"] / MPP - 1) < 0.01
    # A plan dimensioned in centimetres, anchored by a printed area scale.
    refs = [{"source": "annotation", "printed_value": 420.0, "length_px": 252.0, "mpp": 0, "weight": 1.5}]
    assert resolve_line_units(refs, {"meters_per_pixel": MPP}, SIZE[0]) == "cm"


def test_every_room_builds_on_its_own(vision_plan, monkeypatch, tmp_path):
    """Fit into my room: each detected room, cut out of the plan, becomes its own 3D room (POST /from-dimensions)."""
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as client:
        for room in vision_plan["rooms"]:
            xs, zs = [p[0] for p in room["polygon"]], [p[1] for p in room["polygon"]]
            polygon = [[round(x - min(xs), 4), round(z - min(zs), 4)] for x, z in room["polygon"]]
            response = client.post("/api/plans/from-dimensions", json={"polygon": polygon, "height": 2.7, "wall_thickness": 0.12, "name": room["name"]})
            assert response.status_code == 200, (room["name"], response.text)
            built = response.json()
            assert built["extents"]["width"] == pytest.approx(max(xs) - min(xs), abs=0.3), room["name"]
            assert build_room_glb(built)[:4] == b"glTF"


# ── the stream: every failure ends with an error line naming its stage ─────────────────────────────────────


def _post(monkeypatch, tmp_path, *, endpoint="from-image", image=None, mime="image/png", analysis=None):
    from fastapi.testclient import TestClient

    from app.api import plans
    from app.main import app

    async def answer(*_a, **_k):
        if isinstance(analysis, Exception):
            raise analysis
        return analysis

    monkeypatch.setattr(plans, "analyze_plan", answer)
    monkeypatch.setattr(image_processor, "run_ocr", recorded_ocr)
    monkeypatch.setattr(plans, "get_settings", lambda: get_settings().model_copy(update={"storage_dir": tmp_path, "plan_vision_cache": False}))
    with TestClient(app) as client:
        response = client.post(f"/api/plans/{endpoint}", files={"image": ("plan", image or IMAGE.read_bytes(), mime)}, data={"height": "2.7"})
    return response, [json.loads(line) for line in response.text.splitlines()]


def test_webp_uploads_are_converted(monkeypatch, tmp_path):
    out = io.BytesIO()
    Image.open(IMAGE).save(out, "WEBP", lossless=True)
    response, lines = _post(monkeypatch, tmp_path, image=out.getvalue(), mime="image/webp")
    assert response.status_code == 200 and lines[-1]["success"]
    assert {"Séjour", "Chambre"} <= {z["name"] for z in lines[-1]["plan"]["zones"]}


def test_failed_exports_keep_the_rooms(monkeypatch, tmp_path):
    from app.api import plans

    monkeypatch.setattr(plans, "_write_exports", lambda *_a: (_ for _ in ()).throw(RuntimeError("disk full")))
    _, lines = _post(monkeypatch, tmp_path, endpoint="convert-to-3d")
    assert lines[-1]["success"] and lines[-1]["plan"]["zones"]
    assert any("GLB/DXF" in w for w in lines[-1]["plan"]["warnings"])


def test_a_crash_after_conversion_is_an_error_line_with_its_stage(monkeypatch, tmp_path):
    from app.api import plans

    def broken(_payload):
        raise KeyError("walls")

    monkeypatch.setattr(plans, "room_extents", broken)
    _, lines = _post(monkeypatch, tmp_path)
    assert lines[-1]["stage"] == "Generating 3D" and lines[-1]["status"] == 500 and "KeyError" in lines[-1]["error"]


def test_a_failed_model_call_falls_back_to_opencv(monkeypatch, tmp_path):
    _, lines = _post(monkeypatch, tmp_path, analysis=RuntimeError("provider timeout"))
    assert lines[-1]["success"]


def test_non_finite_numbers_are_valid_json(monkeypatch, tmp_path):
    original = image_processor.plan_from_image

    def with_nan(*a, **k):
        payload = original(*a, **k)
        payload["scale"]["spread"] = math.nan
        return payload

    from app.api import plans

    monkeypatch.setattr(plans, "plan_from_image", with_nan)
    response, lines = _post(monkeypatch, tmp_path)
    assert "NaN" not in response.text and lines[-1]["plan"]["scale"]["spread"] is None


def test_production_uploads_write_no_debug_images(monkeypatch, tmp_path):
    written = []
    monkeypatch.setattr(image_processor, "_write_debug_dir", lambda images, key: written.append(key))
    _, lines = _post(monkeypatch, tmp_path)
    assert lines[-1]["success"] and not written and "debug_images" not in lines[-1]["plan"]
