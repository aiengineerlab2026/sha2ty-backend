"""Printed room AREAS calibrate a plan's scale (regression: areas were ignored, doors at 0.8 m set the scale and
every room came out ~60 % too small). Fixture: tests/fixtures/area_annotated_plan.json, traced from the plan."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from shapely.geometry import Point, Polygon

from app.services.plan.dimension_ocr import OcrBox, calibrate, parse_area, parse_dimension, room_labels
from app.services.plan.geometry_builder import geometry_from_plan
from app.services.plan.room_segmenter import printed_area
from app.services.plan.scale_estimator import estimate_scale

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "area_annotated_plan.json").read_text())
# What used to decide: five doors guessed at 0.8 m, drawn ~1.6× wider than that in this plan.
WRONG_DOORS = [{"source": "door", "label": f"Door {i}", "mpp": 0.008, "weight": 1.0} for i in range(5)]


def _zones(factor: float = 1.0, fixture: dict = FIXTURE) -> list[dict]:
    """The fixture's rooms as segmenter zones, labelled by the OCR labels inside them (polygon containment)."""
    boxes = [OcrBox(o["text"], *(v * factor for v in o["box"])) for o in fixture["ocr"]]
    labels, _ = room_labels(boxes)
    zones = []
    for r in fixture["rooms"]:
        poly = [[x * factor, y * factor] for x, y in r["polygon"]]
        shape = Polygon(poly)
        label = next((l for l in labels if shape.contains(Point(l.x, l.y))), None)
        zones.append({"id": f"{r['id']}z1", "room_id": r["id"], "name": label.name if label else "Room", "kind": r["kind"], "polygon": poly,
                      "label_point": [shape.representative_point().x, shape.representative_point().y], "boundary": "walls", **printed_area(label)})
    return zones


def _areas(zones: list[dict], mpp: float) -> dict[str, float]:
    rooms = [{"id": z["room_id"], "name": z["name"], "kind": z["kind"], "polygon": z["polygon"]} for z in zones]
    pts = [p for z in zones for p in z["polygon"]]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    footprint = [[min(xs), min(ys)], [max(xs), min(ys)], [max(xs), max(ys)], [min(xs), max(ys)]]
    built = geometry_from_plan(rooms, zones, [], [], footprint, mpp)
    return {r["name"]: r["area_m2"] for r in built["rooms"]}


@pytest.mark.parametrize("text, m2", [("25.12m²", 25.12), ("25,12 m²", 25.12), ("25.12 m2", 25.12), ("25.12 sqm", 25.12),
                                      ("25.12 sq m", 25.12), ("LIVING ROOM 25.12m²", 25.12), ("270 sq ft", 25.08), ("270 ft²", 25.08)])
def test_printed_areas_parse(text, m2):
    assert parse_area(text)[0] == pytest.approx(m2, abs=0.01)


def test_an_area_is_never_a_length():
    assert parse_dimension("25.12m²") is None and parse_area("4.2 x 3.6 m") is None and parse_area("3.5 m") is None


def test_ocr_areas_attach_to_their_rooms():
    named = {z["name"]: z.get("printed_area_m2") for z in _zones()}
    assert named["Living Room"] == 25.12 and named["Dining"] == 15.56 and named["Kitchen"] == 8.47
    assert named.get("Hall") is None  # printed without an area: none invented


def test_printed_areas_calibrate_the_plan_within_5_percent():
    zones = _zones()
    scale = estimate_scale(calibrate(zones), [dict(d) for d in WRONG_DOORS], 8.0)
    assert scale["source"].startswith("printed areas") and not scale["estimated"]
    assert not any(r["inlier"] for r in scale["references"] if r["source"] == "door")  # weak guesses never vote
    areas = _areas(zones, scale["meters_per_pixel"])
    for name, printed in FIXTURE["printed_m2"].items():
        assert abs(areas[name] - printed) / printed <= 0.05, (name, areas[name])
    # One global scale: the living room's sides follow its shape (≈ 3.8 × 6.7 m), not √area.
    living = next(z for z in zones if z["name"] == "Living Room")
    xs, ys = [p[0] for p in living["polygon"]], [p[1] for p in living["polygon"]]
    assert 3.5 < (max(xs) - min(xs)) * scale["meters_per_pixel"] < 4.1 and 6.3 < (max(ys) - min(ys)) * scale["meters_per_pixel"] < 7.0


def test_the_old_door_scale_was_the_bug():
    """Without the printed areas, the doors alone shrink the living room to ~40 % of its printed 25.12 m²."""
    zones = [{k: v for k, v in z.items() if k not in ("printed_area_m2", "area_text", "area_source")} for z in _zones()]
    scale = estimate_scale(calibrate(zones), [dict(d) for d in WRONG_DOORS], 8.0)
    assert _areas(zones, scale["meters_per_pixel"])["Living Room"] < 25.12 * 0.5


def test_resizing_the_image_keeps_real_sizes():
    for factor in (0.5, 2.0):
        zones = _zones(factor)
        areas = _areas(zones, calibrate(zones)["meters_per_pixel"])
        for name, printed in FIXTURE["printed_m2"].items():
            assert abs(areas[name] - printed) / printed <= 0.05


def test_a_wrong_area_is_rejected_and_reported():
    zones = _zones()
    next(z for z in zones if z["name"] == "Kitchen")["printed_area_m2"] = 30.0  # misprint / misread
    found = calibrate(zones)
    assert any("Kitchen" in w for w in found["warnings"])
    areas = _areas(zones, found["meters_per_pixel"])
    assert abs(areas["Living Room"] - 25.12) / 25.12 <= 0.05


def test_lengths_that_disagree_with_the_areas_are_reported():
    zones = _zones()
    living = next(z for z in zones if z["name"] == "Living Room")
    living.update(dims_m=[5.0, 9.0], dims_text="5 x 9", measure_px={"width": 295, "depth": 525})  # far larger than 25.12 m²
    found = calibrate(zones)
    assert found.get("conflict") and any("disagree" in w for w in found["warnings"])


def test_irregular_room_area_comes_from_its_outline():
    zones = _zones()
    mpp = calibrate(zones)["meters_per_pixel"]
    kitchen = next(z for z in zones if z["name"] == "Kitchen")
    xs, ys = [p[0] for p in kitchen["polygon"]], [p[1] for p in kitchen["polygon"]]
    box = (max(xs) - min(xs)) * (max(ys) - min(ys)) * mpp * mpp
    area = _areas(zones, mpp)["Kitchen"]
    assert area == pytest.approx(Polygon(kitchen["polygon"]).area * mpp * mpp, abs=0.01) and area < box * 0.95  # its shape, not width × length


def test_areas_the_model_read_reach_zones_ocr_missed():
    from app.schemas.plan_analysis import ImageSize, PlanAnalysis, Room
    from app.services.plan.analysis_guidance import areas_from_analysis

    w, h = FIXTURE["image_size"]
    zones = [{k: v for k, v in z.items() if k not in ("printed_area_m2", "area_text", "area_source")} for z in _zones()]
    norm = lambda poly: [[x / w, y / h] for x, y in poly]  # noqa: E731
    rooms = [
        Room(id="a", name="LIVING ROOM", type="living", polygon=norm(FIXTURE["rooms"][0]["polygon"]), area_m2=25.12, area_source="annotated", area_text="25.12m²", area_confidence=0.9),
        Room(id="b", name="DINING ROOM", type="dining", polygon=norm(FIXTURE["rooms"][2]["polygon"]), area_m2=15.56, area_source="annotated", area_text="15.56m²", area_confidence=0.9),
        Room(id="c", name="GARDEN", type="garden", polygon=norm(FIXTURE["rooms"][4]["polygon"])),  # outdoor, no area: none invented
    ]
    areas_from_analysis(zones, PlanAnalysis(rooms=rooms, image=ImageSize(width=w, height=h)), (w, h))
    by_name = {z["name"]: z for z in zones}
    assert by_name["Living Room"]["printed_area_m2"] == 25.12 and by_name["Living Room"]["area_source"] == "vision"
    assert by_name["Dining"]["printed_area_m2"] == 15.56 and "printed_area_m2" not in by_name["Garden"]
    areas = _areas(zones, calibrate(zones)["meters_per_pixel"])
    assert abs(areas["Kitchen"] - 8.47) / 8.47 <= 0.05  # calibrated by the other two rooms
