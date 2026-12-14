"""The Classic Salon regression (a two-seater sofa of a room request): a sofa's report shows a sofa's details —
seat, armrests, backrest, base frame, legs, cushions, upholstery — and never a cabinet's handles, shelves,
compartments or edge banding. Every component is in the printed schedule with its own size and material (or "to be
confirmed"), the readiness is stated, and an older capture that misread the sofa as a cabinet is corrected."""

from __future__ import annotations

import base64
import copy
import re

import pytest

from app.services import work_order as wo
from tests.test_request_report import load, pages

CABINET_EN = re.compile(r"\b(Handles?|Shelves|Shelf|Clear space|Edge banding|Back panel|Hinge|Drawer|Plinth|Door opening)\b")
CABINET_AR = re.compile(r"مقابض|مقبض:|رفوف|صافي الفراغ|شريط الحواف|لوح خلفي|ضلف|أدراج|وزرة")

ROWS = [  # as the capture (frontend workOrder.schedule with roles) writes them for the sofa
    {"ref": "P1", "ids": ["seat_frame"], "name": "Seat_Frame", "name_ar": "Seat_Frame", "kind": "assembly", "quantity": 1, "dims": {"width": 180, "height": 18, "depth": 85},
     "verify": False, "envelope": True, "group": "structure", "role": "frame", "label": "Seat Frame", "label_ar": "هيكل القاعدة"},
    {"ref": "P2", "ids": ["back"], "name": "Sofa_Back", "name_ar": "Sofa_Back", "kind": "upholstery", "quantity": 1, "dims": {"width": 160, "height": 63, "thickness": 13},
     "verify": False, "envelope": False, "group": "seating", "role": "backrest", "label": "Sofa Back", "label_ar": "الظهر"},
    {"ref": "P3", "ids": ["arm_l", "arm_r"], "name": "Left_Armrest", "name_ar": "Left_Armrest", "names": ["Left_Armrest", "Right_Armrest"], "kind": "upholstery", "quantity": 2,
     "dims": {"width": 15, "height": 36, "depth": 80}, "verify": False, "envelope": False, "group": "seating", "role": "armrest", "label": "Armrest", "label_ar": "مسند الذراع"},
    {"ref": "P4", "ids": ["seat_cushion_1", "seat_cushion_2"], "name": "Seat_Cushion_1", "name_ar": "Seat_Cushion_1", "kind": "upholstery", "quantity": 2,
     "dims": {"width": 75, "height": 13, "depth": 62}, "verify": False, "envelope": False, "group": "seating", "role": "cushion", "label": "Seat Cushion", "label_ar": "وسادة"},
    {"ref": "P5", "ids": ["legs"], "name": "Sofa_Feet", "name_ar": "Sofa_Feet", "kind": "leg", "quantity": 4, "dims": {"length": 14, "cross_a": 5, "cross_b": 5},
     "verify": False, "envelope": False, "group": "legs", "role": "leg", "label": "Leg", "label_ar": "رجل"},
    {"ref": "P6", "ids": ["orn_1", "orn_2"], "name": "Gold_Knob_Ornament", "name_ar": "Gold_Knob_Ornament", "kind": "decorative", "quantity": 2,
     "dims": {"width": 5, "height": 5, "depth": 3}, "verify": True, "envelope": True, "group": "other", "role": "carving", "label": "Decorative carving", "label_ar": "حلية زخرفية"},
]
SPECS = [
    {"key": "overall", "value": None, "size": {"w": 180, "d": 85, "h": 95}}, {"key": "seat_height", "value": 45, "ref": "P4"},
    {"key": "seat", "value": None, "ref": "P4", "size": {"w": 150, "d": 62}}, {"key": "armrest", "value": 2, "ref": "P3", "size": {"h": 68, "w": 15, "d": 80}},
    {"key": "backrest", "value": None, "ref": "P2", "size": {"w": 160, "h": 63, "t": 130}}, {"key": "base_frame", "value": None, "ref": "P1", "size": {"w": 180, "d": 85, "h": 18}},
    {"key": "legs", "value": 4, "ref": "P5", "size": {"h": 14, "a": 5}}, {"key": "cushions", "value": 2, "ref": "P4", "size": {"w": 75, "d": 62, "t": 130}},
    {"key": "upholstery", "value": "fabric"}, {"key": "foam", "value": None}, {"key": "decoration", "value": 2, "ref": "P6"},
]
MATERIALS = [
    {"part_id": "back", "material": {"kind": "fabric", "name": "Beige velvet"}, "color": "#d8c7a5"},
    {"part_id": "arm_l", "material": {"kind": "fabric", "name": "Beige velvet"}, "color": "#d8c7a5"},
    {"part_id": "arm_r", "material": {"kind": "fabric", "name": "Beige velvet"}, "color": "#d8c7a5"},
    {"part_id": "seat_cushion_1", "material": {"kind": "fabric", "name": "Beige velvet"}, "color": "#d8c7a5"},
    {"part_id": "seat_cushion_2", "material": {"kind": "fabric", "name": "Beige velvet"}, "color": "#d8c7a5"},
    {"part_id": "legs", "material": {"kind": "wood", "name": "Beech", "wood_type": "beech"}, "color": "#8a5a2b"},
    {"part_id": "orn_1", "material": {"kind": "paint", "name": "Gold leaf"}, "color": "#c9a14a"},
    {"part_id": "orn_2", "material": {"kind": "paint", "name": "Gold leaf"}, "color": "#c9a14a"},
    {"part_id": "seat_frame", "material": {"kind": "wood", "name": "Beech", "wood_type": "beech"}, "color": "#8a5a2b"},
]


def salon(*, materials=MATERIALS, schedule=ROWS, specs=SPECS, family="sofa", quantity=2, version=24, validation=None, title="01_classic_two_seater_sofa", **spec_extra):
    """The sofa as a request: the chair fixture's pictures, the sofa's schedule, details and materials."""
    task, cap = load("chair")
    task = copy.deepcopy(task)
    images, views = {}, []
    keys = ("main", "front", "side", "top")
    for i, key in enumerate(keys):
        v = cap["views"][0 if i == 0 else 1]
        url = f"https://files/salon/{key}.png"
        images[url] = base64.b64decode(v["image"])
        dims = v["dims"] if i < 2 else []
        views.append({"key": key, "width": v["width"], "height": v["height"], "camera": "perspective" if i == 0 else "ortho", "title": {"en": key.title(), "ar": key}, "dims": dims, "url": url})
    # each manufacturing component drawn in place and alone, as a current capture sends them
    side = cap["views"][1]
    components = []
    for row in schedule:
        if row["kind"] == "hardware":
            continue
        shots = []
        for role in ("context", "isolated"):
            url = f"https://files/salon/{row['ref']}-{role}.png"
            images[url] = base64.b64decode(side["image"])
            shots.append({"role": role, "url": url, "width": side["width"], "height": side["height"], "dims": [], "summary": []})
        components.append({"ref": row["ref"], "room": "half", "views": shots})
    task["title"] = title
    task["description"] = ""
    task["spec"] = {"quantity": quantity, **spec_extra, "design": {"title": title, "dimensions": {"width": 1.8, "height": 0.95, "depth": 0.85}, "materials": materials,
                    "views": {"version": version, "overall": {"width": 180, "height": 95, "depth": 85}, "scale_known": True,
                              "work_order": {"complexity": "medium", **({"family": family} if family else {}), "views": views, "schedule": copy.deepcopy(schedule), "specs": specs, "components": components,
                                             **({"validation": validation} if validation else {})}}}}
    return task, {"views": views, "images": images, "appearance": base64.b64decode(cap["appearance"]), "appearance_ai": False, "textures": {}, "model_materials": {}}


@pytest.mark.parametrize("lang", ["en", "ar"])
def test_the_salon_sofa_shows_a_sofas_details_never_a_cabinets(lang):
    task, inputs = salon()
    pdf, report = wo.build(task, lang, **inputs)
    text = " ".join(report["texts"] + report.get("flow_drawn", []))
    assert not (CABINET_EN if lang == "en" else CABINET_AR).search(text), (CABINET_EN if lang == "en" else CABINET_AR).search(text)
    if lang == "en":
        for words in ("Seat height: 45 cm", "Armrests: 2 × W 15 × D 80 × H 68 cm", "Wooden base frame", "Legs: 4 × H 14 cm · section 5 cm",
                      "Cushions: 2 × W 75 × D 62 cm · Thk. 130 mm", "Foam (density, thickness): To be confirmed", "Sofa / salon seating"):
            assert words in text, words
    assert report["family"] == "sofa"
    assert len(pages(pdf)) == report["pages"] and len(report["regions"]["views"]) == 4, "a perspective and three elevations"


def test_every_component_is_in_the_printed_schedule_with_its_total_for_the_order():
    task, inputs = salon(quantity=2)
    _, report = wo.build(task, "en", **inputs)
    assert report["schedule_rows_drawn"] == [r["ref"] for r in ROWS]
    texts = report["texts"]
    legs = texts.index("P5")
    assert texts[legs + 1] == "Leg" and texts[legs + 2] == "4" and texts[legs + 3] == "8", "4 legs a sofa, 8 for two sofas"
    assert texts[legs + 4] == "L 14 · Section 5×5 cm", "one leg's own size, labelled"
    frame = texts.index("P1")
    assert texts[frame + 4] == "W 180 × D 85 × H 18 cm (overall)", "an envelope reads W × D × H and says it is one"


def test_materials_by_source_and_a_missing_one_is_to_be_confirmed_never_made_up():
    without_frame = [m for m in MATERIALS if m["part_id"] != "seat_frame"]
    task, inputs = salon(materials=without_frame)
    _, report = wo.build(task, "en", **inputs)
    texts = report["texts"]
    frame = texts.index("P1")
    assert texts[frame + 5] == "To be confirmed", "a component with no material says so in its row"
    flowed = " ".join(report["flow_drawn"])
    assert "Materials and finishes — Customer-confirmed" in flowed and "Beige velvet" in flowed
    assert "P1 — No material is specified for these components." in flowed
    assert report["readiness"]["status"] == "confirm" and any("No material for P1" in x for x in report["readiness"]["lines"])


def test_readiness_is_ready_for_quotation_when_measured_and_specified_and_verified_only_when_said_so():
    task, inputs = salon()
    _, report = wo.build(task, "en", **inputs)
    assert report["readiness"]["status"] == "ready"
    assert any("internal structure, joinery and hidden frames" in x for x in report["readiness"]["lines"]), "measured and inferred are told apart"
    assert any("To be confirmed: Foam" in x for x in report["readiness"]["lines"])
    task, inputs = salon(manufacturing_verified=True)
    _, report = wo.build(task, "en", **inputs)
    assert report["readiness"]["status"] == "verified"
    task, inputs = salon(validation={"family": "sofa", "scale_known": False, "undrawn": [], "unmarked": [], "estimated": []}, manufacturing_verified=True)
    _, report = wo.build(task, "en", **inputs)
    assert report["readiness"]["status"] == "confirm", "never verified while a size is unknown"


def test_requested_and_drawn_sizes_that_differ_need_confirming():
    task, inputs = salon()
    task["spec"]["design"]["dimensions"] = {"width": 2.1, "height": 0.95, "depth": 0.85}
    _, report = wo.build(task, "en", **inputs)
    assert report["readiness"]["status"] == "confirm"
    assert any("Width 210 / 180 cm" in x for x in report["readiness"]["lines"])


@pytest.mark.parametrize("lang", ["en", "ar"])
def test_an_older_capture_that_read_the_sofa_as_a_cabinet_is_corrected(lang):
    legacy_rows = [{k: v for k, v in r.items() if k not in ("role", "label", "label_ar")} for r in ROWS]
    legacy_specs = [{"key": "handles", "value": 2, "ref": "P7"}, {"key": "shelves", "value": 1}, {"key": "back_panel", "value": 18, "ref": "P2"}, {"key": "edge_banding", "value": None}]
    task, inputs = salon(schedule=legacy_rows, specs=legacy_specs, family=None, version=23, title="Classic Salon Sofa")
    _, report = wo.build(task, lang, **inputs)
    text = " ".join(report["texts"] + report.get("flow_drawn", []))
    assert report["family"] == "sofa", "an older capture's family is read from its title"
    assert not (CABINET_EN if lang == "en" else CABINET_AR).search(text)


def test_the_room_report_numbers_a_salon_and_its_pieces_as_one_document():
    from app.api.reports import room_pdf
    room = {"task": {"id": "4f2a9c10-0000-0000-0000-000000000000", "title": "Classic Salon", "budget_max": 90000}, "picture": None,
            "rows": [{"title": "01_classic_two_seater_sofa", "qty": 2, "size": {"width": 1.8, "depth": 0.85, "height": 0.95}},
                     {"title": "02_classic_armchair", "qty": 2, "size": {"width": 0.9, "depth": 0.85, "height": 0.95}}]}
    sofa = salon()
    chair = salon(title="02_classic_armchair", family="chair")
    sofa[0]["_count"] = chair[0]["_count"] = 2
    log: list = []
    pdf = room_pdf([sofa, chair], "ar", None, None, room, log)
    assert len(pages(pdf)) == 5, "four placed pieces: the room page and one page each"
    assert [r["pages"] for r in log[0]["rows"]] == [(2, 3), (4, 5)]
    assert [r["status"] for r in log[0]["rows"]] == ["جاهز للتسعير", "جاهز للتسعير"]
