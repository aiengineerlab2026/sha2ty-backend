"""A room request's report (api/reports.py room_report): each piece of the room is a work order of its own, every
piece in one PDF, its pieces read from the plan the way the browser reads them for the drawings."""

from __future__ import annotations

import io

from reportlab.pdfgen.canvas import Canvas

from app.api.marketplace import spec_from_version
from app.api.reports import piece_item, room_pdf, room_pieces
from app.services import work_order as wo
import base64
import copy
import re

from tests.test_request_report import build, load, pages

SOFA = {"instanceId": "a", "modelId": "m1", "title": "Sofa", "glbUrl": "https://files/sofa.glb", "width_m": 2.1, "height_m": 0.9, "depth_m": 0.9,
        "partNames": {"seat": "Seat"}, "materialEdits": {"seat": {"color": "#aa8855"}}, "catalogSize": {"width": 2, "height": 0.9, "depth": 0.9}}


def test_identical_pieces_are_one_order_and_doors_or_pieces_without_a_file_are_left_out():
    items = [SOFA, {**SOFA, "instanceId": "b"}, {**SOFA, "instanceId": "c", "materialEdits": {"seat": {"color": "#000000"}}},
             {"instanceId": "d", "category": "door", "glbUrl": "https://files/door.glb"}, {"instanceId": "e", "title": "Box"}]
    groups = room_pieces(items)
    assert [g["ids"] for g in groups] == [["a", "b"], ["c"]]


def test_a_piece_becomes_a_spec_with_its_room_size_and_the_customers_materials():
    item = piece_item(SOFA)
    spec = spec_from_version({"id": "a", "title": "Sofa"}, {"id": "a", "number": 1, "data": {"item": item}})["design"]
    assert spec["dimensions"] == {"width": 2.1, "height": 0.9, "depth": 0.9}
    assert spec["parts"][0]["id"] == "seat" and spec["parts"][0]["name"] == "Seat"
    assert spec["materials"] == [{"part": "Seat", "part_id": "seat", "color": "#aa8855"}]


def test_every_piece_is_drawn_into_one_pdf():
    alone = [len(pages(build(name)[0])) for name in ("chair", "wardrobe")]
    out = io.BytesIO()
    canvas = Canvas(out, pagesize=wo.PAGE)
    for name in ("chair", "wardrobe"):
        pdf, _ = build(name, canvas=canvas)
        assert pdf == b""
    canvas.save()
    assert len(pages(out.getvalue())) == sum(alone)


def test_a_customised_piece_takes_the_carpenters_materials_from_its_saved_design():
    board = {"color": "#6b4a2b", "material": {"kind": "wood", "name": "Beech", "thickness_mm": 18}}
    item = piece_item(SOFA, {"material_edits": {"seat": board}})
    spec = spec_from_version({"id": "a", "title": "Sofa"}, {"id": "a", "number": 1, "data": {"item": item}})["design"]
    assert spec["materials"] == [{"part": "Seat", "part_id": "seat", **board}]


def _order(name: str):
    """A fixture request as a room piece: its task and the inputs its work order is drawn from."""
    task, cap = load(name)
    task = copy.deepcopy(task)
    images, views = {}, []
    for v in cap["views"]:
        url = f"https://files/{name}/{v['key']}.png"
        images[url] = base64.b64decode(v["image"])
        views.append({**{k: v[k] for k in ("key", "width", "height", "camera", "title", "technical", "dims")}, "url": url})
    task["spec"]["design"]["views"] = {"version": 11, "overall": cap["overall"], "work_order": {"complexity": cap["complexity"], "views": views, "schedule": cap["schedule"]}}
    return task, {"views": views, "images": images, "appearance": base64.b64decode(cap["appearance"]), "appearance_ai": False, "textures": {}, "model_materials": {}}


def test_the_room_report_is_a_room_page_then_one_page_a_model():
    room = {"task": {"id": "4f2a9c10-0000-0000-0000-000000000000", "title": "Classic Salon", "location": "New Cairo"},
            "picture": base64.b64decode(load("chair")[1]["appearance"]),
            "rows": [{"title": "Chair", "qty": 6, "size": {"width": 0.5, "depth": 0.55, "height": 0.9}}, {"title": "Wardrobe", "qty": 1, "size": None}]}
    pdf = room_pdf([_order("chair"), _order("wardrobe")], "en", None, None, room)
    assert pdf.startswith(b"%PDF") and pdf.count(b"%%EOF") == 1
    assert len(pages(pdf)) == 3  # the room, then each model on one page (the wardrobe alone has component pages)
    assert len(pages(build("wardrobe")[0])) > 1


def test_a_model_page_alone_keeps_its_sizes_on_the_drawing_and_its_place_in_the_document():
    task, inputs = _order("wardrobe")
    _, report = wo.build(task, "en", **inputs, canvas=Canvas(io.BytesIO(), pagesize=wo.PAGE), pages=(3, 5), one_page=True)
    assert report["pages"] == 1
    assert any(re.search(r"\b3 / 5\b", text) for text in report["texts"])


def test_lights_and_appliances_are_not_in_the_carpenters_report():
    items = [SOFA, {**SOFA, "instanceId": "l1", "title": "07_table_lamp"}, {**SOFA, "instanceId": "l2", "category": "ceiling_light", "title": "Pendant"},
             {**SOFA, "instanceId": "t", "category": "tv", "title": "TV"}, {**SOFA, "instanceId": "ar", "title": "أباجورة"}]
    assert [g["ids"] for g in room_pieces(items)] == [["a"]]
