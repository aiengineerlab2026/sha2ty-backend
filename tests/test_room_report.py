"""A room request's report (api/reports.py room_report): the room's page, then one page for every placed piece, all
in one PDF, its pieces read from the plan the way the browser reads them for the drawings."""

from __future__ import annotations

import io

from reportlab.pdfgen.canvas import Canvas

from app.api.marketplace import spec_from_version
from app.api.reports import piece_item, room_pdf, room_pieces
from app.services import work_order as wo
import base64
import copy
import re

import pytest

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


@pytest.mark.parametrize("lang", ["en", "ar"])
def test_five_placed_pieces_make_six_pages_one_per_piece(lang, monkeypatch):
    room = {"task": {"id": "4f2a9c10-0000-0000-0000-000000000000", "title": "Classic Salon", "location": "New Cairo", "budget_max": 90000},
            "picture": base64.b64decode(load("chair")[1]["appearance"]),
            "rows": [{"title": "Chair", "qty": 4, "size": {"width": 0.5, "depth": 0.55, "height": 0.9}}, {"title": "Wardrobe", "qty": 1, "size": None}]}
    chair, wardrobe = _order("chair"), _order("wardrobe")
    chair[0]["_count"] = 4  # four identical chairs placed: four pages, one plan
    planned = []
    real = wo.plan_order
    monkeypatch.setattr(wo, "plan_order", lambda *a, **k: planned.append(1) or real(*a, **k))
    log: list = []
    pdf = room_pdf([chair, wardrobe], lang, None, None, room, log)
    assert pdf.startswith(b"%PDF") and pdf.count(b"%%EOF") == 1
    assert len(pages(pdf)) == 6, "the room page, then exactly one page per placed piece"
    assert len(planned) == 2, "identical pieces reuse one plan and one set of drawings"
    assert [r["pages"] for r in log[0]["rows"]] == [(2, 5), (6, 6)], "the room page points at each piece's pages"
    assert all(r["pages"] == 1 and r["cards"] for r in log[1:]), "each piece page carries its component cards"
    numbers = sorted(int(m) for report in log[1:] for t in report["texts"] for m in re.findall(r"\b(\d+) / 6\b", t))
    assert numbers == [2, 3, 4, 5, 6], "one document, numbered once, in order"
    if lang == "en":
        assert any("· 3/4" in t for report in log[1:] for t in report["texts"]), "identical pieces are told apart"


def test_a_room_piece_page_lists_every_component_in_brief():
    task, inputs = _order("wardrobe")
    _, report = wo.build(task, "en", **inputs, one_page=True)
    assert report["pages"] == 1
    refs = [r["ref"] for r in report["schedule"]]
    drawn = [ref for card in report["cards"] for ref in card["refs"]] + report["more_refs"]
    assert sorted(drawn) == sorted(r["ref"] for r in wo.manufacturing_rows(report["schedule"]))


def test_the_room_page_names_each_piece_readably_with_its_pages_and_the_total_budget_once():
    task = {"id": "4f2a9c10-0000-0000-0000-000000000000", "title": "Classic Salon", "budget_min": 60000, "budget_max": 90000, "deadline": "2027-02-01"}
    rows = [{"title": "01_classic_two_seater_sofa", "qty": 2, "size": {"width": 1.8, "depth": 0.85, "height": 0.95}, "pages": (2, 5), "status": "Ready for quotation", "ready": True}]
    said = " ".join(wo.draw_room_page(Canvas(io.BytesIO(), pagesize=wo.PAGE), task, "en", None, rows, 1, 9, "Mona"))
    assert "Classic two seater sofa" in said and "01_classic" not in said
    assert "2–5" in said and "180 × 85 × 95" in said
    assert said.count("Total room budget") == 1 and "Mona" in said and "#4F2A9C10" in said
    task_, inputs = _order("chair")
    task_ = {**task_, "budget_min": None, "budget_max": None}
    _, report = wo.build(task_, "en", **inputs)
    assert not any("Budget" in t for t in report["texts"]), "a piece of the room never shows the room's budget as its own"


def test_a_model_keeps_its_place_in_the_document():
    task, inputs = _order("wardrobe")
    _, report = wo.build(task, "en", **inputs, canvas=Canvas(io.BytesIO(), pagesize=wo.PAGE), pages=(3, 12))
    assert report["pages"] > 1
    assert any(re.search(r"\b3 / 12\b", text) for text in report["texts"]) and any(re.search(r"\b4 / 12\b", text) for text in report["texts"])


def test_lights_and_appliances_are_not_in_the_carpenters_report():
    items = [SOFA, {**SOFA, "instanceId": "l1", "title": "07_table_lamp"}, {**SOFA, "instanceId": "l2", "category": "ceiling_light", "title": "Pendant"},
             {**SOFA, "instanceId": "t", "category": "tv", "title": "TV"}, {**SOFA, "instanceId": "ar", "title": "أباجورة"}]
    assert [g["ids"] for g in room_pieces(items)] == [["a"]]


def test_room_inputs_reuse_the_models_render_and_read_each_drawing_once(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from app.api import reports

    async def no_ai(*_a, **_k):
        raise AssertionError("a room's report never asks for a generated picture")
    monkeypatch.setattr(reports.report_photos, "appearance", no_ai)
    monkeypatch.setattr(reports, "get_settings", lambda: SimpleNamespace())
    monkeypatch.setattr(reports, "file_prefixes", lambda _s: ("https://files/",))
    monkeypatch.setattr(reports, "_model_materials", lambda *_a: asyncio.sleep(0, {}))
    task, inputs = _order("chair")
    work = task["spec"]["design"]["views"]["work_order"]
    work["appearance_url"] = work["views"][0]["url"]
    work["views"] = work["views"] + work["views"][:1]  # the same picture twice is read once
    asked: list[str] = []

    class Client:
        async def get(self, url, **_):
            asked.append(url)
            return SimpleNamespace(status_code=200, content=inputs["images"][url])
    got = asyncio.run(reports.room_inputs(Client(), None, [task]))[0]
    assert got["appearance"] == inputs["images"][work["appearance_url"]] and got["appearance_ai"] is False
    assert sorted(asked) == sorted(list(inputs["images"]) + [work["appearance_url"]])
