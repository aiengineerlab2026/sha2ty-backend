"""The one-page carpenter work order (services/work_order.py) on real captures: the dining-chair request (request
7f3d74ad: six chairs, walnut legs, green linen, an added central support leg) and a mirrored wardrobe with doors,
drawers, dividers and added shelves (fe50d3ca). Their drawings and dimension data come from the frontend capture
(lib/designs/captureViews.ts); every check runs on the PDF that is built and on its laid-out label polygons."""

from __future__ import annotations

import base64
import copy
import json
import math
import re
from pathlib import Path
from uuid import UUID

import pytest
from shapely.geometry import LineString, Point

from app.api.reports import may_see, page_link
from app.services import work_order as wo

FIX = Path(__file__).parent / "fixtures" / "work_order"


def load(name: str) -> tuple[dict, dict]:
    data = json.loads((FIX / f"{name}.json").read_text())
    return data["task"], data["capture"]


def build(name: str, lang: str = "ar", **extra):
    task, cap = load(name)
    task = copy.deepcopy(task)
    images, views = {}, []
    for v in cap["views"]:
        url = f"https://files/{v['key']}.png"
        images[url] = base64.b64decode(v["image"])
        views.append({**{k: v[k] for k in ("key", "width", "height", "camera", "title", "technical", "dims")}, "url": url})
    task["spec"]["design"]["views"] = {"version": 11, "overall": cap["overall"], "work_order": {"complexity": cap["complexity"], "views": views, "schedule": cap["schedule"]}}
    return wo.build(task, lang, views=views, images=images, appearance=base64.b64decode(cap["appearance"]), page_url=extra.pop("page_url", "https://sha2ty.app/tasks/x"), **extra)


def pages(pdf: bytes) -> list[str]:
    return re.findall(rb"/Type /Page\b[^s]", pdf)


def labels(report: dict) -> list:
    return [p for v in report["views"] for p in v["placed"]]


@pytest.fixture(scope="module", params=["ar", "en"])
def chair(request):
    return build("chair", request.param)


@pytest.fixture(scope="module", params=["ar", "en"])
def wardrobe(request):
    return build("wardrobe", request.param)


# ---- one page, landscape ----


def _on_the_page(report):
    for key in ("header", "aside", "footer"):  # every region on the page, inside its margins
        x, y, w, h = report["regions"][key]
        assert x >= wo.MARGIN - 0.01 and y >= wo.MARGIN - 0.01 and x + w <= wo.PW - wo.MARGIN + 0.01 and y + h <= wo.PH - wo.MARGIN + 0.01
    for x, y, w, h in report["regions"]["views"]:
        assert x >= wo.MARGIN - 0.01 and y >= wo.MARGIN - 0.01 and x + w <= wo.PW - wo.MARGIN + 0.01 and y + h <= wo.PH - wo.MARGIN + 0.01
        assert h > 400, "the drawings take the space the component table used"


@pytest.mark.parametrize("lang", ["ar", "en"])
def test_a_simple_piece_is_its_assembly_and_its_printed_schedule(lang):
    pdf, report = build("chair", lang)
    assert len(pages(pdf)) == 2, "compact, but the component schedule and specifications are never left out"
    assert b"/MediaBox [ 0 0 841.8898 595.2756 ]" in pdf
    assert report["pages"] == 2 and report["schedule_pages"] == 1
    assert "1 / 2" in " ".join(report["texts"]) and "2 / 2" in " ".join(report["texts"])
    assert set(report["schedule_rows_drawn"]) == {r["ref"] for r in report["schedule"]}, "every component has its schedule row"
    _on_the_page(report)


@pytest.mark.parametrize("lang", ["ar", "en"])
def test_a_complex_piece_adds_component_pages_instead_of_crowding(lang):
    pdf, report = build("wardrobe", lang)
    assert report["pages"] == len(pages(pdf)) >= 2
    assert b"/MediaBox [ 0 0 841.8898 595.2756 ]" in pdf
    assert f"1 / {report['pages']}" in " ".join(report["texts"])
    assert report["piece_count"] > 4 and report["schedule_shown"] == 0
    _on_the_page(report)


# ---- the dining chair ----


def test_the_chair_order_says_six_chairs_and_its_real_sizes(chair):
    _, report = chair
    text = " ".join(report["texts"])
    assert re.search(r"(Quantity: 6 pcs|الكمية: 6 قطعة)", text)
    # each overall size labelled on its own (never an "a × b × c" Arabic text can reverse)
    assert re.search(r"(Width: 50 cm|العرض: 50 سم)", text) and re.search(r"(Height: 82\.7 cm|الارتفاع: 82\.7 سم)", text) and re.search(r"(Depth: 53\.8 cm|العمق: 53\.8 سم)", text)
    drawn = {p.text for p in labels(report)}
    assert any(re.search(r"(W|عرض) 50 ", t) for t in drawn) and any(re.search(r"(H|ارتفاع) 82\.7", t) for t in drawn) and any(re.search(r"(D|عمق) 53\.8", t) for t in drawn)
    assert any("55.3" in t for t in drawn), "seat height from the floor"
    assert any(t.startswith(("48.1", "27.4")) for t in drawn), "backrest on the backrest"


def test_the_legs_are_legs_not_a_44_cm_board(chair):
    _, report = chair
    rows = {r["ref"]: r for r in report["schedule"]}
    legs = next(r for r in rows.values() if r["kind"] == "leg" and not r["added"])
    assert legs["quantity"] == 4 and legs["dims"]["length"] == 44.4 and "thickness" not in legs["dims"]
    assert max(legs["dims"]["cross_a"], legs["dims"]["cross_b"]) < 5
    support = next(r for r in rows.values() if r["kind"] == "leg" and r["added"])  # the customer's extra leg, its own row
    assert support["quantity"] == 1
    for r in report["schedule"]:
        assert r["kind"] != "board" or r["dims"]["thickness"] <= 60, r  # no board thicker than 6 cm, ever
    text = " ".join(report["texts"])
    assert "44.4 × " not in text.replace("× 44.4", ""), "44.4 is a length, never a board side"
    assert any(t.endswith(("44.4 سم", "44.4 cm")) for t in (p.text for p in labels(report))), "one leg's length drawn on the leg"


def test_materials_are_the_customers_walnut_and_green_linen(chair):
    _, report = chair
    names = " ".join(f"{m['name']} {m.get('detail', '')}" for m in report["materials"])
    assert re.search(r"(Walnut|جوز)", names) and re.search(r"(كتان اخضر)", names)
    assert re.search(r"(Upholstery fabric|قماش تنجيد)", names)
    assert "كما في التصميم" not in names and "As designed" not in names
    text = " ".join(report["texts"])
    assert "كابيتونيه" in text and "رجل وسطية" in text, "the customer's requirements, in full"


# ---- the wardrobe ----


def test_the_wardrobe_shows_closed_and_opened_states(wardrobe):
    _, report = wardrobe
    views = {v["key"]: v for v in report["views"]}
    assert set(views) == {"closed", "open"}
    closed = [p.dim for p in views["closed"]["placed"]]
    opened = [p.dim for p in views["open"]["placed"]]
    assert {"overall:0", "overall:1"} <= {d["id"] for d in closed}, "exterior sizes on the closed view"
    views_c = next(v for v in report["views"] if v["key"] == "closed")
    assert not any(str(d["id"]).startswith(("door", "drawer")) for d in closed), "cutting sizes are not on the assembly"
    assert len({co.tag for co in views_c["callouts"] if co.tag}) >= 3, "component numbers on the closed view"
    assert any("168.4" in t for t in report["texts"]), "a door's cutting length is on its own drawing"
    assert any(d["label"].startswith("compartment") for d in opened), "interior clear sizes on the opened view"
    assert not any(d["label"].startswith("compartment") for d in closed)
    assert "overall:2" in {d["id"] for d in opened}  # depth where it shows


def test_overall_sizes_are_outermost_on_their_side(wardrobe):
    _, report = wardrobe
    closed = next(v for v in report["views"] if v["key"] == "closed")
    by = {p.dim["id"]: p for p in closed["placed"]}
    height = by["overall:1"]
    inner = [p for p in closed["placed"] if p.dim["chain"] == "y:right" and p.dim["id"] != "overall:1"]
    for p in inner:  # on the right side: the overall height's line is the furthest out
        assert height.a[0] >= p.a[0] - 0.5


def test_a_size_without_room_points_at_its_schedule_row_never_a_paragraph(wardrobe):
    _, report = wardrobe
    refs = {r["ref"] for r in report["schedule"]}
    for v in report["views"]:
        for co in v["callouts"]:
            assert co.tag is None or co.tag in refs, "the marker is the component's own schedule ID"
            assert co.tag or co.text  # one without a component (a clear space) is in the construction details
    assert not any("غير مرسوم" in t or "Not drawn" in t for t in report["texts"]), "no list of sizes under the drawings"


def test_the_schedule_groups_only_identical_parts_and_counts_hardware_as_sets(wardrobe):
    _, report = wardrobe
    rows = report["schedule"]
    shelves = [r for r in rows if re.search(r"shelf", r["name"], re.I)]
    assert len({(r["dims"]["length"], r["dims"]["width"]) for r in shelves}) == len(shelves), "different shelves: different rows"
    hardware = [r for r in rows if r["kind"] == "hardware"]
    assert {r["name"] for r in hardware} <= {"Handle", "Lock", "Hinge", "Slide"}
    assert not any(re.search(r"tooth|keyway|blade", r["name"], re.I) for r in rows), "lock fragments are one lock set"
    glass = [r for r in rows if r["kind"] == "glass"]
    assert len(glass) == 1 and glass[0]["dims"]["thickness"] <= 10, "only the mirror is glass, not its surround or backing"
    assert report["schedule_total"] == len(rows) and report["schedule_shown"] == 0, "the full list is kept; the page has no component table"


# ---- the dimension engine on the final page ----


@pytest.mark.parametrize("name", ["chair", "wardrobe"])
@pytest.mark.parametrize("lang", ["ar", "en"])
def test_no_label_touches_another_label_or_line_and_none_leaves_its_view(name, lang):
    _, report = build(name, lang)
    for v in report["views"]:
        x, y, w, h = v["region"]
        placed = v["placed"]
        for i, p in enumerate(placed):
            minx, miny, maxx, maxy = p.label.bounds
            assert minx >= x - 0.01 and maxx <= x + w + 0.01 and miny >= y - 0.01 and maxy <= y + h + 0.01, "clipped"
            for q in placed[i + 1:]:
                assert not p.label.intersects(q.label), (p.text, q.text)
                assert not p.label.intersects(LineString([q.a, q.b])), (p.text, q.text)
            assert p.size >= wo.DIM_MIN_PT


@pytest.mark.parametrize("name", ["chair", "wardrobe"])
def test_labels_run_parallel_to_their_line_and_never_upside_down(name):
    _, report = build(name, "ar")
    for p in labels(report):
        line = math.degrees(math.atan2(p.b[1] - p.a[1], p.b[0] - p.a[0]))
        assert -90 < p.angle <= 90
        assert abs(math.sin(math.radians(p.angle - line))) < 1e-6, "parallel"


def _dims(*specs, ids=None):
    return [{"id": (ids or {}).get(i, f"d{i}"), "ref": None, "label": "width", "value": v, "unit": "cm", "a": a, "b": b, "n": n, "priority": pr, "chain": ch, "rank": rk, "placement": pl, "visible": True}
            for i, (v, a, b, n, pr, ch, rk, pl) in enumerate(specs)]


def test_parallel_lanes_individual_nearest_overall_outermost():
    # two doors side by side and the overall width, all on the bottom side of a 400 × 400 px model
    dims = _dims((60, (100, 500), (300, 500), (0, 1), 2, "x:bottom", 0, "outside"), (60, (300, 500), (500, 500), (0, 1), 2, "x:bottom", 0, "outside"),
                 (120, (100, 500), (500, 500), (0, 1), 1, "x:bottom", 9, "outside"), ids={2: "overall:0"})
    lay = wo.layout_view(dims, (0, 0, 300, 300), (0, 0, 300, 300), (600, 600), None, wo.L["en"])
    by = {p.dim["id"]: p for p in lay.placed}
    assert set(by) == {"d0", "d1", "overall:0"} and not lay.callouts
    assert by["d0"].a[1] == by["d1"].a[1], "the doors share a lane"
    assert by["overall:0"].a[1] < by["d0"].a[1], "the overall width is outside them (further down the page)"
    assert by["overall:0"].angle == 0 and by["d0"].text == "60 cm" and by["overall:0"].text == "W 120 cm"


def test_vertical_and_diagonal_labels_rotate_with_their_lines():
    dims = _dims((180, (500, 100), (500, 500), (1, 0), 1, "y:right", 9, "outside"), (53.8, (100, 380), (300, 440), (-0.287, 0.958), 1, "z:side", 9, "outside"))
    lay = wo.layout_view(dims, (0, 0, 300, 300), (0, 0, 300, 300), (600, 600), None, wo.L["ar"])
    by = {p.dim["id"]: p for p in lay.placed}
    assert by["d0"].angle == 90, "a vertical size reads bottom to top"
    assert -30 < by["d1"].angle < -10, "a diagonal one follows its edge"


def test_dense_shelving_never_overlaps_and_keeps_every_size():
    # ten shelf widths stacked 8 px apart: most cannot all sit on their shelves; the rest become callouts
    specs = [(57.3 + i, (100, 100 + 8 * i), (400, 100 + 8 * i), (0, -1), 2, "inside", 0, "inside") for i in range(10)]
    lay = wo.layout_view(_dims(*specs), (0, 0, 250, 250), (0, 0, 250, 250), (500, 500), None, wo.L["en"])
    assert len(lay.placed) + len(lay.callouts) == 10
    for i, p in enumerate(lay.placed):
        for q in lay.placed[i + 1:]:
            assert not p.label.intersects(q.label)
    for i, co in enumerate(lay.callouts):
        for q in lay.callouts[i + 1:]:
            assert not co.circle.intersects(q.circle)


def test_a_short_edge_puts_its_arrows_outside_and_its_label_beside():
    dims = _dims((1.8, (200, 300), (206, 300), (0, 1), 2, "x:bottom", 0, "outside"))
    dims[0]["label"], dims[0]["unit"], dims[0]["value"] = "thickness", "mm", 18
    lay = wo.layout_view(dims, (0, 0, 300, 300), (0, 0, 300, 300), (600, 600), None, wo.L["ar"])
    p = lay.placed[0]
    assert p.short and "18" in p.text and "مم" in p.text
    mid = Point((p.a[0] + p.b[0]) / 2, (p.a[1] + p.b[1]) / 2)
    assert not p.label.contains(mid), "the label is beside the short line, not crammed on it"


def test_a_dimension_hidden_in_one_view_is_not_called_out_when_another_view_draws_it():
    shown = {"P4:length:12"}
    dims = _dims((12, (100, 100), (100, 160), (1, 0), 2, "inside", 0, "inside"))
    dims[0].update(ref="P4", label="length", visible=False)
    lay = wo.layout_view(dims, (0, 0, 300, 300), (0, 0, 300, 300), (600, 600), None, wo.L["en"], shown=shown)
    assert not lay.callouts and not lay.placed


# ---- older captures, notes, permissions, no validation output ----


def test_an_older_capture_still_makes_one_page_and_never_a_fake_board_thickness():
    task, _ = load("chair")
    legacy = json.loads((FIX / "chair_legacy_views.json").read_text())
    task = copy.deepcopy(task)
    task["spec"]["design"]["views"] = legacy
    pdf, report = wo.build(task, "ar", views=[], images={})
    assert len(pages(pdf)) == 2  # the legacy assembly and its schedule
    legs = next(r for r in report["schedule"] if r["name"] == "Legs")
    assert legs["kind"] == "assembly" and legs["envelope"] and "thickness" not in legs["dims"], "a fused legs envelope is an assembly, not a 44.4 cm board"
    assert legs["verify"]
    assert not any("يُراجع قبل التنفيذ" in t or "Verify before fabrication" in t for t in report["texts"]), "no confirmation demand on the page"


def test_long_customer_instructions_are_never_cut_silently():
    long = " ".join(["رف إضافي بارتفاع ٣٠ سم في الجزء الأيسر، وأدراج بمجاري ثلاثية، وتشطيب لاكيه مطفي."] * 30)
    task, cap = load("chair")
    task = copy.deepcopy(task)
    task["description"] = long
    images, views = {}, []
    for v in cap["views"]:
        images[f"u/{v['key']}"] = base64.b64decode(v["image"])
        views.append({**v, "url": f"u/{v['key']}"})
    task["spec"]["design"]["views"] = {"version": 11, "overall": cap["overall"], "work_order": {"complexity": "simple", "views": views, "schedule": cap["schedule"]}}
    pdf, report = wo.build(task, "ar", views=views, images=images, page_url="https://sha2ty.app/tasks/x")
    assert report["notes_cut"] and any("التكملة في الطلب الكامل" in t for t in report["texts"]), "the sidebar says the rest follows"
    flowed = " ".join(report["flow_drawn"])
    assert flowed.count("ثلاثية") == 30, "the full requirements are printed on the schedule pages, never cut"
    assert len(pages(pdf)) == report["pages"] >= 2, "more pages rather than hidden text"


def test_no_technical_validation_text_on_the_page(wardrobe):
    _, report = wardrobe
    text = " ".join(report["texts"]).lower()
    for word in ("flicker", "intersect", "pass through", "uv", "confidence", "needs_repair", "z-fighting", "validation"):
        assert word not in text


def test_the_customer_name_and_qr_link_only_when_they_should_be():
    pdf, report = build("chair", "en", customer=None, page_url=None)
    assert not any(t.startswith("Customer:") for t in report["texts"])
    task = UUID("7f3d74ad-0000-4000-8000-000000000000")
    assert page_link(f"https://sha2ty.app/tasks/{task}", task) == f"https://sha2ty.app/tasks/{task}"
    assert page_link(f"http://localhost:3001/tasks/{task}", task)
    for bad in (f"http://evil.example/tasks/{task}", f"https://sha2ty.app/tasks/{task}?x=1", "javascript:alert(1)", f"https://sha2ty.app/admin/{task}", None):
        assert page_link(bad, task) is None


def test_who_may_download_a_report():
    task = {"customer_id": "c", "status": "published", "audience": "open"}
    assert may_see(task, "c", None, [])
    assert may_see(task, "v", {"status": "approved"}, [])
    assert not may_see(task, "v", {"status": "pending"}, [])
    assert not may_see({**task, "audience": "vendor_exclusive", "exclusive_vendor_id": "other"}, "v", {"status": "approved"}, [])
    assert may_see({**task, "status": "awarded"}, "v", {"status": "approved"}, [{"vendor_id": "v"}])


# ---- the regression wardrobe 7CC14255: interior view, closed dimensions, materials, schedule ----


def build_grey(lang: str):
    data = json.loads((FIX / "grey_wardrobe.json").read_text())
    task, cap = copy.deepcopy(data["task"]), data["capture"]
    images, views = {}, []
    for v in cap["views"]:
        url = f"https://files/{v['key']}.png"
        images[url] = base64.b64decode(v["image"])
        views.append({**{k: v[k] for k in ("key", "width", "height", "camera", "title", "technical", "dims", "blocks")}, "url": url})
    task["spec"]["design"]["views"] = {"version": 12, "overall": cap["overall"], "work_order": {"complexity": cap["complexity"], "views": views, "schedule": cap["schedule"], "specs": cap["specs"]}}
    return wo.build(task, lang, views=views, images=images, appearance=base64.b64decode(cap["appearance"]), model_materials=data["model_materials"], page_url="https://sha2ty.app/tasks/x")


@pytest.fixture(scope="module", params=["ar", "en"])
def grey(request):
    return build_grey(request.param)


def test_7cc14255_landscape_pages_with_its_labelled_requested_sizes(grey):
    pdf, report = grey
    assert len(pages(pdf)) == report["pages"] >= 2 and b"/MediaBox [ 0 0 841.8898 595.2756 ]" in pdf
    text = " ".join(report["texts"])
    for pattern in (r"(Width: 180 cm|العرض: 180 سم)", r"(Height: 240 cm|الارتفاع: 240 سم)", r"(Depth: 60 cm|العمق: 60 سم)"):
        assert re.search(pattern, text)


def test_the_interior_view_hides_the_doors_and_keeps_the_cabinet_depth(grey):
    _, report = grey
    views = {v["key"]: v for v in report["views"]}
    assert set(views) == {"closed", "interior"}
    inner = [p.dim for p in views["interior"]["placed"]]
    assert any(d["label"].startswith("compartment") for d in inner), "the bays' clear sizes on the interior"
    depth = next(d for d in inner if d["id"] == "overall:2")
    assert depth["value"] == 60, "the cabinet's depth, never the open-door envelope (104.8)"
    text = " ".join(report["texts"])
    assert re.search(r"(Door opening clearance: 104\.8 cm|المساحة المطلوبة لفتح الباب: 104\.8 سم)", text), "the clearance, labelled as such"
    assert re.search(r"(doors hidden for clarity|بدون الأبواب للتوضيح)", text)


def test_door_and_drawer_sizes_are_on_their_own_drawings(grey):
    _, report = grey
    closed = next(v for v in report["views"] if v["key"] == "closed")
    assert not any(p.dim["placement"] == "inside" and p.dim["label"] in ("width", "height") for p in closed["placed"])
    refs = {r["ref"] for r in report["schedule"]}
    tags = {co.tag for co in closed["callouts"] if co.tag}
    assert tags and tags <= refs, "a marker is the component's schedule ID"
    text = " ".join(report["texts"])
    assert "110.4" in text and "86.5" in text, "a door and a drawer front, with their cutting sizes"
    for p in closed["placed"]:  # no label covers hardware
        for b in closed["blocks"]:
            assert not p.label.intersects(b)


def test_materials_are_grouped_specified_and_every_reference_resolves(grey):
    _, report = grey
    mats = {m["ref"]: m for m in report["materials"]}
    assert len(mats) == 3, "veneer frame, grey painted fronts, dark plinth (not one material per sampled colour)"
    used = {report["mat_of"][r["ref"]] for r in report["schedule"]}
    assert used <= set(mats) and set(report["materials_drawn"]) == set(mats), "every M-reference listed"
    for m in mats.values():
        assert "كما في التصميم" not in m["name"] and "As designed" not in m["name"]
        assert m["source"] == "model", "from the model's analysis: an estimate"
    text = " ".join(report["texts"])
    assert not re.search(r"(confirm with the customer|يُؤكد مع العميل)", text), "no confirmation demand on the page"
    doors = next(m for m in mats.values() if "P6" in m["refs"])
    assert {"P6", "P7", "P8", "P9", "P10", "P11", "P12", "P13"} <= set(doors["refs"])


def test_grouped_rows_are_named_for_their_parts_and_the_tables_balance(grey):
    _, report = grey
    names = {r["ref"]: wo.shop_name(r, "en") for r in report["schedule"]}
    assert "Side panels" in names.values() and "Top and bottom panels" in names.values()
    assert report["schedule_columns"] == [] and report["schedule_shown"] == 0, "no component table on the page"
    assert report["schedule_total"] == 13, "every component stays in the linked specification"


def test_a_picture_on_a_part_is_its_finish():
    design = {"materials": [{"part_id": "a", "color": "#ffffff", "mapUrl": "https://files.example/crest.png"}]}
    rows = [{"ref": "P1", "ids": ["a"], "kind": "board"}]
    mats, _ = wo.materials_of(design, rows, {}, "en", {})
    assert mats[0]["texture"] == "https://files.example/crest.png"
    assert "#ffffff" not in (mats[0].get("detail") or "")


def test_a_chosen_colour_without_a_board_is_the_finish():
    rows = [{"ref": "P1", "ids": ["a"], "kind": "assembly"}]
    mats, of = wo.materials_of({"materials": [{"part_id": "a", "color": "#808080"}]}, rows, {}, "ar", {})
    assert len(mats) == 1 and mats[0]["name"] == "لون التشطيب" and "#808080" in mats[0]["detail"]
    assert of == {"P1": "M1"}


def test_a_colour_without_a_board_is_the_finish_not_an_empty_card():
    rows = [{"ref": "P1", "ids": ["a"], "kind": "board"}, {"ref": "P2", "ids": ["b"], "kind": "board"}]
    mats, of = wo.materials_of({}, rows, {"a": "#808080", "b": "#808080"}, "ar", {})
    assert len(mats) == 1 and mats[0]["name"] == "لون التشطيب" and "#808080" in mats[0]["detail"]
    assert "غير محدد" not in mats[0]["name"]
    assert of == {"P1": "M1", "P2": "M1"}


def test_nothing_known_is_not_a_material_card():
    rows = [{"ref": "P1", "ids": ["a"], "kind": "assembly", "envelope": True}]
    mats, of = wo.materials_of({}, rows, {}, "ar", {})
    assert mats == [] and of == {}


def test_a_pasted_picture_is_a_surface_pattern_not_the_board():
    design = {"materials": [{"part_id": "a", "mapUrl": "https://files.example/crest.png"}]}
    mats, _ = wo.materials_of(design, [{"ref": "P1", "ids": ["a"], "kind": "board"}], {}, "ar", {})
    assert mats[0]["name"] == "نقشة السطح" and mats[0]["texture"].endswith("crest.png")
    assert "غير محدد" not in mats[0]["name"]


def test_centimetres_stored_as_metres_are_converted_once():
    assert wo.metres_of(1.9) == 1.9
    assert wo.metres_of(190) == 1.9
    assert wo.centimetres({"width": 190, "height": 0.7, "depth": 0.6}) == {"width": 190, "height": 70, "depth": 60}


def test_where_it_sits_and_the_piece_share_one_card():
    task, cap = load("chair")
    task = copy.deepcopy(task)
    png = base64.b64decode(cap["appearance"])
    row = wo.manufacturing_rows(cap["schedule"])[0]
    images, views = {}, []
    for v in cap["views"]:
        url = f"https://files/{v['key']}.png"
        images[url] = base64.b64decode(v["image"])
        views.append({**{k: v[k] for k in ("key", "width", "height", "camera", "title", "technical", "dims")}, "url": url})
    comp = {"ref": row["ref"], "room": "half", "views": [
        {"role": "context", "url": "https://files/ctx.png", "width": 80, "height": 60, "dims": [], "summary": []},
        {"role": "isolated", "url": "https://files/iso.png", "width": 80, "height": 120, "dims": [
            {"id": "a", "ref": row["ref"], "label": "length", "value": 70, "unit": "cm", "a": [20, 20], "b": [20, 100], "n": [1, 0], "priority": 1, "chain": "y:left", "rank": 0, "placement": "outside", "visible": True},
        ], "summary": []},
        {"role": "section", "url": "https://files/sec.png", "width": 80, "height": 80, "dims": [], "summary": [{"label": "cross", "value": 4, "unit": "cm", "approximate": True}]},
    ]}
    for v in comp["views"]:
        images[v["url"]] = png
    task["spec"]["design"]["views"] = {"version": 20, "overall": cap["overall"], "work_order": {
        "complexity": "medium", "views": views, "schedule": [row], "components": [comp]}}
    pdf, report = wo.build(task, "ar", views=views, images=images)
    assert report["piece_count"] == 1 and len(report["cards"]) == 1
    assert [v["role"] for v in report["cards"][0]["views"]] == ["context", "isolated", "section"]
    assert report["cards"][0]["ref"] == row["ref"]
    assert "مكانه" in " ".join(report["texts"]) and "القطعة" in " ".join(report["texts"])
    assert len(pages(pdf)) == 3  # assembly, schedule, the component's card
    ctx, iso = report["cards"][0]["views"][0]["region"], report["cards"][0]["views"][1]["region"]
    assert ctx[0] > iso[0], "Arabic reads the location first, on the right"
    assert 0.7 < ctx[2] / iso[2] < 0.95, "about 45% for where it sits and 55% for the piece"


def test_a_paired_card_without_its_pictures_is_not_a_diagram():
    task, cap = load("chair")
    task = copy.deepcopy(task)
    row = wo.manufacturing_rows(cap["schedule"])[0]
    views = [{**{k: v[k] for k in ("key", "width", "height", "camera", "title", "dims")}, "url": "https://files/main.png", "technical": v.get("technical")} for v in cap["views"]]
    images = {"https://files/main.png": base64.b64decode(cap["appearance"]), "https://files/ctx.png": base64.b64decode(cap["appearance"])}
    comp = {"ref": row["ref"], "room": "full", "views": [
        {"role": "context", "url": "https://files/ctx.png", "width": 40, "height": 40, "dims": []},
        {"role": "isolated", "url": "https://files/missing.png", "width": 40, "height": 40, "dims": []},
    ]}
    task["spec"]["design"]["views"] = {"version": 20, "overall": cap["overall"], "work_order": {"complexity": "medium", "views": views, "schedule": [row], "components": [comp]}}
    with pytest.raises(wo.MissingDrawings) as caught:
        wo.build(task, "en", views=views, images=images)
    assert caught.value.args[0] == [row["ref"]]


def test_component_pages_stay_large_enough_to_read():
    quarter = {"room": "quarter"}
    half = {"room": "half"}
    full = {"room": "full"}
    assert [len(p) for p in wo.component_pages([quarter] * 5)] == [4, 1]
    assert [len(p) for p in wo.component_pages([half, half, quarter, full])] == [2, 1, 1]
    text = wo.dim_text({"label": "length", "value": 72, "unit": "cm", "approximate": True}, wo.L["ar"])
    assert "طول" in text and "مقاس كلي" in text and "72" in text


def test_an_assembly_is_a_reportable_component():
    row = {"ref": "P1", "kind": "assembly", "envelope": True, "group": "structure", "dims": {"width": 190, "height": 4, "depth": 70}}
    assert wo.manufacturing_rows([row, {"ref": "P2", "kind": "hardware", "group": "fittings"}]) == [row]


def test_upholstery_is_drawn_and_is_not_a_board_to_cut():
    row = {"ref": "P1", "kind": "upholstery", "group": "seating", "dims": {"width": 52, "depth": 56, "thickness": 11.3}}
    assert wo.manufacturing_rows([row, {"ref": "P2", "kind": "hardware", "group": "fittings"}]) == [row]
    text = wo.dim_text({"id": "seat:uph:thickness:1", "label": "thickness", "value": 11.3, "unit": "cm"}, wo.L["ar"])
    assert text == "تنجيد سُمك 11.3 سم"
    assert wo.size_text(row, wo.L["en"]) == "Upholstery: Width 52 · Depth 56 · Thk. 11.3 cm"


def test_a_long_name_and_the_overall_size_occupy_different_parts_of_the_header():
    task, cap = load("chair")
    task = copy.deepcopy(task)
    task["title"] = "طاولة سفرة باسم طويل جداً لا يجوز أن يغطي المقاس"
    task["spec"]["design"]["dimensions"] = {"width": 190.0, "height": 70.0, "depth": 60.0}
    images, views = {}, []
    for v in cap["views"]:
        url = f"https://files/{v['key']}.png"
        images[url] = base64.b64decode(v["image"])
        views.append({**{k: v[k] for k in ("key", "width", "height", "camera", "title", "technical", "dims")}, "url": url})
    task["spec"]["design"]["views"] = {"version": 11, "overall": {"width": 19000, "height": 7000, "depth": 6000}, "work_order": {"complexity": cap["complexity"], "views": views, "schedule": cap["schedule"]}}
    for lang in ("ar", "en"):
        _, report = wo.build(task, lang, views=views, images=images, appearance=base64.b64decode(cap["appearance"]), customer="Alaa")
        text = " ".join(report["texts"])
        assert ("العرض: 190 سم" in text) or ("Width: 190 cm" in text)
        assert "19000" not in text and "19,000" not in text
        stack, panel, badge = report["header"]["stack"], report["header"]["panel"], report["header"]["badge"]
        assert stack[0] + stack[2] <= panel[0] + 0.5 or panel[0] + panel[2] <= stack[0] + 0.5
        assert badge[0] + badge[2] <= panel[0] + 0.5 or panel[0] + panel[2] <= badge[0] + 0.5


def test_customer_choices_win_and_board_differs_from_finish():
    design = {"materials": [{"part_id": "a", "material": {"kind": "wood", "name": "MDF", "wood_type": "mdf", "thickness_mm": 18, "finish": {"name": "قشرة جوز", "wood_type": "veneer"}}}]}
    rows = [{"ref": "P1", "ids": ["a"], "kind": "board", "dims": {"length": 100, "width": 40, "thickness": 18}}]
    mats, _ = wo.materials_of(design, rows, {}, "ar", {"a": {"class": "solid_wood", "color": "#7B5B3A"}})
    assert mats[0]["name"].startswith("MDF") and "18" in mats[0]["name"], "the board and its thickness"
    assert "قشرة جوز" in mats[0]["detail"], "the veneer is the surface, never the board"
    assert wo.size_text(rows[0], wo.L["ar"], 20).endswith("(الخامة المختارة: 20 مم)"), "a different chosen thickness is shown, not swapped in"


def test_columns_balance_and_short_schedules_stay_one_table():
    assert [len(c) for c in wo._columns(list(range(13)))] == [7, 6]
    assert [len(c) for c in wo._columns(list(range(5)))] == [5]


@pytest.mark.parametrize("lang", ["ar", "en"])
def test_personalised_text_and_lighting_get_their_own_page_with_the_exact_text(lang):
    task, cap = load("chair")
    personal = {
        "texts": [
            {"text": "مُحَمَّد", "direction": "rtl", "font": "Noto Naskh Arabic", "orientation": "vertical", "align": "center", "style": "incised", "part": "Back", "part_id": "back",
             "letter_height_mm": 40, "width_mm": 32, "height_mm": 150, "depth_mm": 2.0, "finish": "Same wood as the part", "from_left_mm": 200, "from_bottom_mm": 450,
             "thickness_mm": 18, "rotation": 0, "incision": "visual", "position": [0, 0.5, 0.02], "normal": [0, 0, 1]},
            {"text": "Sara", "direction": "ltr", "font": "Alexandria", "orientation": "horizontal", "align": "start", "style": "carved", "part": "Seat", "part_id": "seat",
             "letter_height_mm": 50, "width_mm": 120, "height_mm": 40, "depth_mm": 4.0, "finish": "Walnut stain", "from_left_mm": 60, "from_bottom_mm": 300,
             "thickness_mm": None, "rotation": 90, "incision": None, "position": [0, 0.4, 0.1], "normal": [0, 1, 0]},
        ],
        "lighting": None,
        "lamp": None,
        "electrics_confirmed_by_vendor": False,
    }
    task_copy = copy.deepcopy(task)
    task_copy["spec"]["design"]["personalisation"] = personal
    pdf, report = wo.build(task_copy, lang, page_url="https://sha2ty.app/tasks/x")
    assert len(pages(pdf)) == len(pages(wo.build(copy.deepcopy(task), lang, page_url="https://sha2ty.app/tasks/x")[0])) + 1
    texts = " ".join(report["texts"])
    assert "Sara" in texts and "40 mm" in texts and "32 × 150 mm" in texts and "200 × 450 mm" in texts and "Walnut stain" in texts
    assert "مُحَمَّد" in report["texts"]  # exactly as written, marks kept (the sheet shapes it when drawing)
    P = wo.PZ[lang]
    assert P["visual"] in texts and P["vertical"] in texts and P["carved"] in texts and f"{P['wood']}: 18 mm" in texts
