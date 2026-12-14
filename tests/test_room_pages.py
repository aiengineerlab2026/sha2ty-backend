"""A room's piece pages (work_order.build one_page; room_pdf prints them on A3): every size large, named and set
clear of the drawing, its extension lines starting on the feature it measures; every component number tied to its
part by a leader line; each component enlarged on a card that says which sizes are estimates; nothing overlapping or cut —
for a sofa, a chair, a table, a bed and a wardrobe, in English and Arabic."""

from __future__ import annotations

import itertools
import math
import re

import pytest
from shapely.geometry import LineString, Point

from app.api.reports import room_pdf
from app.services import work_order as wo
from tests.furniture_capture import capture
from tests.test_request_report import pages
from tests.test_room_report import _order
from tests.test_salon_report import ROWS

FAMILIES = ["sofa", "chair", "table", "bed", "wardrobe"]
NAMED = {
    "sofa": {"Seat height", "Armrest height", "Backrest height", "Leg height", "Overall width", "Overall height", "Overall depth"},
    "chair": {"Seat height", "Backrest height", "Leg height", "Overall width", "Overall height", "Overall depth"},
    "table": {"Tabletop thickness", "Leg height", "Overall width", "Overall height", "Overall depth"},
    "bed": {"Headboard height", "Leg height", "Overall width", "Overall height", "Overall depth"},
    "wardrobe": {"Overall width", "Overall height", "Overall depth", "Clear opening"},
}


def piece(family: str):
    return _order("wardrobe") if family == "wardrobe" else capture(family)


def page(family: str, lang: str = "en") -> dict:
    task, inputs = piece(family)
    return wo.build(task, lang, **inputs, one_page=True, page_url="https://sha2ty.app/tasks/x")[1]


@pytest.mark.parametrize("lang", ["en", "ar"])
@pytest.mark.parametrize("family", FAMILIES)
def test_every_size_is_large_named_and_clear_of_the_drawing(family, lang):
    r = page(family, lang)
    placed = [p for v in r["views"] for p in v["placed"]]
    assert placed and r["pages"] == 1
    assert all(p.size * wo.A3_SCALE >= 16 for p in placed), "16 pt or more on the printed A3 page"
    assert not any(v["on_drawing"] for v in r["views"]), "sizes outside the drawing (a clear opening inside its own compartment)"
    overall = lambda p: str(p.dim.get("id") or "").startswith("overall")  # noqa: E731
    assert all(": " in p.text for p in placed if not overall(p)), "each part's size says what it is"
    # an overall size longer named than drawn (a narrow chair's width) may shorten its name: the header names it in full
    assert sum(": " not in p.text or p.text.split(":")[0] in ("Width", "Depth", "العرض", "العمق") for p in placed) <= 1
    if lang == "en":
        assert NAMED[family] - {"Overall width", "Overall depth"} <= {p.text.split(":")[0] for p in placed}
        assert not any(re.match(r"^[LWHD] \d", p.text) for p in placed), "never a bare L 26.1 cm"
    elif family == "sofa":
        assert {"ارتفاع المقعد", "ارتفاع مسند الذراع", "ارتفاع الظهر", "ارتفاع الرجل"} <= {p.text.split(":")[0] for p in placed}


@pytest.mark.parametrize("lang", ["en", "ar"])
@pytest.mark.parametrize("family", FAMILIES)
def test_nothing_overlaps_and_nothing_is_cut(family, lang):
    r = page(family, lang)
    for v in r["views"]:
        circles = [c for c in v["callouts"] if c.tag]
        shapes = [p.label for p in v["placed"]] + [c.circle for c in circles]
        for a, b in itertools.combinations(shapes, 2):
            assert not a.intersects(b), f"{family} {v['key']}: two labels overlap"
        assert all(v["panel"].contains(s) for s in shapes), f"{family} {v['key']}: a label is cut by its panel"
        for p, q in itertools.permutations(v["placed"], 2):
            assert not LineString([q.a, q.b]).intersects(p.label), f"{family} {v['key']}: {q.text}'s line crosses {p.text}"
            assert not any(LineString(e).intersects(p.label) for e in q.ext), f"{family} {v['key']}: {q.text}'s extension crosses {p.text}"
        for c in circles:
            if math.dist(c.at, c.anchor) > wo.CALLOUT_R:
                r_ = math.dist(c.at, c.anchor)
                leader = LineString([(c.at[0] + (c.anchor[0] - c.at[0]) * wo.CALLOUT_R / r_, c.at[1] + (c.anchor[1] - c.at[1]) * wo.CALLOUT_R / r_), c.anchor])
                assert not any(leader.intersects(p.label) for p in v["placed"]), f"{family}: {c.tag}'s leader crosses a size"


@pytest.mark.parametrize("family", FAMILIES)
def test_each_size_ends_on_the_feature_it_measures(family):
    for v in page(family)["views"]:
        for p in v["placed"]:
            a, b = p.dim["_a"], p.dim["_b"]
            assert abs(math.dist(p.a, p.b) - math.dist(a, b)) < 0.01, "the line as long as the measured edge"
            if p.dim.get("_level"):  # a level: its extension line leaves the feature at the level it names
                top = max(a[1], b[1])
                assert abs(p.ext[0][0][1] - top) < 0.01 and abs(p.b[1] - top) < 0.01
                assert abs(p.centre[1] - top) <= p.size * 1.3 + 1.5, "the name level with what it measures"
            else:
                for (start, end), measured, line_end in zip(p.ext, (a, b), (p.a, p.b)):
                    assert abs(math.dist(start, measured) - wo.GAP) < 0.01, "the extension starts on the measured point"
                    assert math.dist(end, line_end) <= 2.01, "and runs to the dimension line's end"


@pytest.mark.parametrize("family", ["sofa", "chair", "table", "bed"])
def test_every_component_is_numbered_on_its_part_with_a_leader(family):
    r = page(family)
    main = next(v for v in r["views"] if v["key"] == "main")
    tagged = [c for c in main["callouts"] if c.tag]
    assert {c.tag for c in tagged} == {row["ref"] for row in wo.manufacturing_rows(r["schedule"])}
    for c in tagged:
        assert c.anchor is not None
        assert math.dist(c.at, c.anchor) > wo.CALLOUT_R or c.circle.contains(Point(c.anchor)), "never a floating number"


@pytest.mark.parametrize("family", FAMILIES)
def test_components_are_cards_with_their_picture_sizes_and_estimates_never_a_table(family):
    r = page(family)
    assert not hasattr(wo, "draw_table") and "table_rows" not in r, "no table anywhere on a room page"
    assert wo.CARD_DIM_PT * wo.A3_SCALE >= 16 and wo.ROOM_DIM_PT * wo.A3_SCALE >= 16, "16 pt or more on the printed A3 page"
    drawn = [ref for card in r["cards"] for ref in card["refs"]] + r["more_refs"]
    assert sorted(drawn) == sorted(row["ref"] for row in wo.manufacturing_rows(r["schedule"])), "every component on a card (or named under them)"
    for card in r["cards"]:
        if "part" in card:  # its width and height drawn on it
            assert card["across"] in r["texts"] and card["up"] in r["texts"]
            assert card["across"].startswith("≈") == card["est"], "an estimate's sizes are marked, never shown as cutting sizes"
    if family == "sofa":
        leg = next(card for card in r["cards"] if card["refs"] == [row["ref"] for row in r["schedule"] if row["name"] == "Leg"])
        assert leg["qty"] == 4 and not leg["est"], "four identical legs: one card, ×4"
        frame = next(card for card in r["cards"] if "≈ W 200 × D 90 × H 18 cm" in card["texts"])
        assert frame["est"]


def test_genuinely_identical_components_are_one_card():
    legs = dict(ROWS[4])
    groups = wo.component_groups([legs, {**legs, "ref": "P9", "ids": ["legs_2"]}, dict(ROWS[0])], [], {}, "en", wo.L["en"], "sofa")
    assert sorted((g["refs"], g["qty"]) for g in groups) == [(["P1"], 1), (["P5", "P9"], 8)]


@pytest.mark.parametrize("lang", ["en", "ar"])
def test_the_classic_salon_is_seven_a3_pages(lang):
    from tests.furniture_capture import salon_room
    orders, room = salon_room()
    log: list = []
    pdf = room_pdf(orders, lang, None, None, room, log)
    assert len(pages(pdf)) == 7, "the room page, then one page per placed piece (two armchairs)"
    sizes = set(re.findall(rb"/MediaBox \[\s*0 0 ([\d.]+) ([\d.]+)\s*\]", pdf))
    assert {(round(float(w)), round(float(h))) for w, h in sizes} == {(1191, 842)}, "A3 landscape"
    for report in log[1:]:
        assert report["cards"] and all(card["picture"] for card in report["cards"]), "each component enlarged from its elevation"
        assert not [c for v in report["views"] for c in v["callouts"] if not c.tag], "no size dropped to a note"


@pytest.mark.parametrize("lang", ["en", "ar"])
def test_a_room_of_five_pieces_is_six_a3_pages(lang):
    orders = [piece(f) for f in FAMILIES]
    room = {"task": {"id": "4f2a9c10-0000-0000-0000-000000000000", "title": "Family Home", "budget_max": 150000}, "picture": None,
            "rows": [{"title": o[0]["title"], "qty": 1, "size": None} for o in orders]}
    log: list = []
    pdf = room_pdf(orders, lang, None, None, room, log)
    assert len(pages(pdf)) == 6
    sizes = set(re.findall(rb"/MediaBox \[\s*0 0 ([\d.]+) ([\d.]+)\s*\]", pdf))
    assert {(round(float(w)), round(float(h))) for w, h in sizes} == {(1191, 842)}, "A3 landscape"
    assert [r["family"] for r in log[1:]] == ["sofa", "chair", "table", "bed", "storage"]
