"""Personalised text, lighting and letter lamps in the design document (app/schemas/design.py)."""

import pytest
from pydantic import ValidationError

from app.schemas.design import DesignData, ItemEdits, LetterLamp, TextElement

SOURCE = {"model_id": "00000000-0000-4000-8000-000000000001", "title": "Bed", "glb_url": "https://cdn/x.glb"}


def text(**extra):
    base = {
        "id": "t1", "text": "محمد", "style": "raised", "target": "headboard",
        "position": [0, 0.5, 0.02], "normal": [0, 0, 1], "size": 0.06, "depth": 0.003, "color": "#1f2937",
    }
    return {**base, **extra}


def test_text_round_trips_through_a_saved_design():
    data = DesignData.model_validate({
        "schema": "sha2ty.design/1", "kind": "item",
        "item": {"source": SOURCE, "material_edits": {}, "text_elements": [text(), text(id="t2", text="Sara", style="carved", finish="walnut", align="start",
                                                                              width=0.12, height=0.04, placement={"from_left": 0.2, "from_bottom": 0.5, "thickness": 0.018})],
                 "lighting": {"on": False, "color": "#ffd59a", "intensity": 0.6, "kelvin": 3000}},
    })
    dumped = data.dump()["item"]
    assert [t["text"] for t in dumped["text_elements"]] == ["محمد", "Sara"]
    assert dumped["lighting"] == {"on": False, "color": "#ffd59a", "intensity": 0.6, "kelvin": 3000}


def test_older_designs_without_text_stay_valid_and_unchanged():
    data = DesignData.model_validate({"schema": "sha2ty.design/1", "kind": "item", "item": {"source": SOURCE, "material_edits": {}}})
    item = data.dump()["item"]
    assert "text_elements" not in item and "lighting" not in item and "lamp" not in item


def test_bidi_controls_are_removed_and_arabic_marks_kept():
    t = TextElement.model_validate(text(text="‮مُحَمَّد‬  ‏نور"))
    assert t.text == "مُحَمَّد نور"


def test_incised_text_is_never_claimed_as_cut_unless_the_editor_cut_it():
    assert TextElement.model_validate(text(style="incised")).incision == "visual"
    assert TextElement.model_validate(text(style="incised", incision="geometry")).incision == "geometry"
    assert TextElement.model_validate(text(style="incised", finish="gold")).finish == "match"  # cut into the part's own wood
    assert TextElement.model_validate(text(style="raised", incision="geometry")).incision is None


def test_an_incision_never_goes_through_the_wood():
    with pytest.raises(ValidationError):
        TextElement.model_validate(text(style="incised", depth=0.02, placement={"from_left": 0.1, "from_bottom": 0.1, "thickness": 0.018}))


def test_older_saved_styles_read_as_wooden_ones():
    assert TextElement.model_validate(text(style="engraved", engraving="geometry")).style == "incised"
    assert TextElement.model_validate(text(style="engraved", engraving="geometry")).incision == "geometry"
    assert TextElement.model_validate(text(style="illuminated", light={"color": "#ffcc88", "intensity": 0.9})).style == "raised"


@pytest.mark.parametrize("bad", [
    {"text": "   "}, {"text": "x" * 61}, {"size": 0.001}, {"depth": 0.1}, {"style": "printed3d"}, {"normal": [0, 0, 0]},
    {"font": "comic"}, {"rotation": 360}, {"finish": "plastic"}, {"align": "justify"},
])
def test_out_of_range_text_is_refused(bad):
    with pytest.raises(ValidationError):
        TextElement.model_validate(text(**bad))


def test_at_most_forty_texts_per_design():
    with pytest.raises(ValidationError):
        ItemEdits.model_validate({"material_edits": {}, "text_elements": [text(id=f"t{i}") for i in range(41)]})


def test_letter_lamp_settings():
    lamp = LetterLamp.model_validate({"letter": "س", "name": "سارة", "width": 0.2, "height": 0.3, "depth": 0.04, "body_color": "#c8a27a", "decorations": ["star", "moon"]})
    assert lamp.name_orientation == "vertical" and lamp.body_material == "wood"
    with pytest.raises(ValidationError):
        LetterLamp.model_validate({"letter": "A", "width": 3, "height": 0.3, "depth": 0.04, "body_color": "#ffffff"})
    with pytest.raises(ValidationError):
        LetterLamp.model_validate({"letter": "A", "width": 0.2, "height": 0.3, "depth": 0.04, "body_color": "#ffffff", "decorations": ["cat"]})


def test_the_request_freezes_the_exact_text_for_the_vendor():
    from app.api.marketplace import spec_from_version

    item = {
        "source": SOURCE,
        "components": {"components": [{"id": "headboard", "name": "Headboard"}, {"id": "leg", "name": "Leg"}]},
        "removed_parts": ["leg"],
        "text_elements": [
            text(text="مُحَمَّد", style="incised", incision="visual", font="naskh", orientation="vertical", size=0.04, depth=0.002,
                 width=0.032, height=0.15, placement={"from_left": 0.2, "from_bottom": 0.45, "thickness": 0.018}),
            text(id="t2", text="Sara", style="carved", finish="walnut"),
            text(id="t3", text="gone", target="leg"),
        ],
    }
    spec = spec_from_version({"id": "d1", "title": "Bed"}, {"id": "v1", "number": 3, "data": {"item": item}})
    p = spec["design"]["personalisation"]
    assert [t["text"] for t in p["texts"]] == ["مُحَمَّد", "Sara"]  # exact, marks kept; the removed part's text left out
    first = p["texts"][0]
    assert (first["direction"], first["font"], first["orientation"], first["part"], first["style"]) == ("rtl", "Noto Naskh Arabic", "vertical", "Headboard", "incised")
    assert (first["letter_height_mm"], first["depth_mm"], first["width_mm"], first["height_mm"]) == (40, 2.0, 32, 150)
    assert (first["from_left_mm"], first["from_bottom_mm"], first["thickness_mm"], first["incision"]) == (200, 450, 18, "visual")
    assert p["texts"][1]["finish"] == "Walnut stain"
    assert p["electrics_confirmed_by_vendor"] is False


def test_a_request_without_personalisation_is_unchanged():
    from app.api.marketplace import spec_from_version

    spec = spec_from_version({"id": "d1"}, {"id": "v1", "number": 1, "data": {"item": {"source": SOURCE}}})
    assert "personalisation" not in spec["design"]


def test_text_colour_is_frozen_for_the_vendor():
    from app.api.marketplace import spec_from_version

    assert TextElement.model_validate(text(color="#8b1e1e")).color == "#8b1e1e"
    with pytest.raises(ValidationError):
        TextElement.model_validate(text(color="crimson"))
    item = {"source": SOURCE, "components": {"components": [{"id": "headboard", "name": "Headboard"}]}, "text_elements": [text(style="incised", color="#1e3a8a")]}
    spec = spec_from_version({"id": "d1"}, {"id": "v1", "number": 1, "data": {"item": item}})
    assert spec["design"]["personalisation"]["texts"][0]["color"] == "#1e3a8a"


def test_replacing_text_only_on_a_part_the_vendor_marked_and_never_cut_in():
    from app.schemas.design import TextElement
    from app.services.shopper_choices import shopper_choice_errors

    base = {"id": "replace-word", "text": "نور", "style": "raised", "target": "word", "position": (0, 0, 0), "normal": (0, 0, 1), "size": 0.08, "depth": 0.008, "replaces": True, "geometry": "neon"}
    e = TextElement.model_validate(base)
    assert e.replaces and e.geometry == "neon"
    assert TextElement.model_validate({**base, "replaces": False}).geometry is None  # only replacing text has a geometry
    with pytest.raises(ValueError):
        TextElement.model_validate({**base, "style": "incised"})
    components = {"components": [{"id": "word", "name": "Word", "custom_text": {"default_text": "Sha2ty"}}, {"id": "base", "name": "Base"}]}
    item = {"text_elements": [e.model_dump(mode="json")]}
    assert shopper_choice_errors(item, components) == []
    on_base = {"text_elements": [{**e.model_dump(mode="json"), "target": "base"}]}
    assert shopper_choice_errors(on_base, components)
    twice = {"text_elements": [e.model_dump(mode="json"), {**e.model_dump(mode="json"), "id": "other"}]}
    assert any("only once" in x for x in shopper_choice_errors(twice, components))
