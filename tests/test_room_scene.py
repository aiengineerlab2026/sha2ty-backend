"""The room photo reading, cleaned and placed (no vision call: a reading as the model would return it)."""

from __future__ import annotations

import io
import json

from PIL import Image

from app.services import room_scene

READING = {
    "room_type": "living_room", "width_m": 1.5, "depth_m": 4.0, "height_m": 2.7, "scale_confidence": 0.3,
    "objects": [
        {"id": "sofa", "name_en": "L-shaped sofa", "name_ar": "كنبة على شكل L", "kind": "L-shaped sofa", "box": [0.1, 0.4, 0.7, 0.8],
         "width_m": 2.8, "height_m": 0.85, "depth_m": 1.6, "x_m": 1.6, "z_m": 1.0, "rotation_deg": 0},
        {"id": "pouf", "kind": "pouf", "box": [0.2, 0.7, 0.3, 0.9], "width_m": 0.5, "height_m": 0.45, "depth_m": 0.5, "x_m": 0.8, "z_m": 2.6},
        {"id": "pouf", "kind": "pouf", "box": [0.6, 0.7, 0.7, 0.9], "width_m": 0.5, "height_m": 0.45, "depth_m": 0.5, "x_m": 2.4, "z_m": 2.6, "same_as": "pouf"},
        {"id": "side", "kind": "side table", "box": [0.75, 0.5, 0.85, 0.7], "width_m": 0.5, "height_m": 0.55, "depth_m": 0.5, "x_m": 3.4, "z_m": 0.6},
        {"id": "lamp", "kind": "table lamp", "category": "lighting", "box": [0.77, 0.3, 0.83, 0.5], "width_m": 0.3, "height_m": 0.5, "depth_m": 0.3, "x_m": 3.4, "z_m": 0.6, "on": "side"},
        {"id": "ghost", "kind": "stool", "box": [0.9, 0.9, 0.9, 0.95], "width_m": 0.4, "height_m": 0.4, "depth_m": 0.4, "x_m": 1, "z_m": 1},
    ],
}


def test_a_reading_is_kept_physical_and_identical_pieces_share_one_model():
    scene = room_scene.sanitize(room_scene.parse(json.dumps(READING)))
    ids = [o.id for o in scene.objects]
    assert "ghost" not in ids  # an empty box is dropped, the rest of the room is kept
    assert ids.count("pouf") == 1 and "pouf_2" in ids  # duplicate ids made unique
    assert scene.width_m >= 2.8 + 0.2  # the room grows to hold the sofa; furniture is never squeezed
    sofa = next(o for o in scene.objects if o.id == "sofa")
    assert sofa.x_m - 1.4 >= 0 and sofa.x_m + 1.4 <= scene.width_m  # inside the walls
    groups = room_scene.groups(scene)
    assert [o.id for o in groups["pouf"]] == ["pouf", "pouf_2"]  # one model, two instances


def test_finished_models_are_placed_where_the_photo_had_them():
    scene = room_scene.sanitize(room_scene.parse(json.dumps(READING)))
    models = {g: {"model_id": f"m-{g}", "glb_url": f"https://cdn/{g}.glb", "title": g} for g in ("sofa", "pouf", "side", "lamp")}
    items = {i["instanceId"]: i for i in room_scene.placed_items(scene, models)}
    assert items["room-pouf"]["modelId"] == items["room-pouf_2"]["modelId"] == "m-pouf"
    assert items["room-pouf"]["x"] < items["room-pouf_2"]["x"]  # left and right of the sofa, as in the photo
    lamp = items["room-lamp"]
    assert lamp["support_id"] == "room-side" and lamp["y"] == 0.55  # on its side table's top
    assert all(i["measurement"] == "estimated" and i["original"]["x"] == i["x"] for i in items.values())
    # A piece still generating is not placed yet (the room shows its placeholder).
    assert "room-sofa" not in {i["instanceId"] for i in room_scene.placed_items(scene, {k: v for k, v in models.items() if k != "sofa"})}


def test_a_piece_is_cut_out_of_the_photo_with_a_transparent_background():
    img = Image.new("RGB", (200, 100), (230, 230, 230))
    for x in range(60, 140):
        for y in range(30, 80):
            img.putpixel((x, y), (120, 60, 20))
    buf = io.BytesIO()
    img.save(buf, "JPEG")
    out = Image.open(io.BytesIO(room_scene.cutout(buf.getvalue(), [0.28, 0.28, 0.72, 0.82])))
    assert out.mode == "RGBA"
    assert out.getpixel((out.width // 2, out.height // 2))[3] == 255  # the piece
    assert out.getpixel((1, 1))[3] == 0  # the wall around it
