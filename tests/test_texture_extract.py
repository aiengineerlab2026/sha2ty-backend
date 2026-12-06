"""Texture Studio extraction (services/texture).

Two kinds of tests:
  synthetic  each algorithm on an image with a known answer (harmonics, curved stripes, half-drop, light that must
             not take dark stripes away, a seam that must fail however good the pattern is, single-image proportions)
  real       every photograph in tests/fixtures/textures (ATTRIBUTION.md), with its expected outcome; each run also
             writes the before / intermediate / tile / surface images to tests/output/textures/<id>/ to look at
             (python scripts/texture_report.py does the same on its own)
plus the endpoint, with the AI path's advice, redraw and provider failure faked (no network).
"""

from __future__ import annotations

import base64
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.services.texture import analysis, geometry, pipeline, quality
from app.services.texture.common import TextureError, feature

FIX = Path(__file__).parent / "fixtures/textures"
FIXTURES = json.loads((FIX / "fixtures.json").read_text())
rng = np.random.default_rng(3)
H, W = 480, 640


def noisy(img: np.ndarray, sigma: float = 4) -> np.ndarray:
    return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def stripes(period: int = 40, h: int = H, w: int = W) -> np.ndarray:
    img = np.full((h, w, 3), (232, 228, 224), np.uint8)
    x = np.arange(w)
    img[:, (x % period) < period // 3] = (120, 70, 45)
    img[:, (x % period) == period // 2] = (60, 60, 150)
    return noisy(img)


def half_drop(cw: int = 64, ch: int = 56) -> np.ndarray:
    cell = np.full((ch, cw, 3), (215, 228, 238), np.uint8)
    cv2.circle(cell, (cw // 2, ch // 2), ch // 5, (70, 50, 190), -1)
    cv2.ellipse(cell, (cw // 4, ch // 4), (ch // 8, ch // 14), 30, 0, 360, (60, 150, 70), -1)
    col = np.tile(cell, (H // ch + 3, 1, 1))
    cols = [np.roll(col, (ch // 2) * (i % 2), axis=0) for i in range(W // cw + 2)]
    return noisy(np.concatenate(cols, axis=1)[:H, :W])


def lit(img: np.ndarray, left: float, right: float) -> np.ndarray:
    from app.services.texture.common import to_linear, to_srgb

    gain = np.linspace(left, right, img.shape[1], dtype=np.float32)[None, :, None]
    return to_srgb(to_linear(img) * gain)


# ---------------------------------------------------------------- synthetic


def test_the_fundamental_is_the_shortest_strong_repeat_not_a_harmonic():
    f = feature(stripes(40), 64)
    ac = analysis.autocorr(f)
    period, strength = analysis.fundamental(analysis.profile(ac, 0, 280))
    assert period == pytest.approx(40, rel=0.02) and strength > 0.6


def test_a_repeat_that_is_part_of_a_larger_one_is_raised_to_the_larger_one():
    # Thin stripes every 24 px, grouped by a wide dark band every 4th stripe: the repeat is 96, not 24.
    img = np.full((H, W, 3), 230, np.uint8)
    x = np.arange(W)
    img[:, (x % 24) < 5] = 120
    img[:, (x % 96) < 30] = (img[:, (x % 96) < 30] * 0.55).astype(np.uint8)
    f = feature(noisy(img), 96)
    ac = analysis.autocorr(f)
    period, _ = analysis.fundamental(analysis.profile(ac, 0, 300))
    assert period is not None
    assert np.linalg.norm(analysis.super_period(ac, np.array([period, 0.0]), 300)) == pytest.approx(96, rel=0.04)


def test_curved_unevenly_spaced_stripes_are_straightened_and_evened():
    # Stripes bent sideways down the photo (a fold) and squeezed towards one side (a curved surface).
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    bend = 18 * np.sin(yy / H * math.pi)
    squeeze = xx + 0.00045 * (xx - W / 2) ** 2  # spacing changes across
    src = stripes(40, H, W + 200)
    shot = cv2.remap(src, (squeeze * 0.9 + bend + 60).astype(np.float32), yy, cv2.INTER_LINEAR)
    r = pipeline.run(shot, images=False, maps=False)
    assert r.pattern["kind"] == "stripes"
    checks = {c.id: c for c in r.checks}
    assert checks["geometry"].status == "pass", checks["geometry"].message
    assert checks["seams"].status == "pass" and not r.blocked


def test_half_drop_tile_holds_two_motifs_across():
    r = pipeline.run(half_drop(64, 56), images=False, maps=False)
    assert r.pattern["kind"] == "lattice"
    assert r.period[0] == pytest.approx(128, abs=3) and r.period[1] == pytest.approx(56, abs=2)
    assert not r.blocked


def test_light_correction_keeps_dark_stripes_and_removes_the_shadow():
    photo = lit(stripes(40), 0.45, 1.2)
    r = pipeline.run(photo, images=False, maps=False)
    gray = cv2.cvtColor(r.color, cv2.COLOR_BGR2GRAY).astype(np.float32)
    cols = gray.mean(0)
    assert cols.max() - cols.min() > 60  # the dark stripes are still dark
    assert {c.id: c.status for c in r.checks}["lighting"] == "pass"


def test_a_broken_seam_fails_however_well_the_pattern_matches():
    tile = stripes(40, 160, 160)
    broken = np.concatenate([tile[:, :80], np.roll(tile, 20, axis=1)[:, 80:]], axis=1)  # a phase jump inside
    broken = np.roll(broken, -80, axis=1)  # ... put at the wrap
    seam = quality.seam_check(broken, {})
    assert seam.status == "fail"
    good = quality.Check("pattern", "pass", 0.99, "", True, "")
    assert quality.blocked([good, seam])


def test_single_image_keeps_the_whole_region_at_its_proportions():
    photo = half_drop()
    quad = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.6], [0.1, 0.6]]
    r = pipeline.run(photo, mode="single", quad=quad, images=True)
    h, w = r.color.shape[:2]
    assert w / h == pytest.approx((0.8 * (W - 1)) / (0.5 * (H - 1)), rel=0.03)
    assert r.repeats == (1, 1) and r.period == (None, None)
    assert not {"source", "seams", "geometry"} & {s.id for s in r.stages}


def test_bad_input_is_refused():
    with pytest.raises(TextureError):
        pipeline.run(b"not an image")
    with pytest.raises(TextureError):
        pipeline.run(half_drop(), quad=[[0, 0], [0.05, 0], [0.05, 0.05], [0, 0.05]])
    with pytest.raises(TextureError):
        pipeline.run(half_drop(), quad=[[-1, 0], [1, 0], [1, 1], [0, 1]])


def test_turn_matrix_keeps_an_upright_rectangle():
    m, w, h = geometry.turn_matrix(400, 300, 10)
    corners = cv2.perspectiveTransform(np.float64([[[0, 0], [w, 0], [w, h], [0, h]]]), np.linalg.inv(m))[0]
    assert (corners >= -1).all() and (corners[:, 0] <= 401).all() and (corners[:, 1] <= 301).all()


# ---------------------------------------------------------------- real photographs


@pytest.mark.parametrize("fx", FIXTURES, ids=[f["id"] for f in FIXTURES])
def test_real_photographs(fx):
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    import texture_report  # writes tests/output/textures/<id>/ (before, stages, tile, surface)

    texture_report.run(fx)
    r = pipeline.run((FIX / fx["file"]).read_bytes(), mode=fx["mode"], quad=fx["quad"], maps=False)
    checks = {c.id: c for c in r.checks}
    if fx["mode"] == "tile":
        assert r.pattern["kind"] in fx["kinds"], r.pattern
    if fx["expect"] == "accept":
        assert not r.blocked, [(c.id, c.message) for c in r.checks if c.status == "fail"]
    elif fx["expect"] == "block":
        assert r.blocked and r.reasons
    # Whatever the outcome: a result that is not blocked never has a failed seam, light or geometry check.
    if not r.blocked and fx["mode"] == "tile":
        assert all(checks[k].status != "fail" for k in ("seams", "lighting", "geometry", "distortion"))
    if fx["mode"] == "tile" and r.period[0] and r.period[1] is None:
        assert r.color.shape[1] % r.period[0] == 0  # a whole number of repeats across


def test_the_customers_striped_fabric():
    """The photo that produced a narrow, distorted, discontinuous texture before: the tile must hold straight, evenly
    spaced vertical stripes, wrap without a horizontal break, and carry no photographic shadow."""
    fx = next(f for f in FIXTURES if f["id"] == "stripes_user")
    r = pipeline.run((FIX / fx["file"]).read_bytes(), quad=fx["quad"], maps=False)
    assert r.pattern["kind"] == "stripes" and not r.blocked
    # Straight: every column of the tile (repeated twice down) keeps its brightness, stripe by stripe.
    gray = cv2.cvtColor(np.tile(r.color, (2, 1, 1)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    n = gray.shape[0] // 8 * 8
    bands = gray[:n].reshape(8, -1, gray.shape[1]).mean(1)  # eight horizontal bands, column profiles
    corr = [np.corrcoef(bands[0], b)[0, 1] for b in bands[1:]]
    assert min(corr) > 0.9
    # Evenly spaced: the period divides the tile.
    assert r.period[0] and r.color.shape[1] % r.period[0] == 0
    # No horizontal break and no shadow: row brightness varies little, including across the wrap.
    rows = gray.mean(1)
    assert (rows.max() - rows.min()) / rows.mean() < 0.12
    checks = {c.id: c for c in r.checks}
    assert checks["seams"].status == "pass" and checks["lighting"].status == "pass"


# ---------------------------------------------------------------- endpoint


@pytest.fixture
def client(monkeypatch):
    from fastapi.testclient import TestClient

    from app.api import designs
    from app.main import app
    from app.services import vision

    monkeypatch.setattr(vision, "configured", lambda *_a: False)  # no AI unless a test sets it up (never the .env keys)

    app.dependency_overrides[designs.current_user] = lambda: "user-1"
    yield TestClient(app)
    app.dependency_overrides.clear()


def _files(img: np.ndarray):
    ok, png = cv2.imencode(".png", img)
    return {"image": ("cloth.png", png.tobytes(), "image/png")}


def test_endpoint_standard_returns_stages_checks_and_maps(client):
    res = client.post("/api/textures/extract", files=_files(half_drop()), data={"mode": "tile"})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["method"] == "standard" and body["ai"] is None
    tile = cv2.imdecode(np.frombuffer(base64.b64decode(body["color"].split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
    assert tile.shape[:2] == (body["height"], body["width"])
    assert {c["id"] for c in body["checks"]} >= {"pattern", "geometry", "seams", "colour", "sharpness", "lighting", "distortion"}
    assert body["rectified"] and any(s["image"] for s in body["stages"])
    assert body["normal"] and body["roughness"]
    bad = client.post("/api/textures/extract", files=_files(half_drop()), data={"quad": "[[0,0],[1,0]]"})
    assert bad.status_code == 422
    junk = client.post("/api/textures/extract", files={"image": ("x.png", b"nope", "image/png")})
    assert junk.status_code == 422


def test_endpoint_ai_failure_keeps_the_standard_result(client, monkeypatch):
    from app.services.texture import ai

    async def down(*_a, **_k):
        raise ai.AiUnavailable("The AI model did not answer.")

    monkeypatch.setattr(ai, "extract", down)
    res = client.post("/api/textures/extract", files=_files(half_drop()), data={"method": "ai"})
    assert res.status_code == 200
    body = res.json()
    assert body["method"] == "standard" and body["ai_error"] and body["color"].startswith("data:image/jpeg")


def _fake_ai(monkeypatch, answer: dict, drawn: np.ndarray | None = None):
    from app.api import textures
    from app.services import vision

    calls = {"ask": 0, "draw": 0}

    async def model(*_a, **_k):
        return "gemini-test"

    async def ask(content, schema, name, *_a, **_k):
        if name == "texture_size":
            return json.dumps({"width_cm": 50, "height_cm": 40, "confidence": 0.7, "cue": "weave"})
        calls["ask"] += 1
        return json.dumps(answer)

    async def draw(*_a, **_k):
        calls["draw"] += 1
        ok, png = cv2.imencode(".png", drawn)
        return png.tobytes()

    async def nothing(*_a, **_k):
        return None

    monkeypatch.setattr(vision, "current_model", model)
    monkeypatch.setattr(vision, "configured", lambda *_a: True)
    monkeypatch.setattr(vision, "ask_json", ask)
    monkeypatch.setattr(vision, "clean_image", draw)
    monkeypatch.setattr(vision, "cache_get", nothing)
    monkeypatch.setattr(vision, "cache_put", nothing)
    monkeypatch.setattr(vision, "client_for", lambda *_a: None)

    class Store:
        saved: dict = {}

        async def save(self, key, data):
            self.saved[key] = data
            return key

        async def load(self, key):
            return self.saved[key]

    monkeypatch.setattr(textures, "_Store", lambda _cdn: Store())
    return calls


def test_endpoint_ai_advice_is_executed_by_opencv_without_redrawing(client, monkeypatch):
    calls = _fake_ai(monkeypatch, {"material": "fabric", "pattern": "lattice", "region": [[0.05, 0.05], [0.95, 0.05], [0.95, 0.95], [0.05, 0.95]],
                                   "repeats_across": 5, "repeats_down": 8})
    res = client.post("/api/textures/extract", files=_files(half_drop()), data={"method": "ai"})
    body = res.json()
    assert res.status_code == 200 and body["method"] == "ai", body.get("ai_error")
    assert calls == {"ask": 1, "draw": 0}
    assert body["ai"]["reconstructed"] is False and body["ai"]["analysis"]["pattern"] == "lattice"
    assert body["pattern"]["kind"] == "lattice" and body["pattern"]["automatic"] is False


def test_endpoint_ai_redraw_is_labelled_and_checked_against_the_photo(client, monkeypatch):
    # A crumpled photo the model says needs redrawing; its drawing is a clean version of the same print.
    xs = (np.arange(W)[None, :] + 25 * np.sin(np.arange(H)[:, None] / 23.0)).astype(np.float32)
    ys = np.repeat(np.arange(H, dtype=np.float32)[:, None], W, 1)
    crumpled = cv2.remap(half_drop(), xs, ys, cv2.INTER_LINEAR)
    calls = _fake_ai(monkeypatch, {"material": "fabric", "pattern": "lattice", "needs_reconstruction": True, "folds": True}, drawn=half_drop())
    res = client.post("/api/textures/extract", files=_files(crumpled), data={"method": "ai", "redraw": "true"})
    body = res.json()
    assert res.status_code == 200 and body["method"] == "ai", body.get("ai_error")
    assert calls["draw"] == 1 and body["ai"]["reconstructed"] is True
    assert any("approximation" in n for n in body["ai"]["notes"])
    assert "ai_colour" in {c["id"] for c in body["checks"]}


def test_endpoint_tile_size_comes_from_the_vision_model(client, monkeypatch):
    """No one types the tile width: the model estimates the marked region (here 64 cm across) and the tile gets its
    share; a disagreeing height is replaced by the measured proportions."""
    from app.services import vision

    async def model(*_a, **_k):
        return "gemini-test"

    async def ask(content, schema, name, *_a, **_k):
        assert name == "texture_size"
        return json.dumps({"width_cm": 64, "height_cm": 10, "confidence": 0.8, "cue": "weave"})

    async def nothing(*_a, **_k):
        return None

    monkeypatch.setattr(vision, "current_model", model)
    monkeypatch.setattr(vision, "configured", lambda *_a: True)
    monkeypatch.setattr(vision, "ask_json", ask)
    monkeypatch.setattr(vision, "cache_get", nothing)
    monkeypatch.setattr(vision, "cache_put", nothing)
    monkeypatch.setattr(vision, "client_for", lambda *_a: None)
    res = client.post("/api/textures/extract", files=_files(half_drop()), data={"mode": "tile", "quad": json.dumps([[0, 0], [1, 0], [1, 1], [0, 1]])})
    body = res.json()
    size = body["size"]
    assert size["source"] == "ai" and size["region_cm"][0] == 64
    assert size["region_cm"][1] == pytest.approx(64 * H / W, rel=0.03)  # height from the measured proportions
    assert size["width_cm"] == pytest.approx(64 * body["width"] / W, rel=0.05)  # the tile's share of the region
    assert size["height_cm"] == pytest.approx(size["width_cm"] * body["height"] / body["width"], rel=0.01)
    whole = client.post("/api/textures/size", files=_files(half_drop())).json()
    assert whole["source"] == "ai" and whole["width_cm"] == 64


def test_endpoint_tile_size_falls_back_when_no_model_is_set_up(client, monkeypatch):
    from app.services import vision

    monkeypatch.setattr(vision, "configured", lambda *_a: False)
    body = client.post("/api/textures/extract", files=_files(half_drop())).json()
    assert body["size"]["source"] == "default" and body["size"]["width_cm"] > 0
