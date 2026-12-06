"""Texture extraction (services/texture_extract.py) on photographed-material stand-ins with known answers: stripes,
a half-drop floral, a turned geometric print, plain cloth, wood grain, marble, a perspective shot, uneven light,
glare, a swatch on a table and the single-image mode."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.services import texture_extract as tx

H, W = 600, 800
rng = np.random.default_rng(7)


def noisy(img: np.ndarray, sigma: float = 5) -> np.ndarray:
    return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def smooth_noise(h: int, w: int, scale: float, seed: int) -> np.ndarray:
    """Value noise in 0..1, features about `scale` px."""
    r = np.random.default_rng(seed)
    small = r.random((max(2, int(h / scale)) + 2, max(2, int(w / scale)) + 2)).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def stripes(period: int = 48) -> np.ndarray:
    img = np.full((H, W, 3), (235, 232, 228), np.uint8)
    x = np.arange(W)
    img[:, (x % period) < period // 3] = (130, 70, 40)
    img[:, (x % period) == period // 2] = (60, 60, 160)
    return noisy(img)


def floral(cw: int = 70, ch: int = 60) -> np.ndarray:
    """Leaves and a flower in a cell, laid half-drop (every other column of cells is shifted down half a cell): the
    horizontal repeat is two cells."""
    cell = np.full((ch, cw, 3), (215, 230, 240), np.uint8)
    cv2.circle(cell, (cw // 2, ch // 2), ch // 5, (70, 50, 190), -1)
    for a in range(0, 360, 72):
        c = (int(cw / 2 + np.cos(np.radians(a)) * ch / 3.2), int(ch / 2 + np.sin(np.radians(a)) * ch / 3.2))
        cv2.ellipse(cell, c, (ch // 9, ch // 16), a, 0, 360, (60, 150, 70), -1)
    col = np.tile(cell, (H // ch + 3, 1, 1))
    cols = [np.roll(col, (ch // 2) * (i % 2), axis=0) for i in range(W // cw + 2)]
    return noisy(np.concatenate(cols, axis=1)[:H, :W])


def checker(size: int = 40) -> np.ndarray:
    y, x = np.mgrid[0:H + 400, 0:W + 400]
    a = ((x // size) + (y // size)) % 2 == 0
    img = np.where(a[..., None], np.uint8([40, 60, 120]), np.uint8([220, 220, 210]))
    d = (np.abs((x % size) - size / 2) + np.abs((y % size) - size / 2)) < size / 5
    img[d] = (30, 170, 220)
    return img.astype(np.uint8)


def turned(img: np.ndarray, degrees: float) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
    out = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC)
    return noisy(out[200 : 200 + H, 200 : 200 + W])


def wood() -> np.ndarray:
    """Grain running down the photo: wavy growth lines with slowly varying spacing and tone, no exact repeat."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    warp = smooth_noise(H, W, 120, 1) * 40 + smooth_noise(H, W, 30, 2) * 6
    rings = np.sin((x + warp) / (9 + 4 * smooth_noise(H, W, 200, 3)))
    tone = 0.55 + 0.25 * rings + 0.15 * smooth_noise(H, W, 60, 4)
    img = np.stack([60 * tone + 20, 110 * tone + 30, 170 * tone + 40], -1)
    return noisy(np.clip(img, 0, 255).astype(np.uint8), 3)


def marble() -> np.ndarray:
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    turb = smooth_noise(H, W, 90, 5) * 5 + smooth_noise(H, W, 25, 6) * 1.5
    veins = np.abs(np.sin((x * 0.6 + y * 0.4) / 60 + turb)) ** 0.25
    img = np.stack([225 * veins + 20, 228 * veins + 18, 230 * veins + 15], -1)
    return noisy(np.clip(img, 0, 255).astype(np.uint8), 2)


def plain() -> np.ndarray:
    base = np.full((H, W, 3), (85, 105, 140), np.float32)
    weave = (np.indices((H, W)).sum(0) % 2)[..., None] * 6
    return noisy(np.clip(base + weave, 0, 255).astype(np.uint8), 7)


def lit(img: np.ndarray, left: float = 0.5, right: float = 1.25) -> np.ndarray:
    """Light falling off across the photo (linear light, as a lamp does)."""
    lin = tx._to_linear(img)
    gain = np.linspace(left, right, img.shape[1], dtype=np.float32)[None, :, None]
    return tx._to_srgb(lin * gain)


def wraps(img: np.ndarray) -> bool:
    return tx.wrap_error(img) < 3


def test_stripes_repeat_found_and_tile_is_one_period():
    r = tx.extract(stripes(48), maps=False)
    assert r.period[0] == pytest.approx(48, rel=0.01)
    assert r.period[1] is None  # stripes do not change down the cloth
    assert r.repeats[0] >= 10
    assert wraps(r.color) and not r.needs_review


def test_half_drop_floral_tiles_two_cells_across():
    r = tx.extract(floral(70, 60), maps=False)
    assert r.period[0] == pytest.approx(140, rel=0.02)
    assert r.period[1] == pytest.approx(60, rel=0.02)
    assert wraps(r.color) and not r.needs_review


def test_median_of_repeats_keeps_the_photos_colours():
    clean = floral(70, 60)
    r = tx.extract(clean, light=False, glare=False, maps=False)
    src = cv2.cvtColor(clean, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float).mean(0)
    out = cv2.cvtColor(r.color, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float).mean(0)
    assert np.abs(src - out).max() < 3


def test_turned_geometric_is_straightened():
    r = tx.extract(turned(checker(40), 6), maps=False)
    assert r.tilt == pytest.approx(6, abs=0.3)
    assert r.period[0] == pytest.approx(80, rel=0.02) and r.period[1] == pytest.approx(80, rel=0.02)
    assert wraps(r.color) and not r.needs_review


@pytest.mark.parametrize("degrees", [8, -11])
def test_turned_stripes_are_straightened(degrees):
    big = np.full((H + 400, W + 400, 3), (235, 232, 228), np.uint8)
    big[:, (np.arange(W + 400) % 48) < 16] = (130, 70, 40)
    r = tx.extract(turned(big, degrees), maps=False)
    assert r.tilt == pytest.approx(degrees, abs=0.3)
    assert r.period[0] == pytest.approx(48, rel=0.01)
    assert wraps(r.color)


@pytest.mark.parametrize("make", [plain, wood, marble], ids=["plain", "wood", "marble"])
def test_materials_without_a_repeat_are_closed_seamlessly(make):
    photo = make()
    r = tx.extract(photo, maps=False)
    assert r.tilt == 0
    assert wraps(r.color)
    # Most of the photo is kept (only the seam overlap goes), not a small crop repeated.
    assert r.color.shape[0] * r.color.shape[1] >= 0.5 * H * W
    assert not r.needs_review


def test_uneven_light_is_evened_out():
    photo = lit(floral())
    before = cv2.cvtColor(photo, cv2.COLOR_BGR2LAB)[..., 0].astype(float)
    flat, _ = tx.even_light(photo)
    after = cv2.cvtColor(flat, cv2.COLOR_BGR2LAB)[..., 0].astype(float)
    gap = lambda L: abs(L[:, :150].mean() - L[:, -150:].mean())  # noqa: E731
    assert gap(after) < 0.25 * gap(before)
    r = tx.extract(photo, maps=False)
    assert wraps(r.color) and not r.needs_review


def test_small_glare_is_filled_large_glare_is_reported():
    photo = floral()
    spots = photo.copy()
    for c in [(200, 150), (500, 400), (650, 120)]:
        cv2.circle(spots, c, 9, (255, 255, 255), -1)
    fixed, share = tx.remove_glare(spots)
    assert 0 < share < 0.04
    assert fixed[150, 200].min() < 250
    big = photo.copy()
    cv2.rectangle(big, (100, 100), (400, 350), (255, 255, 255), -1)
    r = tx.extract(big, maps=False)
    assert any("reflections" in x for x in r.reasons)


def camera_shot(flat: np.ndarray, tilt_x: float, tilt_y: float, f: float = 900) -> tuple[np.ndarray, np.ndarray]:
    """The flat print photographed by a pinhole camera turned `tilt_x`/`tilt_y` degrees away from straight on.
    Returns the photo and where the print's corners landed."""
    h, w = flat.shape[:2]
    ax, ay = np.radians(tilt_x), np.radians(tilt_y)
    rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    rot = ry @ rx
    k = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    # Print plane: pixel (x, y) at ((x - w/2) s, (y - h/2) s, 0), 2.2 focal lengths away.
    s = 0.0011
    hom = k @ np.column_stack([rot[:, 0] * s, rot[:, 1] * s, rot @ np.array([-w / 2 * s, -h / 2 * s, 0]) + [0, 0, 2.2 * f * s * 0.9]])
    corners = cv2.perspectiveTransform(np.float32([[[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]]), hom)[0]
    shot = cv2.warpPerspective(flat, hom, (W, H), borderMode=cv2.BORDER_REFLECT)
    return shot, corners


def test_perspective_shot_asks_for_corners_then_corners_fix_it():
    flat = floral(70, 60)
    shot, corners = camera_shot(flat, 32, 12)
    auto = tx.extract(shot, maps=False)
    assert auto.needs_review and auto.reasons
    manual = tx.extract(shot, quad=(corners / [W - 1, H - 1]).tolist(), maps=False)
    assert not manual.needs_review and not manual.auto_quad
    assert wraps(manual.color)
    # The camera's lens is recovered from the corners, so the repeat has the flat print's proportions (140:60).
    assert manual.period[0] / manual.period[1] == pytest.approx(140 / 60, rel=0.04)


def test_swatch_on_a_table_is_found_and_cut_out():
    table = noisy(np.full((H, W, 3), (35, 40, 48), np.uint8), 3)
    table[120:480, 160:640] = cv2.resize(floral(), (480, 360))
    r = tx.extract(table, maps=False)
    quad = np.array(r.quad) * [W - 1, H - 1]
    assert np.abs(quad - [[160, 120], [639, 120], [639, 479], [160, 479]]).max() < 12
    assert wraps(r.color)


def test_single_image_keeps_the_whole_region_and_its_aspect():
    photo = lit(floral(), 0.7, 1.1)
    quad = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.6], [0.1, 0.6]]
    r = tx.extract(photo, mode="single", quad=quad)
    h, w = r.color.shape[:2]
    assert w / h == pytest.approx((0.8 * (W - 1)) / (0.5 * (H - 1)), rel=0.02)
    assert r.repeats == (1, 1) and r.period == (None, None)
    assert r.normal is not None and r.normal.shape == r.color.shape


def test_surface_maps_wrap_with_the_tile():
    r = tx.extract(floral(), maps=True)
    assert r.normal is not None and r.roughness is not None
    assert r.normal.shape == r.color.shape == r.roughness.shape
    assert tx.wrap_error(r.normal) < 3
    # Flat on average: the normal map's blue (z) dominates.
    assert r.normal[..., 0].mean() > 200


def test_bad_input_is_refused():
    with pytest.raises(tx.TextureError):
        tx.extract(b"not an image")
    with pytest.raises(tx.TextureError):
        tx.extract(floral(), quad=[[0, 0], [0.05, 0], [0.05, 0.05], [0, 0.05]])
    with pytest.raises(tx.TextureError):
        tx.extract(floral(), quad=[[-1, 0], [1, 0], [1, 1], [0, 1]])


def test_endpoint_returns_previewable_maps_and_refuses_bad_corners():
    import base64

    from fastapi.testclient import TestClient

    from app.api import designs
    from app.main import app

    app.dependency_overrides[designs.current_user] = lambda: "user-1"
    try:
        client = TestClient(app)
        ok, png = cv2.imencode(".png", floral())
        files = {"image": ("cloth.png", png.tobytes(), "image/png")}
        res = client.post("/api/textures/extract", files=files, data={"mode": "tile"})
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["color"].startswith("data:image/jpeg;base64,")
        tile = cv2.imdecode(np.frombuffer(base64.b64decode(body["color"].split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
        assert tile.shape[:2] == (body["height"], body["width"])
        assert body["normal"] and body["roughness"] and not body["needs_review"]
        assert len(body["quad"]) == 4 and body["period"][0] == pytest.approx(140, rel=0.02)
        bad = client.post("/api/textures/extract", files=files, data={"quad": "[[0,0],[1,0]]"})
        assert bad.status_code == 422
        junk = client.post("/api/textures/extract", files={"image": ("x.png", b"nope", "image/png")})
        assert junk.status_code == 422
    finally:
        app.dependency_overrides.clear()
