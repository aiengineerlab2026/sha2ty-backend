"""Run the texture extraction on every fixture (tests/fixtures/textures/fixtures.json) and write, per fixture, the
before / intermediate / tile / full-surface images and a summary sheet, to look at, not only to test:

    python scripts/texture_report.py [fixture-id ...]

Output: tests/output/textures/<id>/NN_<stage>.jpg, tests/output/textures/<id>/summary.jpg, and
tests/output/textures/index.jpg (every fixture's photo, tile and surface side by side).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services.texture import pipeline  # noqa: E402
from app.services.texture.common import fit, thumb  # noqa: E402

FIX = ROOT / "tests/fixtures/textures"
OUT = ROOT / "tests/output/textures"
COLOURS = {"pass": (90, 170, 40), "warn": (20, 160, 230), "fail": (40, 40, 220)}


def label(img: np.ndarray, text: str, colour=(30, 30, 30)) -> np.ndarray:
    bar = np.full((26, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text[:90], (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def panel(img: np.ndarray, size: tuple[int, int] = (360, 300)) -> np.ndarray:
    w, h = size
    k = min(w / img.shape[1], h / img.shape[0])
    small = cv2.resize(img, (max(1, int(img.shape[1] * k)), max(1, int(img.shape[0] * k))), interpolation=cv2.INTER_AREA)
    canvas = np.full((h, w, 3), 245, np.uint8)
    y, x = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    canvas[y : y + small.shape[0], x : x + small.shape[1]] = small
    return canvas


def surface(tile: np.ndarray, size=(360, 300), across: int = 4) -> np.ndarray:
    """The tile repeated to fill a fixed viewport at its own proportions."""
    w, h = size
    tw = w / across
    th = tw * tile.shape[0] / tile.shape[1]
    t = cv2.resize(tile, (max(1, round(tw)), max(1, round(th))), interpolation=cv2.INTER_AREA)
    reps_y = int(np.ceil(h / t.shape[0])) + 1
    return np.tile(t, (reps_y, across + 1, 1))[:h, :w]


def run(fx: dict) -> np.ndarray:
    data = (FIX / fx["file"]).read_bytes()
    start = time.time()
    r = pipeline.run(data, mode=fx["mode"], quad=fx["quad"], images=True)
    took = time.time() - start
    out = OUT / fx["id"]
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.jpg"):
        f.unlink()
    for i, s in enumerate(r.stages):
        if s.image is not None:
            cv2.imwrite(str(out / f"{i:02d}_{s.id}.jpg"), thumb(s.image, 1200), [cv2.IMWRITE_JPEG_QUALITY, 88])
    (out / "metrics.json").write_text(json.dumps({
        "pattern": r.pattern, "blocked": r.blocked, "turn": r.turn, "design_angle": r.design_angle, "period": r.period, "repeats": r.repeats,
        "checks": [c.dict() for c in r.checks], "stages": [{"id": s.id, "title": s.title, "metrics": s.metrics} for s in r.stages], "seconds": round(took, 2),
    }, indent=1, ensure_ascii=False, default=str))
    photo = cv2.imread(str(FIX / fx["file"]))
    ph, pw = photo.shape[:2]
    cv2.polylines(photo, [(np.array(r.quad) * [pw - 1, ph - 1]).astype(np.int32).reshape(-1, 1, 2)], True, (11, 158, 245), 3)
    for ln in r.overlay:
        cv2.polylines(photo, [(np.array(ln) * [pw - 1, ph - 1]).astype(np.int32).reshape(-1, 1, 2)], False, (255, 80, 0), 2)
    head = f"{fx['id']}  {r.pattern['kind']}  {'BLOCKED' if r.blocked else 'ok'}  {took:.1f}s  turn {r.turn:+.1f}"
    cells = [label(panel(photo), "photo + region + tracked lines"), label(panel(r.rectified), "straightened"),
             label(panel(r.color), f"tile {r.color.shape[1]}x{r.color.shape[0]}"), label(surface(r.color), "surface")]
    row = np.hstack(cells)
    lines = np.full((22 * len(r.checks) + 8, row.shape[1], 3), 255, np.uint8)
    for i, c in enumerate(r.checks):
        txt = f"{c.id:10s} {c.status:4s} {'' if c.value is None else f'{c.value:.3f}':7s} {c.message}"
        cv2.putText(lines, txt[:150], (6, 18 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLOURS[c.status], 1, cv2.LINE_AA)
    sheet = np.vstack([label(row, head, (0, 0, 0)), lines])
    cv2.imwrite(str(out / "summary.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"{head}\n   " + "  ".join(f"{c.id}:{c.status}" for c in r.checks))
    return sheet


def main(ids: list[str]) -> None:
    fixtures = json.loads((FIX / "fixtures.json").read_text())
    sheets = [run(fx) for fx in fixtures if not ids or fx["id"] in ids]
    if not ids:
        width = max(s.shape[1] for s in sheets)
        index = np.vstack([np.pad(s, ((0, 6), (0, width - s.shape[1]), (0, 0)), constant_values=255) for s in sheets])
        cv2.imwrite(str(OUT / "index.jpg"), fit(index, 4000), [cv2.IMWRITE_JPEG_QUALITY, 80])


if __name__ == "__main__":
    main(sys.argv[1:])
