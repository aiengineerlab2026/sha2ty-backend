"""Draws tests/fixtures/french_mm_plan.png: a French architectural plan with dimensions in bare millimetres.

French room names (SÉJOUR, CUISINE, CHAMBRE (three times, unnumbered), SALLE DE BAINS, WC, DÉGAGEMENT, BUREAU, GARAGE), repeated
rooms, areas printed as "12,10 m²", and dimension lines in unitless millimetres (3963, 4008,
22424). Run: .venv/bin/python tests/fixtures/make_french_mm_plan.py
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PX = 0.06  # px per mm: 22424 mm → 1345 px
OX, OY = 90, 110  # drawing origin (margin for dimension lines)
EXT, INT = 220, 110  # wall thickness, mm
DOOR = 900
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"

# (name, x0, y0, x1, y1) in mm
ROOMS = [
    ("SÉJOUR", 0, 0, 8000, 5000),
    ("CUISINE", 8000, 0, 11963, 5000),
    ("CHAMBRE", 11963, 0, 15971, 5000),
    ("CHAMBRE", 15971, 0, 19979, 5000),
    ("SALLE DE BAINS", 19979, 0, 22424, 5000),
    ("DÉGAGEMENT", 0, 5000, 22424, 6400),
    ("CHAMBRE", 0, 6400, 4008, 9000),
    ("WC", 4008, 6400, 5600, 9000),
    ("BUREAU", 5600, 6400, 9563, 9000),
    ("GARAGE", 9563, 6400, 22424, 9000),
]
W, H = 22424, 9000


def p(x: float, y: float) -> tuple[int, int]:
    return round(OX + x * PX), round(OY + y * PX)


def main() -> None:
    img = Image.new("RGB", (p(W, 0)[0] + 90, p(0, H)[1] + 120), "white")
    d = ImageDraw.Draw(img)
    small, label = ImageFont.truetype(FONT, 13), ImageFont.truetype(FONT, 15)

    def wall(x0, y0, x1, y1, t):
        h = t / 2
        a, b = p(min(x0, x1) - h, min(y0, y1) - h), p(max(x0, x1) + h, max(y0, y1) + h)
        d.rectangle([a, b], fill="black")

    def gap(x, y, horizontal, t):  # a door: cut the wall, draw the leaf and its swing
        h = t / 2 + 10
        if horizontal:
            d.rectangle([p(x, y - h), p(x + DOOR, y + h)], fill="white")
            d.line([p(x, y), p(x, y - DOOR)], fill="black", width=2)
            box = [p(x - DOOR, y - DOOR), p(x + DOOR, y + DOOR)]
            d.arc(box, 270, 360, fill="black", width=1)
        else:
            d.rectangle([p(x - h, y), p(x + h, y + DOOR)], fill="white")
            d.line([p(x, y), p(x + DOOR, y)], fill="black", width=2)
            d.arc([p(x - DOOR, y - DOOR), p(x + DOOR, y + DOOR)], 0, 90, fill="black", width=1)

    # Exterior and interior walls.
    for x0, y0, x1, y1 in [(0, 0, W, 0), (0, H, W, H), (0, 0, 0, H), (W, 0, W, H)]:
        wall(x0, y0, x1, y1, EXT)
    for x0, y0, x1, y1 in [(0, 5000, W, 5000), (0, 6400, W, 6400)]:
        wall(x0, y0, x1, y1, INT)
    for x in (8000, 11963, 15971, 19979):
        wall(x, 0, x, 5000, INT)
    for x in (4008, 5600, 9563):
        wall(x, 6400, x, H, INT)
    # Doors onto the corridor (top row: on y=5000; bottom row: on y=6400), entrance on the left.
    for x in (5500, 9000, 13000, 17000, 20500):
        gap(x, 5000, True, INT)
    for x in (1500, 4300, 7000, 14000):
        gap(x, 6400, True, INT)
    gap(0, 5250, False, EXT)

    # Names, then areas "12,10 m²" under them.
    for name, x0, y0, x1, y1 in ROOMS:
        cx, cy = p((x0 + x1) / 2, (y0 + y1) / 2)
        area = (x1 - x0) * (y1 - y0) / 1e6
        tw = d.textlength(name, font=label)
        d.text((cx - tw / 2, cy - 16), name, fill="black", font=label)
        text = f"{area:.2f}".replace(".", ",") + " m²"
        d.text((cx - d.textlength(text, font=small) / 2, cy + 3), text, fill="black", font=small)

    # Dimension lines, unitless millimetres: room widths along the top, the overall length along the bottom,
    # depths on the right.
    def dim(a, b, at, text, horizontal=True):
        if horizontal:
            (x0, y), (x1, _) = p(a, 0), p(b, 0)
            y = at
            d.line([(x0, y), (x1, y)], fill="black", width=1)
            for x in (x0, x1):
                d.line([(x - 4, y + 4), (x + 4, y - 4)], fill="black", width=2)
            tw = d.textlength(text, font=small)
            d.text(((x0 + x1) / 2 - tw / 2, y - 17), text, fill="black", font=small)
        else:
            (x, y0), (_, y1) = p(0, a), p(0, b)
            x = at
            d.line([(x, y0), (x, y1)], fill="black", width=1)
            for y in (y0, y1):
                d.line([(x - 4, y + 4), (x + 4, y - 4)], fill="black", width=2)
            d.text((x + 6, (y0 + y1) / 2 - 7), text, fill="black", font=small)

    xs = [0, 8000, 11963, 15971, 19979, W]
    for a, b in zip(xs, xs[1:]):
        dim(a, b, OY - 45, str(b - a))
    dim(0, W, p(0, H)[1] + 55, str(W))
    for a, b in [(0, 5000), (5000, 6400), (6400, H)]:
        dim(a, b, p(W, 0)[0] + 30, str(b - a), horizontal=False)

    img.save(Path(__file__).with_name("french_mm_plan.png"))


if __name__ == "__main__":
    main()
