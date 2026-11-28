"""Shared drawing helpers of the request work order (services/work_order.py): the Cairo fonts, Arabic shaping, text
fitting and wrapping, the Sha2ty logo, dates and money, and the names of boards and finishes (a structural board and
its surface kept apart: MDF with a walnut veneer is never "walnut"). The report itself is one A4 landscape page,
built by work_order.build; the old multi-page report (overview, checks, views, close-ups and cutting list) is gone.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import arabic_reshaper
from bidi.algorithm import get_display
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

Lang = Literal["ar", "en"]
FONTS = Path(__file__).resolve().parent.parent / "assets" / "fonts"
# Cairo (the site's Arabic font, Latin letters too; SIL Open Font License) for the whole report.
_CAIRO = TTFont("Sans", str(FONTS / "Cairo-Regular.ttf"))
pdfmetrics.registerFont(_CAIRO)
pdfmetrics.registerFont(TTFont("Sans-Bold", str(FONTS / "Cairo-Bold.ttf")))
_GLYPHS = set(_CAIRO.face.charToGlyph)

NAVY, AMBER = HexColor("#172033"), HexColor("#F2A33A")  # the logo's own colours
MUTED, LINE, WHITE = HexColor("#64748B"), HexColor("#E2E8F0"), HexColor("#FFFFFF")
ARABIC = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿ]")
CURRENCY = {"en": "EGP", "ar": "ج.م"}


def shaped(text: str) -> str:
    """Arabic letters joined and in display order (PDF text is drawn left to right). A joined form the font does not
    have (Cairo lacks a few isolated ones: ا ة د ص آ) is drawn as its plain letter, which looks the same."""
    if not ARABIC.search(text):
        return text
    out = get_display(arabic_reshaper.reshape(text))
    return "".join(ch if ord(ch) in _GLYPHS or not 0xFB50 <= ord(ch) <= 0xFEFF else unicodedata.normalize("NFKC", ch) for ch in out)


def fit(text: str, font: str, size: float, width: float) -> str:
    """The text cut with "…" to fit `width` points (on the logical string, before shaping)."""
    if pdfmetrics.stringWidth(shaped(text), font, size) <= width:
        return text
    while text and pdfmetrics.stringWidth(shaped(text + "…"), font, size) > width:
        text = text[:-1]
    return text.rstrip() + "…"


def wrap(text: str, font: str, size: float, width: float, lines: int) -> list[str]:
    """Words into at most `lines` lines of `width`; the last one ends with "…" when the text is longer."""
    out: list[str] = []
    for paragraph in text.splitlines() or [""]:
        line = ""
        for word in paragraph.split():
            trial = f"{line} {word}".strip()
            if pdfmetrics.stringWidth(shaped(trial), font, size) <= width:
                line = trial
            else:
                out.append(line)
                line = word
        out.append(line)
    out = [line for line in out if line.strip()]
    if len(out) > lines:
        out = out[:lines]
        out[-1] = fit(out[-1] + " …", font, size, width)
    return out


def logo(c: Canvas, x: float, y: float, size: float = 30) -> None:
    """The Sha2ty mark (Logo.tsx / platform.py LOGO_SVG: a navy house outline with the amber hammer) and the wordmark."""
    k = size / 100
    c.saveState()
    c.translate(x, y)
    c.setStrokeColor(NAVY)
    c.setLineWidth(7 * k)
    c.setLineJoin(1)
    path = c.beginPath()
    for i, (px, py) in enumerate([(16, 50), (50, 20), (84, 50), (84, 86), (16, 86)]):
        (path.moveTo if i == 0 else path.lineTo)(px * k, (100 - py) * k)
    path.close()
    c.drawPath(path, stroke=1, fill=0)
    c.translate(50 * k, 36 * k)
    c.rotate(40)
    c.setFillColor(NAVY)
    c.roundRect(-4 * k, -18 * k, 8 * k, 28 * k, 4 * k, stroke=0, fill=1)
    c.setFillColor(AMBER)
    c.roundRect(-14 * k, 9 * k, 28 * k, 11 * k, 2.5 * k, stroke=0, fill=1)
    c.restoreState()
    c.setFillColor(NAVY)
    c.setFont("Sans-Bold", size * 0.72)
    c.drawString(x + size + 6, y + size * 0.22, "sha2ty")
    c.setFillColor(AMBER)
    c.rect(x + size + 6, y + size * 0.08, pdfmetrics.stringWidth("sha2ty", "Sans-Bold", size * 0.72) * 0.9, 2.2, stroke=0, fill=1)


def _date(value: str | None) -> str:
    if not value:
        return "—"
    try:
        day = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return value[:10]
    return day.strftime("%d/%m/%Y")


def _money(value: float | None, lang: Lang) -> str:
    return "—" if value is None else f"{value:,.0f} {CURRENCY[lang]}"


WOOD_TYPES = {
    "en": {"oak": "Oak", "beech": "Beech", "pine": "Pine", "walnut": "Walnut", "teak": "Teak", "ash": "Ash", "mahogany": "Mahogany", "mdf": "MDF", "hdf": "HDF",
           "plywood": "Plywood", "particleboard": "Particleboard", "blockboard": "Blockboard", "melamine": "Melamine", "veneer": "Veneer", "laminate": "Laminate / HPL", "lacquer": "Clear lacquer"},
    "ar": {"oak": "بلوط", "beech": "زان", "pine": "صنوبر", "walnut": "جوز", "teak": "تك", "ash": "دردار", "mahogany": "ماهوجني", "mdf": "MDF", "hdf": "HDF",
           "plywood": "أبلكاش", "particleboard": "خشب حبيبي", "blockboard": "بلوك بورد", "melamine": "ميلامين", "veneer": "قشرة", "laminate": "فورمايكا / HPL", "lacquer": "ورنيش شفاف"},
}


FINISH_TYPES = {"melamine", "veneer", "laminate", "lacquer"}  # a surface, never the board that is cut
SOLID = {"oak", "beech", "pine", "walnut", "teak", "ash", "mahogany"}
BOARDS = {"mdf", "hdf", "particleboard", "blockboard"}


def _type_text(wood: dict[str, Any] | None, lang: Lang) -> tuple[str | None, str]:
    """The structural board (None when the choice is only a finish) and the surface finish, as separate strings."""
    if not wood or not (wood.get("name") or wood.get("wood_type") or (wood.get("finish") or {}).get("name")):
        return None, ""
    types = WOOD_TYPES[lang]
    wtype = wood.get("wood_type") or ""
    surface = wood.get("finish") or {}
    finish = ""
    if surface.get("name"):
        kind = surface.get("wood_type") or ""
        finish = surface["name"] + (f" ({types.get(kind, kind)})" if kind else "")
    if wtype in FINISH_TYPES:
        own = wood.get("name") or types.get(wtype, wtype)
        label = types.get(wtype, "")
        if label and label not in own:
            own = f"{own} ({label})"
        finish = f"{finish} · {own}" if finish else own
        return None, finish
    if not wood.get("name") and not wtype:
        return None, finish
    board = types.get(wtype, wtype)
    text = wood.get("name") or board
    if board and board != text:
        text = f"{text} ({board})"
    return text, finish
