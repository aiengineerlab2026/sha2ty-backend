"""The carpenter work order: A4 landscape. An assembly page, the component schedule and specifications (as many
pages as they need), then component drawings when the piece needs them, then any personalisation. A room request
prints every piece's full work order after a page for the whole room, numbered as one document (api/reports.py).

The report follows the piece's furniture family (frontend lib/designs/workOrder.ts familyOf): a sofa, chair, table,
ottoman or bed gets its own construction details (seat, armrests, backrest, frame, legs, cushions, tabletop,
mattress space…), never a cabinet's handles, shelves, compartments or edge banding unless it really opens. Its
readiness (ready for quotation, specification to confirm, verified) is computed from what was measured and
specified, never from the geometry alone.

Layout of the assembly page (planned before anything is drawn):
  header     logo, "Furniture Work Order", reference, the piece's name and its QUANTITY, date, deadline, place,
             customer (when the reader may see it), budget (when given)
  drawings   the technical views the capture planned (frontend lib/designs/workOrder.ts): closed + an unobstructed
             interior for complex furniture, a main view + supporting orthographic ones for simpler pieces.
             Overall sizes, compartment clearances and component numbers only — cutting sizes are on the
             component pages.
  aside      the expected final appearance (small), materials and finishes, manufacturing notes, the customer's
             requirements, and the request's QR link
  footer     page number

Component pages (complex furniture, or a medium piece with more than four parts to cut): an adaptive grid of
about four to six drawings. Each card is one manufacturing piece (a door, shelf, panel, divider, drawer box,
leg or custom piece), identical pieces grouped with their quantity. A fused piece is drawn from its envelope, which is not a cutting size.

Dimensions are vectors from the capture (each edge's true 3D value, never a length measured off the picture):
extension lines, a dimension line with arrows, the value parallel to the line (never upside down). A label that
finds no clean place on the assembly becomes the component's number. Nothing here measures a picture.
"""

from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from PIL import Image
from reportlab.graphics import renderPDF
from reportlab.graphics.barcode.qr import QrCodeWidget
from reportlab.graphics.shapes import Drawing
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A3, A4, landscape
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen.canvas import Canvas
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box as rect
from shapely.prepared import prep

from app.services.request_report import AMBER, LINE, MUTED, NAVY, WHITE, WOOD_TYPES, _date, _money, _type_text, fit, logo, shaped, wrap

Lang = Literal["ar", "en"]
PW, PH = landscape(A4)  # 841.9 × 595.3 pt
PAGE = (PW, PH)
MARGIN = 8 / 25.4 * 72  # 8 mm print-safe
INNER = HexColor("#334155")
DIM = HexColor("#0F2A4A")
EXT = HexColor("#7C8DA4")
TEAL = HexColor("#0E7C66")
GOLD_REF = HexColor("#9A5B00")
ORANGE = HexColor("#E36A12")

DIM_PT = 11.0  # dimension text, large enough to read on a printed A4
DIM_MIN_PT = 9.5  # the smallest it is ever drawn (a repeated detail)
ARROW = 5.4  # arrow head length, pt
GAP = 2.6  # extension line gap from the model, pt
LANE = 16.0  # lane spacing, pt (a label's height + air)
FIRST_LANE = 13.0  # first lane's distance from the measured edge, pt
CELL = 3.0  # silhouette grid, pt
CALLOUT_R = 7.2  # a component ID's circle (P12 at 6 pt)

L: dict[str, dict[str, str]] = {
    "en": {
        "title": "Furniture Work Order", "ref": "Ref.", "qty": "Quantity", "pcs": "pcs", "date": "Date", "deadline": "Delivery by",
        "location": "Location", "customer": "Customer", "budget": "Budget", "overall": "Overall", "cm": "cm", "mm": "mm",
        "appearance": "Expected final appearance", "appearance_ai": "Appearance reference (generated), not a photo of the made piece",
        "materials": "Materials and finishes", "schedule": "Component schedule", "id": "ID", "part": "Component", "per": "Per unit",
        "total": "Total", "sizes": "Dimensions", "mat": "Mat.", "requirements": "Customer requirements", "none": "No additional requirements.",
        "more_rows": "+{n} more components in the full schedule (scan the code)", "continued": "… continued in the full request (scan the code)",
        "verify": "Verify before fabrication", "envelope": "overall", "footer": "Sizes are drawn on the views. Every component measurement is in the linked request.",
        "scan": "Full request, 3D model and all measurements", "page": "1 / 1", "generated": "Generated", "added": "added",
        "pieces": "Component drawings", "est_size": "Estimated size", "enlarged": "enlarged", "qty_n": "Qty: {n}",
        "assembly_foot": "Overall sizes and compartments are on this page. Each component is drawn on the following pages.",
        "piece_foot": "Estimated sizes are marked before cutting. Identical components share one drawing and their quantity.",
        "w": "W", "h": "H", "d": "D", "seat": "Seat height", "clear": "clear", "thk": "Thk.", "rod": "Rod", "L": "L", "dia": "Ø",
        "board": "Board", "solid": "Solid wood", "paint": "Paint", "fabric": "Upholstery fabric", "glass": "Glass / mirror", "metal": "Metal",
        "original": "As designed (model finish)", "callouts": "Not drawn for space:", "est": "estimated", "set": "set",
        "id_s": "#", "per_s": "Per", "total_s": "Total", "mat_s": "Mat.", "qty_col": "Qty",
        "width": "Width", "height": "Height", "depth": "Depth", "model_size": "Model as drawn", "sized_apart": "Each side set on its own", "cross": "Section", "measures": "Measurements",
        "dia_upper": "Ø upper", "dia_lower": "Ø lower", "uph": "Upholstery",
        "where": "Where it fits", "the_piece": "The piece", "section_view": "Section", "detail_view": "Closer",
        "unknown_type": "Material type not specified", "surface": "Surface", "finish_colour": "Finish colour", "surface_pattern": "Surface pattern",
        "board_tbd": "board and thickness to specify", "chosen_mm": "chosen material: {mm} mm",
        "specs": "Construction details", "confirmed": "Customer's choice", "estimated_tag": "Estimated from the photo — confirm with the customer",
        "unspecified_tag": "Not specified — confirm with the customer", "sp_drawer_box": "Drawer box (W × D × H)", "tbd": "to be specified", "left": "left", "right": "right", "top": "top", "bottom": "bottom",
        "sp_hinged_doors": "Hinged doors", "sp_sliding_doors": "Sliding doors", "sp_hinge_side": "Hinge side", "sp_hinge_count": "Hinges per door",
        "sp_drawers": "Drawers", "sp_runners": "Drawer runners (type, length)", "sp_handles": "Handles: {n}", "sp_locks": "Locks: {n}",
        "sp_plinth": "Plinth height", "sp_back_panel": "Back panel", "sp_shelves": "Shelves", "sp_edge_banding": "Edge banding",
        "sp_compartment": "Clear space {n}: W {w}{h} cm", "sp_open_clearance": "Door opening clearance: {total} cm (+{more} cm)",
        "sp_drawer_clearance": "Drawer pull-out clearance: {total} cm (+{more} cm)", "hinges_on": "Hinges on the {side}",
        "m_board": "Board", "m_material": "Material", "m_colour": "Colour", "m_sheen": "Sheen", "m_thick": "Thickness", "m_unset": "Not specified",
        "m_drawn": "drawn {mm} mm", "est_photo": "Estimated from the photo", "m_more": "+{n} more materials",
    },
    "ar": {
        "title": "طلب تنفيذ أثاث", "ref": "مرجع", "qty": "الكمية", "pcs": "قطعة", "date": "التاريخ", "deadline": "التسليم قبل",
        "location": "المكان", "customer": "العميل", "budget": "الميزانية", "overall": "المقاسات الخارجية", "cm": "سم", "mm": "مم",
        "appearance": "الشكل النهائي المقترح", "appearance_ai": "مرجع للمظهر (مولّد)، ليس صورة للقطعة المنفذة",
        "materials": "الخامات والتشطيبات", "schedule": "جدول المكونات", "id": "الرقم", "part": "المكون", "per": "للقطعة",
        "total": "الإجمالي", "sizes": "المقاسات", "mat": "الخامة", "requirements": "طلبات العميل", "none": "لا توجد طلبات إضافية.",
        "more_rows": "+{n} مكونات أخرى في الجدول الكامل (امسح الكود)", "continued": "… التكملة في الطلب الكامل (امسح الكود)",
        "verify": "يُراجع قبل التنفيذ", "envelope": "مقاس كلي", "footer": "المقاسات مرسومة على المناظر. مقاس كل مكون في الطلب المرتبط.",
        "scan": "الطلب كاملاً والنموذج ثلاثي الأبعاد وكل المقاسات", "page": "1 / 1", "generated": "أُنشئ", "added": "مضاف",
        "pieces": "رسومات القطع", "est_size": "مقاس تقديري", "enlarged": "مكبّر", "qty_n": "العدد: {n}",
        "assembly_foot": "المقاسات الخارجية والفراغات على هذه الصفحة، ورسومات القطع في الصفحات التالية.",
        "piece_foot": "المقاس التقديري موضّح قبل القص. القطع المتطابقة رسم واحد بعددها.",
        "w": "عرض", "h": "ارتفاع", "d": "عمق", "seat": "ارتفاع المقعد", "clear": "صافي", "thk": "سُمك", "rod": "ماسورة", "L": "طول", "dia": "قطر",
        "board": "ألواح", "solid": "خشب طبيعي", "paint": "دهان", "fabric": "قماش تنجيد", "glass": "زجاج / مرآة", "metal": "معدن",
        "original": "كما في التصميم", "callouts": "غير مرسوم لضيق المساحة:", "est": "تقديري", "set": "طقم",
        "id_s": "#", "per_s": "لكل", "total_s": "الكل", "mat_s": "خامة", "qty_col": "العدد",
        "width": "العرض", "height": "الارتفاع", "depth": "العمق", "model_size": "مقاس النموذج", "sized_apart": "كل ضلع بمقاسه", "cross": "المقطع", "measures": "المقاسات",
        "dia_upper": "قطر علوي", "dia_lower": "قطر سفلي", "uph": "تنجيد",
        "where": "مكانه", "the_piece": "القطعة", "section_view": "مقطع", "detail_view": "عن قرب",
        "unknown_type": "نوع الخامة غير محدد", "surface": "التشطيب", "finish_colour": "لون التشطيب", "surface_pattern": "نقشة السطح",
        "board_tbd": "اللوح والسُمك يُحددان", "chosen_mm": "الخامة المختارة: {mm} مم",
        "specs": "مواصفات التنفيذ", "confirmed": "اختيار العميل", "estimated_tag": "تقديري من الصورة — يُؤكد مع العميل",
        "unspecified_tag": "غير محددة — تُؤكد مع العميل", "sp_drawer_box": "صندوق الدرج (عرض × عمق × ارتفاع)", "tbd": "يُحدد", "left": "يسار", "right": "يمين", "top": "أعلى", "bottom": "أسفل",
        "sp_hinged_doors": "ضلف بمفصلات", "sp_sliding_doors": "ضلف سحّاب", "sp_hinge_side": "جهة المفصلات", "sp_hinge_count": "عدد المفصلات لكل ضلفة",
        "sp_drawers": "أدراج", "sp_runners": "مجرى الدرج (النوع والطول)", "sp_handles": "مقابض: {n}", "sp_locks": "كوالين: {n}",
        "sp_plinth": "ارتفاع الوزرة", "sp_back_panel": "لوح الظهر", "sp_shelves": "رفوف", "sp_edge_banding": "شريط الحواف",
        "sp_compartment": "صافي الفراغ {n}: عرض {w}{h} سم", "sp_open_clearance": "المساحة المطلوبة لفتح الباب: {total} سم (+{more} سم)",
        "sp_drawer_clearance": "المساحة المطلوبة لسحب الدرج: {total} سم (+{more} سم)", "hinges_on": "مفصلات على {side}",
        "m_board": "اللوح", "m_material": "الخامة", "m_colour": "اللون", "m_sheen": "اللمعة", "m_thick": "السُمك", "m_unset": "غير محدد",
        "m_drawn": "بالرسم {mm} مم", "est_photo": "تقديري من الصورة", "m_more": "+{n} خامات أخرى",
    },
}

# The manufacturing schedule, the family's construction details, materials by where they come from, and the
# report's readiness (pages after the assembly).
L["en"].update({
    "sched_title": "Component schedule and specifications", "c_id": "ID", "c_part": "Component", "c_per": "Qty / item", "c_total": "Total qty",
    "c_dims": "Dimensions", "c_mat": "Material", "tbc": "To be confirmed", "sched_cont": "Component schedule (continued)",
    "sp_overall": "Overall (W × D × H)", "sp_seat_height": "Seat height", "sp_seat": "Seat (W × D)", "sp_armrest": "Armrests",
    "sp_backrest": "Backrest", "sp_base_frame": "Wooden base frame", "sp_legs": "Legs", "sp_cushions": "Cushions", "sp_upholstery": "Upholstery",
    "sp_foam": "Foam (density, thickness)", "sp_tabletop": "Tabletop", "sp_apron": "Aprons / support rails", "sp_decoration": "Decorative components",
    "sp_mattress": "Mattress space", "sp_headboard": "Headboard", "sp_side_rail": "Side rails", "sp_footboard": "Footboard",
    "sp_mattress_support": "Base and mattress support", "s_w": "W", "s_d": "D", "s_h": "H", "s_l": "L", "s_t": "Thk.", "s_a": "section", "s_n": "{n} ×",
    "src_chosen": "Customer-confirmed", "src_model": "Model-derived estimate", "src_missing": "Missing — confirm with the customer",
    "mat_none": "No material is specified for these components.", "m_appearance": "appearance only, not a structural wood type",
    "ready_title": "Manufacturing readiness", "st_ready": "Ready for quotation", "st_confirm": "Requires specification confirmation",
    "st_verified": "Manufacturing details verified", "is_scale": "The model's real scale is not known: confirm every size.",
    "is_size": "Requested and drawn sizes differ: {what}.", "is_undrawn": "No drawing for {refs}.", "is_unmarked": "Not numbered on the assembly (see their own drawings): {refs}.",
    "is_estimated": "Envelope or estimated sizes, not cutting sizes: {refs}.", "is_mat_missing": "No material for {refs}.",
    "is_mat_est": "Materials estimated from the model (confirm): {refs}.", "is_specs": "To be confirmed: {what}.",
    "is_hidden": "Measured: the visible geometry of the 3D model. Not in the model: internal structure, joinery and hidden frames — the maker confirms them.",
    "family": "Furniture type", "fam_sofa": "Sofa / salon seating", "fam_chair": "Chair / armchair", "fam_table": "Table", "fam_ottoman": "Ottoman / bench",
    "fam_bed": "Bed", "fam_storage": "Wardrobe / storage", "fam_other": "Furniture",
    "assembly_foot_family": "Overall sizes on the elevations, component numbers on the perspective. The schedule and each component follow.",
    "page_n": "Page {pages}", "pages_col": "Pages", "total_budget": "Total room budget", "status_col": "Status", "room_ref": "Request",
})
L["ar"].update({
    "sched_title": "جدول المكونات والمواصفات", "c_id": "الرقم", "c_part": "المكون", "c_per": "للقطعة", "c_total": "الإجمالي",
    "c_dims": "المقاسات", "c_mat": "الخامة", "tbc": "يُؤكد لاحقًا", "sched_cont": "جدول المكونات (تكملة)",
    "sp_overall": "المقاس الكلي (عرض × عمق × ارتفاع)", "sp_seat_height": "ارتفاع المقعد", "sp_seat": "المقعد (عرض × عمق)", "sp_armrest": "مساند الذراع",
    "sp_backrest": "الظهر", "sp_base_frame": "هيكل القاعدة الخشبي", "sp_legs": "الأرجل", "sp_cushions": "الوسائد", "sp_upholstery": "التنجيد",
    "sp_foam": "الإسفنج (الكثافة والسُمك)", "sp_tabletop": "سطح الطاولة", "sp_apron": "الأحزمة والعوارض", "sp_decoration": "الحليات الزخرفية",
    "sp_mattress": "مساحة المرتبة", "sp_headboard": "لوح الرأس", "sp_side_rail": "جوانب السرير", "sp_footboard": "لوح القدم",
    "sp_mattress_support": "القاعدة وحامل المرتبة", "s_w": "عرض", "s_d": "عمق", "s_h": "ارتفاع", "s_l": "طول", "s_t": "سُمك", "s_a": "مقطع", "s_n": "{n} ×",
    "src_chosen": "اختيار العميل", "src_model": "تقديري من النموذج", "src_missing": "غير محددة — تُؤكد مع العميل",
    "mat_none": "لم تُحدد خامة لهذه المكونات.", "m_appearance": "مظهر فقط، وليس نوع الخشب الإنشائي",
    "ready_title": "جاهزية التنفيذ", "st_ready": "جاهز للتسعير", "st_confirm": "يحتاج تأكيد المواصفات", "st_verified": "تفاصيل التنفيذ مؤكدة",
    "is_scale": "مقياس النموذج الحقيقي غير معروف: تُؤكد كل المقاسات.", "is_size": "المقاس المطلوب يختلف عن المرسوم: {what}.",
    "is_undrawn": "لا يوجد رسم لـ {refs}.", "is_unmarked": "غير مرقّم على التجميع (انظر رسمه الخاص): {refs}.",
    "is_estimated": "مقاس كلي أو تقديري وليس مقاس قص: {refs}.", "is_mat_missing": "لا توجد خامة لـ {refs}.",
    "is_mat_est": "خامات تقديرية من النموذج (تُؤكد): {refs}.", "is_specs": "يُؤكد لاحقًا: {what}.",
    "is_hidden": "المقاس: الشكل الظاهر للنموذج ثلاثي الأبعاد. غير موجود في النموذج: الهيكل الداخلي والتعشيق والإطارات المخفية — يؤكدها الصانع.",
    "family": "نوع القطعة", "fam_sofa": "كنبة / صالون", "fam_chair": "كرسي / فوتيه", "fam_table": "طاولة", "fam_ottoman": "بف / بنش",
    "fam_bed": "سرير", "fam_storage": "دولاب / تخزين", "fam_other": "أثاث",
    "assembly_foot_family": "المقاسات الكلية على المساقط، وأرقام المكونات على المنظور. الجدول وكل مكون في الصفحات التالية.",
    "page_n": "صفحة {pages}", "pages_col": "الصفحات", "total_budget": "ميزانية الغرفة الكلية", "status_col": "الحالة", "room_ref": "الطلب",
})

# A room report's piece page: every size named on the drawing (Leg height: 26.1 cm), and its component table.
L["en"].update({
    "n_overall_width": "Overall width", "n_overall_height": "Overall height", "n_overall_depth": "Overall depth", "n_seat_height": "Seat height",
    "n_arm_height": "Armrest height", "n_back_height": "Backrest height", "n_headboard_height": "Headboard height", "n_footboard_height": "Footboard height",
    "n_leg_height": "Leg height", "n_leg_length": "Leg length", "n_top_thickness": "Tabletop thickness", "n_clear": "Clear opening", "n_rod": "Rod height",
    "n_length": "Length", "specs_more": "+{n} more details in the linked request",
    "more_parts": "More components (scan the code): {refs}",
    "room_foot": "≈ an estimate from the model's envelope: confirm before cutting. Other sizes are measured on the 3D model. The full component schedule: scan the code.",
})
L["ar"].update({
    "n_overall_width": "العرض الكلي", "n_overall_height": "الارتفاع الكلي", "n_overall_depth": "العمق الكلي", "n_seat_height": "ارتفاع المقعد",
    "n_arm_height": "ارتفاع مسند الذراع", "n_back_height": "ارتفاع الظهر", "n_headboard_height": "ارتفاع لوح الرأس", "n_footboard_height": "ارتفاع لوح القدم",
    "n_leg_height": "ارتفاع الرجل", "n_leg_length": "طول الرجل", "n_top_thickness": "سُمك سطح الطاولة", "n_clear": "الفتحة الصافية", "n_rod": "ارتفاع الماسورة",
    "n_length": "الطول", "specs_more": "+{n} تفاصيل أخرى في الطلب المرتبط",
    "more_parts": "مكونات أخرى (امسح الكود): {refs}",
    "room_foot": "≈ مقاس تقديري من حدود النموذج: يُؤكد قبل القص. باقي المقاسات مقاسة على النموذج ثلاثي الأبعاد. جدول المكونات الكامل: امسح الكود.",
})

# The furniture family when the capture predates it (frontend workOrder.familyOf: the same words, in the same order).
FAMILY_WORDS = [
    ("storage", re.compile(r"wardrobe|cupboard|closet|cabinet|dresser|sideboard|buffet|bookcase|bookshelf|nightstand|bedside|commode|chest of|tv ?unit|خزانة|دولاب|نيش|كومود|بوفيه|مكتبة|تسريحة|شيفونيرة|جزامة", re.I)),
    ("ottoman", re.compile(r"ottoman|pouf|puff|footstool|foot ?rest|bench|stool|بف|بوف|بنش|تابوريه", re.I)),
    ("chair", re.compile(r"chair|armchair|fauteuil|كرسي|كراسي|كرسى|فوتيه|فوتيي", re.I)),
    ("sofa", re.compile(r"sofa|couch|settee|loveseat|salon|sectional|seater|كنبة|كنب|أريكة|اريكة|ركنة|صالون|انتريه|أنتريه", re.I)),
    ("bed", re.compile(r"\bbed\b|bedframe|bed ?frame|سرير|تخت", re.I)),
    ("table", re.compile(r"table|desk|console|ترابيزة|طاولة|سفرة|مكتب|طربيزة", re.I)),
]
# A cabinet's details: never printed for a family piece that does not open (an older capture's misreadings).
CABINET_SPECS = {"hinged_doors", "sliding_doors", "hinge_side", "hinge_count", "drawers", "drawer_box", "runners", "handles", "locks", "plinth",
                 "back_panel", "shelves", "compartment", "open_clearance", "drawer_clearance", "edge_banding"}


def family_of(design: dict[str, Any], wo: dict[str, Any], meta: dict[str, Any]) -> str:
    """The capture's family; for an older capture, read from the title and the part names like the frontend does."""
    if wo.get("family"):
        return str(wo["family"])
    names = " ".join(str(r.get("name") or "") for r in wo.get("schedule") or meta.get("parts") or [])
    for text in (design.get("title") or "", (design.get("source") or {}).get("title") or "", names):
        text = re.sub(r"[_\-.]+", " ", str(text))
        for family, words in FAMILY_WORDS:
            if words.search(text):
                return family
    return "storage" if (meta.get("opened") or 0) else "other"


def readable_title(name: str) -> str:
    """A file-like name as words: "01_classic_two_seater_sofa" → "Classic two seater sofa"."""
    text = re.sub(r"^\d+[\s_\-.]*", "", str(name or ""))
    return _readable(text) if text else str(name or "")


# Egyptian workshop words for the parts a schedule names (the capture's own names are kept when they are specific).
SHOP_AR = [
    (r"\b(left|right)?\s*side", "لوح جانبي"), (r"\btop\b|top cap", "لوح علوي"), (r"\bbottom\b|\bbase panel", "لوح سفلي"), (r"\bback\b", "لوح خلفي"),
    (r"divider|partition", "فاصل رأسي"), (r"shel", "رف"), (r"drawer", "درج"), (r"\bdoor", "ضلفة"), (r"mirror", "مرآة"), (r"\blegs?\b", "رجل"),
    (r"plinth|kick", "وزرة"), (r"rod|rail", "ماسورة تعليق"), (r"support", "دعامة"), (r"\bpost", "قائم"), (r"seat|chair base", "المقعد"), (r"back ?rest|chair back", "الظهر"),
]


def num(v: float) -> str:
    """One decimal at most, none when whole (no false precision)."""
    return f"{v:.0f}" if abs(v - round(v)) < 0.05 else f"{v:.1f}"


# A single piece longer than this was not stored in metres. Dividing is done only when the centimetre reading is
# itself a possible piece, or when the model's own size shows the stored number is about 100× too big.
FURNITURE_MAX_M = 30.0


def metres_of(stated: float, natural: float | None = None) -> float:
    """Metres for one stored length. A real metre value is returned as it is."""
    if not (stated > 0) or not math.isfinite(stated):
        return stated
    if natural and 0.02 < natural < FURNITURE_MAX_M:
        ratio = stated / natural
        if 50 < ratio < 150:
            return stated / 100
    if stated > FURNITURE_MAX_M and 0.05 <= stated / 100 <= FURNITURE_MAX_M:
        return stated / 100
    return stated


def centimetres(stored_m: dict[str, Any]) -> dict[str, float]:
    """Centimetres for the report, converted once from metres (centimetres that were stored as metres are read first)."""
    return {k: metres_of(float(stored_m[k])) * 100 for k in ("width", "height", "depth") if stored_m.get(k)}


# ---------------------------------------------------------------- the dimension engine (pure, testable)


@dataclass
class Placed:
    text: str
    a: tuple[float, float]  # dimension line ends (page pt)
    b: tuple[float, float]
    ext: list[tuple[tuple[float, float], tuple[float, float]]]
    label: Polygon
    centre: tuple[float, float]
    angle: float  # degrees, (-90, 90]
    size: float
    short: bool
    inside: bool
    dim: dict[str, Any] = field(default_factory=dict)


@dataclass
class Callout:
    """A size that found no clean place: the component's own schedule ID (P6) beside it, the same as in the table
    (where its sizes are); none for a size without a component (a compartment: in the construction details)."""
    n: int
    at: tuple[float, float]
    circle: Polygon
    text: str
    tag: str | None = None
    anchor: tuple[float, float] | None = None  # the point on the part its leader line ends at


def upright(angle: float) -> float:
    """A label's angle so it never reads upside down: (-90, 90]."""
    while angle > 90:
        angle -= 180
    while angle <= -90:
        angle += 180
    return angle


def label_poly(cx: float, cy: float, width: float, height: float, angle: float) -> Polygon:
    return affinity.rotate(rect(cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2), angle, origin=(cx, cy))


class Silhouette:
    """Where the drawing has ink (the model and its outlines), on a CELL grid in page coordinates."""

    def __init__(self, image: bytes | None, x: float, y: float, w: float, h: float):
        self.cells: set[tuple[int, int]] = set()
        self.x, self.y = x, y
        if not image:
            return
        im = Image.open(io.BytesIO(image)).convert("L")
        cols, rows = max(1, int(w / CELL)), max(1, int(h / CELL))
        small = im.resize((cols, rows), Image.BOX)  # a cell's mean; any ink in it darkens it
        px = small.load()
        for j in range(rows):
            for i in range(cols):
                if px[i, j] < 247:
                    self.cells.add((i, rows - 1 - j))

    def hits(self, poly: Polygon) -> bool:
        x0, y0, x1, y1 = poly.bounds
        p = prep(poly)
        for i in range(int((x0 - self.x) // CELL), int((x1 - self.x) // CELL) + 1):
            for j in range(int((y0 - self.y) // CELL), int((y1 - self.y) // CELL) + 1):
                if (i, j) in self.cells and p.contains(Point(self.x + (i + 0.5) * CELL, self.y + (j + 0.5) * CELL)):
                    return True
        return False


class DimLayout:
    """Places a view's dimensions inside its panel (see the module notes). `place_all` returns the placed ones and the
    callouts for those that found no clean place."""

    def __init__(self, panel: tuple[float, float, float, float], silhouette: Silhouette, blocks: list[Polygon] | None = None, roomy: bool = False, clear: bool = False):
        x, y, w, h = panel
        self.panel = rect(x, y, x + w, y + h).buffer(-1.0)
        self.roomy = roomy
        # a room page: every outside size starts past the drawing (never on it), every number has a leader line
        self.clear = clear
        self.leaders: list[LineString] = []
        self.sil = silhouette
        self.labels: list[Polygon] = list(blocks or [])
        self.lines: list[LineString] = []
        self.exts: list[LineString] = []
        self.placed: list[Placed] = []
        self.callouts: list[Callout] = []
        self.unplaced: list[dict[str, Any]] = []

    def _free(self, label: Polygon, line: LineString, exts: list[LineString], outside: bool, chain_lines: list[LineString]) -> bool:
        if not self.panel.contains(label) or not self.panel.contains(line):
            return False
        grown = label.buffer(4.0 if self.roomy else 1.2)
        if any(grown.intersects(o) for o in self.labels):
            return False
        if any(label.intersects(l) for l in self.lines) or any(line.intersects(o) for o in self.labels):
            return False
        if any(e.intersects(o) for e in exts for o in self.labels) or any(label.intersects(e) for e in self.exts):
            return False
        if any(line.crosses(o) for o in chain_lines):
            return False
        return not (outside and self.sil.hits(label.buffer(0.6)))

    def place(self, d: dict[str, Any], text: str, size: float, start_lane: int, chain_lines: list[LineString]) -> tuple[Placed | None, int]:
        a, b, n = d["_a"], d["_b"], d["_n"]
        length = math.dist(a, b)
        if length < 0.5:
            return None, -1
        u = ((b[0] - a[0]) / length, (b[1] - a[1]) / length)
        angle = upright(math.degrees(math.atan2(u[1], u[0])))
        tw = pdfmetrics.stringWidth(shaped(text), "Sans-Bold", size) + 4
        th = size * 1.3
        inside = d.get("placement") == "inside"
        # Component cards step each lane by the label itself. The assembly keeps its fixed lanes.
        step = max(th + 6, 12) if self.roomy else LANE
        if self.roomy:
            # Outward first, then the other side of the part: a leg against the card edge still gets its length.
            lanes = ([(+1, step * (k + 1)) for k in range(start_lane, start_lane + 6)] + [(-1, step * (k + 1)) for k in range(6)] if not inside
                     else [(-1, step), (-1, step * 2), (+1, 0.0), (-1, step * 3), (+1, step), (+1, step * 2)])
        else:
            # on the part: into it first (n points away from the drawing's centre), on its edge, a little out at most
            base = self._shadow(a, b, n) if self.clear and not inside else 0.0
            first, lane_w = (ROOM_FIRST, ROOM_LANE) if self.clear else (FIRST_LANE, LANE)
            lanes = [(-1, 6.0), (-1, 12.0), (+1, 0.0), (-1, 18.0), (+1, 6.0), (-1, 24.0), (-1, 34.0), (-1, 46.0), (-1, 60.0), (-1, 78.0)] if inside else [(+1, base + first + lane_w * k) for k in range(start_lane, start_lane + 9)]
        for side, off in lanes:
            nn = (n[0] * side, n[1] * side)
            pa = (a[0] + nn[0] * off, a[1] + nn[1] * off)
            pb = (b[0] + nn[0] * off, b[1] + nn[1] * off)
            short = length < tw + 2 * ARROW + 4
            mid = ((pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2)
            # A short edge cannot carry its text. On a component card the text sits beside the edge, clear of the
            # neighbouring size; elsewhere it runs on past the arrow.
            beside = [(mid[0] + nn[0] * (th / 2 + 8), mid[1] + nn[1] * (th / 2 + 8)), (mid[0] - nn[0] * (th / 2 + 8), mid[1] - nn[1] * (th / 2 + 8))]
            past = [(pb[0] + u[0] * (tw / 2 + ARROW + 3), pb[1] + u[1] * (tw / 2 + ARROW + 3)), (pa[0] - u[0] * (tw / 2 + ARROW + 3), pa[1] - u[1] * (tw / 2 + ARROW + 3))]
            # A long edge can be clear at one end (the rest runs behind the assembly ghost). Slide the label there.
            along = [] if not self.roomy else [
                (pa[0] * 0.72 + pb[0] * 0.28, pa[1] * 0.72 + pb[1] * 0.28),
                (pa[0] * 0.28 + pb[0] * 0.72, pa[1] * 0.28 + pb[1] * 0.72),
            ]
            centres = ([mid, *along] if not short else beside + past + along) if self.roomy else ([mid] if not short else past + [(mid[0] + nn[0] * (th / 2 + 1.5), mid[1] + nn[1] * (th / 2 + 1.5))])
            cands = [(c, angle) for c in centres]
            if self.clear and abs(u[1]) > 0.9 and d.get("rank", 0) >= 9:  # an overall height: its name level, beside it
                cands.insert(0, ((mid[0] + nn[0] * (tw / 2 + 6), mid[1] + nn[1] * (tw / 2 + 6)), 0.0))
            for c, angle in cands:
                label = label_poly(c[0], c[1], tw, th, angle)
                tail = ARROW + 3 if short else 0
                line = LineString([(pa[0] - u[0] * tail, pa[1] - u[1] * tail), (pb[0] + u[0] * tail, pb[1] + u[1] * tail)])
                exts = [] if off == 0 else [LineString([(a[0] + nn[0] * GAP, a[1] + nn[1] * GAP), (pa[0] + nn[0] * 2, pa[1] + nn[1] * 2)]),
                                            LineString([(b[0] + nn[0] * GAP, b[1] + nn[1] * GAP), (pb[0] + nn[0] * 2, pb[1] + nn[1] * 2)])]
                # the label sits on its line (the line is broken under it): only other things may not touch it
                own_line = line.difference(label.buffer(0.5))
                check_line = own_line if not own_line.is_empty else line
                if self._free(label, check_line if isinstance(check_line, LineString) else line, exts, not inside, chain_lines):
                    p = Placed(text, pa, pb, [((e.coords[0]), (e.coords[1])) for e in exts], label, c, angle, size, short, inside, d)
                    self.placed.append(p)
                    self.labels.append(label)
                    self.lines.append(line)
                    self.exts.extend(exts)
                    return p, (lanes.index((side, off)) + start_lane) if not inside else 0
        return None, -1

    def ladder(self, group: list[dict[str, Any]], side: str, texts: list[str], size: float) -> bool:
        """Heights from the floor on one side of an elevation (seat, armrest, leg) as levels: one datum line beside the
        drawing, an extension line from each feature to it, an arrow from the floor to each level and the level's name
        written level with it. False (nothing placed) when it does not fit."""
        sgn = -1.0 if side == "l" else 1.0
        floor = min(min(d["_a"][1], d["_b"][1]) for d in group)
        tops = [max(d["_a"][1], d["_b"][1]) for d in group]
        xs = [self.sil.x + (i + 0.5) * CELL for i, j in self.sil.cells if floor <= self.sil.y + (j + 0.5) * CELL <= max(tops)]
        reach = (max(xs) if sgn > 0 else min(xs)) if xs else (max if sgn > 0 else min)(d["_a"][0] for d in group)
        xd = reach + sgn * 10
        th = size * 1.3
        items = sorted(zip(group, texts, tops), key=lambda t: t[2])
        placed, labels, exts, prev = [], [], [], -1e9
        for d, text, top in items:
            ly = max(top, prev + th + 1.5)  # two levels closer than a label: the upper one's name a little higher
            prev = ly
            tw = pdfmetrics.stringWidth(shaped(text), "Sans-Bold", size) + 4
            centre = (xd + sgn * (6 + tw / 2), ly)
            label = label_poly(centre[0], centre[1], tw, th, 0.0)
            row = [self.sil.x + (i + 0.5) * CELL for i, j in self.sil.cells if abs(self.sil.y + (j + 0.5) * CELL - top) <= CELL * 1.5]
            fx = (max(row) if sgn > 0 else min(row)) if row else (d["_a"][0] if d["_a"][1] >= d["_b"][1] else d["_b"][0])
            ext = ((fx + sgn * GAP, top), (xd + sgn * 3, top))
            if not self.panel.contains(label) or self.sil.hits(label.buffer(0.6)) or any(label.buffer(1.2).intersects(o) for o in self.labels + labels) \
                    or any(label.intersects(o) for o in self.lines + self.exts):
                return False
            labels.append(label)
            exts.append(LineString(ext))
            placed.append(Placed(text, (xd, floor), (xd, top), [ext], label, centre, 0.0, size, False, False, {**d, "_level": True}))
        low = min(group, key=lambda d: min(d["_a"][1], d["_b"][1]))
        fx = low["_a"][0] if low["_a"][1] <= low["_b"][1] else low["_b"][0]
        placed[0].ext.append(((fx + sgn * GAP, floor), (xd + sgn * 3, floor)))
        self.placed.extend(placed)
        self.labels.extend(labels)
        self.exts.extend(exts)
        self.lines.append(LineString([(xd, floor), (xd, max(tops))]))
        return True

    def _shadow(self, a: tuple[float, float], b: tuple[float, float], n: tuple[float, float]) -> float:
        """How far the drawing reaches past the edge a–b along n, within the edge's own span: lanes start beyond it."""
        length = math.dist(a, b) or 1.0
        u = ((b[0] - a[0]) / length, (b[1] - a[1]) / length)
        far = 0.0
        for i, j in self.sil.cells:
            dx, dy = self.sil.x + (i + 0.5) * CELL - a[0], self.sil.y + (j + 0.5) * CELL - a[1]
            if -CELL <= dx * u[0] + dy * u[1] <= length + CELL:
                far = max(far, dx * n[0] + dy * n[1])
        return far

    def callout(self, d: dict[str, Any], text: str) -> Callout:
        """The component's schedule ID in a circle beside it (one per component and view), its leader line ending on
        the part (a room page keeps the circle off the drawing where it can, and no leader crosses another)."""
        a, b, n = d["_a"], d["_b"], d["_n"]
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        k = len(self.callouts) + 1
        tag = d.get("ref")
        same = next((co for co in self.callouts if tag and co.tag == tag), None)
        if same or not tag:  # already marked here, or nothing to point at: its size is in the schedule / details
            co = Callout(k, same.at if same else mid, same.circle if same else Point(mid).buffer(0.1), text, None)
            self.callouts.append(co)
            return co
        radii = (18, 26, 36, 48, 62, 78, 96, 120) if self.clear else (8, 14, 20, 28, 36, 46)
        for off_drawing, strict in (((True, True), (False, True), (False, False)) if self.clear else ((False, True),)):
            for r in radii:
                for ang in range(0, 360, 20 if self.clear else 30):
                    c = (mid[0] + n[0] * r * math.cos(math.radians(ang)) - n[1] * r * math.sin(math.radians(ang)), mid[1] + n[1] * r * math.cos(math.radians(ang)) + n[0] * r * math.sin(math.radians(ang)))
                    circle = Point(c).buffer(CALLOUT_R)
                    if not self.panel.contains(circle) or any(circle.intersects(o) for o in self.labels) or any(circle.intersects(l) for l in self.lines):
                        continue
                    edge = (c[0] + (mid[0] - c[0]) * CALLOUT_R / r, c[1] + (mid[1] - c[1]) * CALLOUT_R / r)
                    leader = LineString([mid, edge])
                    if self.clear and (any(leader.intersects(o) for o in self.labels) or any(leader.intersects(l) for l in self.leaders + (self.lines if strict else []))):
                        continue
                    if off_drawing and self.sil.hits(circle):
                        continue
                    self.labels.append(circle)
                    self.leaders.append(leader)
                    co = Callout(k, c, circle, text, tag, mid)
                    self.callouts.append(co)
                    return co
        circle = Point(mid).buffer(CALLOUT_R)
        if self.clear and any(circle.intersects(o) for o in self.labels):  # nowhere to point from: the table has it
            co = Callout(k, mid, Point(mid).buffer(0.1), text, None)
            self.callouts.append(co)
            return co
        co = Callout(k, mid, circle, text, tag, mid)  # no free spot at all: on the part itself
        self.callouts.append(co)
        return co


LABEL_WORD = {"width": "w", "height": "h", "depth": "d", "length": "L"}  # a callout says what it measures


def dim_text(d: dict[str, Any], T: dict[str, str]) -> str:
    unit = T["mm"] if d.get("unit") == "mm" else T["cm"]
    value = f"{num(float(d['value']))} {unit}"
    label = d.get("label")
    if d.get("id", "").startswith("overall"):
        return f"{T[{'width': 'w', 'height': 'h', 'depth': 'd'}[label]]} {value}"
    end = str(d.get("id") or "")
    prefix = {"seat_height": T["seat"], "thickness": T["thk"], "length": T["L"], "cross": T["cross"], "compartment_width": T["clear"], "compartment_height": T["clear"], "diameter": T["dia_upper"] if end.endswith(":upper") else T["dia_lower"] if end.endswith(":lower") else T["dia"]}.get(label or "")
    if ":uph:" in end:
        name = {"width": T["width"], "height": T["height"], "depth": T["depth"], "thickness": T["thk"]}.get(label or "", "")
        prefix = f"{T['uph']} {name}".strip()
    if d.get("id", "").endswith(":rod"):
        prefix = T["rod"]
    text = f"{prefix} {value}" if prefix else value
    return f"{text} ({T['envelope']})" if d.get("approximate") else text


_WHAT_OF_ID = ((":leg", "leg_length"), (":arm_height", "arm_height"), (":rod", "rod"))


def named_dim(d: dict[str, Any], T: dict[str, str]) -> str:
    """A size as the carpenter reads it: what it is, then its value ("Leg height: 26.1 cm"); a part's own size with
    its component number ("P1 Width: 50 cm"); an estimate marked ≈."""
    unit = T["mm"] if d.get("unit") == "mm" else T["cm"]
    value = f"{'≈' if d.get('approximate') else ''}{num(float(d['value']))} {unit}"
    i, lab = str(d.get("id") or ""), str(d.get("label") or "")
    what = d.get("what") or ("seat_height" if lab == "seat_height" else next((w for end, w in _WHAT_OF_ID if i.endswith(end)), None))
    if i.startswith("overall") and lab in ("width", "height", "depth"):
        name = T[f"n_overall_{lab}"]
    elif what and f"n_{what}" in T:
        name = T[f"n_{what}"]
    elif lab.startswith("compartment"):
        name = T["n_clear"]
    else:
        part = {"width": T["width"], "height": T["height"], "depth": T["depth"], "thickness": T["thk"], "length": T["n_length"], "cross": T["cross"], "diameter": T["dia"]}.get(lab, "")
        name = f"{d['ref']} {part}".strip() if d.get("ref") else part
    return f"{name}: {value}" if name else value


def dim_key(d: dict[str, Any]) -> str:
    return f"{d.get('ref') or d.get('id')}:{d.get('label')}:{d.get('value')}"


def layout_view(dims: list[dict[str, Any]], panel: tuple[float, float, float, float], image_box: tuple[float, float, float, float], px: tuple[int, int],
                image: bytes | None, T: dict[str, str], blocks: list[Polygon] | None = None, shown: set[str] | None = None, text_pt: float = DIM_PT, roomy: bool = False, summarise: bool = False,
                clear: bool = False) -> DimLayout:
    """Every dimension of one view placed (or a callout), in order: priority, then lane rank, then the longest.
    `clear` (a room page): every size named, one text size, outside the drawing first (on a part only when nothing
    else fits; a clear opening stays inside its compartment)."""
    ix, iy, iw, ih = image_box
    s = iw / px[0]
    lay = DimLayout(panel, Silhouette(image, ix, iy, iw, ih), blocks, roomy, clear)
    for d in dims:
        d["_a"] = (ix + d["a"][0] * s, iy + ih - d["a"][1] * s)
        d["_b"] = (ix + d["b"][0] * s, iy + ih - d["b"][1] * s)
        nl = math.hypot(d["n"][0], d["n"][1]) or 1
        d["_n"] = (d["n"][0] / nl, -d["n"][1] / nl)
    chains: dict[str, int] = {}
    chain_lines: dict[str, list[LineString]] = {}
    if clear:  # heights from the floor as levels where a side has several
        for side, group in ladder_groups(dims).items():
            if lay.ladder(group, side, [named_dim(d, T) for d in group], text_pt):
                gone = {id(d) for d in group}
                dims = [d for d in dims if id(d) not in gone]
                if shown is not None:
                    shown.update(dim_key(d) for d in group)
    # The most important first (overall sizes, compartments), outside before inside, inner lanes before outer ones.
    order = sorted(dims, key=lambda d: (d.get("priority", 2), d.get("placement") != "outside", d.get("rank", 0), -math.dist(d["_a"], d["_b"])))
    # An overall size takes the lane just outside its side's parts (lane 1 when parts share the side, else lane 0);
    # the parts then fill the lane nearest the model.
    shared = {d.get("chain") for d in dims if d.get("placement") == "outside" and d.get("rank", 0) < 9}
    for d in order:
        text = named_dim(d, T) if clear else dim_text(d, T)
        size = text_pt if clear else DIM_MIN_PT if d.get("priority") == 3 else text_pt
        chain = d.get("chain", "inside")
        start = 0 if d.get("placement") == "inside" else (1 if chain in shared else 0) if d.get("rank", 0) >= 9 else 0
        named = f"{d['ref']} {T.get(LABEL_WORD.get(d.get('label') or '', ''), '')} {text}".replace("  ", " ") if d.get("ref") else text
        drawn_elsewhere = shown is not None and dim_key(d) in shown
        if not d.get("visible", True):
            if summarise:
                lay.unplaced.append(d)
            elif not drawn_elsewhere:  # hidden here, drawn on another view: nothing to add
                lay.callout(d, named)
            continue
        if clear and d.get("placement") == "inside" and not str(d.get("label") or "").startswith("compartment"):
            placed, lane = lay.place({**d, "placement": "outside"}, text, size, 0, chain_lines.get(chain, []))
            lane = -1
        else:
            placed, lane = lay.place(d, text, size, start, chain_lines.get(chain, []))
        if placed is None and d.get("placement") == "inside":  # too small to carry it: beside it, on a lane
            placed, lane = lay.place({**d, "placement": "outside"}, text, size, 0, chain_lines.get(chain, []))
            lane = -1
        if placed is None and clear:  # its name does not fit beside a short edge: the short name ("Width: 48 cm"), then the value alone
            short = text.split(": ", 1)[-1]
            overall = str(d.get("id") or "").startswith("overall") and d.get("label") in ("width", "height", "depth")
            for alt in ([f"{T[d['label']]}: {short}"] if overall else []) + [short]:
                placed, lane = lay.place(d, alt, size, start, chain_lines.get(chain, []))
                if placed:
                    break
        if placed is None:
            if summarise:
                lay.unplaced.append(d)
            elif not drawn_elsewhere:
                lay.callout(d, named)
            continue
        if shown is not None:
            shown.add(dim_key(d))
        if d.get("placement") == "outside" and lane >= 0:
            chains[chain] = max(chains.get(chain, -1), lane)
            chain_lines.setdefault(chain, []).append(LineString([placed.a, placed.b]))
    return lay


def ladder_groups(dims: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Each side's heights from the floor (seat, armrest, leg) on an elevation, on the side without the overall height."""
    vert = [d for d in dims if d.get("placement") == "outside" and d.get("visible", True) and not _marker(d) and d.get("chain") in ("y:left", "y:right")
            and d.get("a") and d.get("b") and abs(d["a"][0] - d["b"][0]) < 0.05 * abs(d["a"][1] - d["b"][1]) + 0.5]
    if not vert:
        return {}
    floor = max(max(d["a"][1], d["b"][1]) for d in vert)  # image pixels: y down
    # never on the overall height's side: it keeps its lane there
    taken = {d["chain"] for d in vert if str(d.get("id") or "").startswith("overall")}
    groups: dict[str, list[dict[str, Any]]] = {}
    for d in vert:
        if d["chain"] not in taken and abs(max(d["a"][1], d["b"][1]) - floor) <= 0.01 * floor + 2:
            groups.setdefault("l" if d["chain"] == "y:left" else "r", []).append(d)
    if len(groups) == 1:  # the overall height is the ladder's top level (its own lane is rarely wide enough for its name)
        g = next(iter(groups.values()))
        g += [d for d in vert if str(d.get("id") or "").startswith("overall") and abs(max(d["a"][1], d["b"][1]) - floor) <= 0.01 * floor + 2]
    return groups


def _marker(d: dict[str, Any]) -> bool:
    return bool(d.get("marker") or str(d.get("id") or "").startswith("marker:"))


def _essential(d: dict[str, Any]) -> bool:
    """Overall sizes, compartment clearances, seat height and a hanging-rod height. Cutting sizes are not these."""
    i = str(d.get("id") or "")
    lab = str(d.get("label") or "")
    return i.startswith("overall") or lab.startswith("compartment") or lab == "seat_height" or i.endswith(":rod")


def split_assembly_dims(dims: list[dict[str, Any]], keep_parts: bool) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(dimension lines, component-number badges). A simple piece keeps its few part sizes on the assembly.
    Anything else keeps only the essential lines; each manufacturing component becomes one number."""
    essential, rest = [], []
    for d in dims:
        (essential if _essential(d) and not _marker(d) else rest).append(d)
    if keep_parts:
        return essential + [d for d in rest if not _marker(d)], [d for d in rest if _marker(d)]
    badges: dict[str, dict[str, Any]] = {}
    for d in rest:
        ref = d.get("ref")
        if ref and ref not in badges:
            badges[ref] = d
    return essential, list(badges.values())


CONTEXT_VERSION = 15  # captures from this version on draw every cut component in place (frontend WORK_ORDER_VERSION)


class MissingDrawings(ValueError):
    """A capture that should draw each component in place lacks some of those pictures (refs in `args[0]`)."""


def manufacturing_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every permanent physical component the report draws (frontend cutRows). Not hardware, and not soft bedding.
    An assembly or a fused piece is drawn from its envelope, which is not a cutting size. Upholstery is drawn
    with its own width, height, depth and thickness."""
    out = []
    for r in rows:
        kind = r.get("kind")
        if kind == "hardware" or r.get("group") == "fittings":
            continue
        if kind not in ("board", "glass", "leg", "assembly", "decorative", "upholstery"):
            continue
        out.append(r)
    return out


def place_badges(lay: DimLayout, badges: list[dict[str, Any]], image_box: tuple[float, float, float, float], px: tuple[int, int]) -> None:
    """One schedule number (P3) on the component, from the captured edge — not a dimension line."""
    ix, iy, iw, ih = image_box
    s = iw / px[0]
    for d in badges:
        if not d.get("a") or not d.get("b") or not d.get("ref"):
            continue
        d["_a"] = (ix + d["a"][0] * s, iy + ih - d["a"][1] * s)
        d["_b"] = (ix + d["b"][0] * s, iy + ih - d["b"][1] * s)
        n = d.get("n") or [0, -1]
        nl = math.hypot(n[0], n[1]) or 1
        d["_n"] = (n[0] / nl, -n[1] / nl)
        lay.callout(d, str(d["ref"]))


# A side, a back, a divider or a door stands up. A top, a shelf, a plinth or a drawer front lies with its long side across.
_UPRIGHT = re.compile(r"\b(sides?|dividers?|partitions?|backs?|doors?)\b|جانب|فاصل|خلف|ضلف|باب", re.I)


def _upright(row: dict[str, Any]) -> bool:
    if row.get("kind") == "leg" or row.get("group") == "doors":
        return True
    if row.get("group") in ("drawers", "shelves"):
        return False
    return bool(_UPRIGHT.search(f"{row.get('name') or ''} {row.get('name_ar') or ''}"))


def _piece_face(row: dict[str, Any]) -> tuple[float, float, str, str, float | None, str, str]:
    """(across, up, across-key, up-key, third value, third key, third unit)."""
    d = row.get("dims") or {}
    kind = row.get("kind")
    if kind == "board":
        length, width, th = float(d.get("length") or 0), float(d.get("width") or 0), d.get("thickness")
        if _upright(row):
            return width, length, "w", "L", float(th) if th else None, "thk", "mm"
        return length, width, "L", "w", float(th) if th else None, "thk", "mm"
    if kind == "glass":
        th = d.get("thickness")
        return float(d.get("width") or 0), float(d.get("height") or 0), "w", "h", float(th) if th else None, "thk", "mm"
    if kind == "leg":
        cross = d.get("cross_b")
        return float(d.get("cross_a") or 0), float(d.get("length") or 0), "w", "L", float(cross) if cross else None, "d", "cm"
    depth = d.get("depth")
    return float(d.get("width") or 0), float(d.get("height") or 0), "w", "h", float(depth) if depth else None, "d", "cm"


def _grid(n: int) -> tuple[int, int]:
    if n <= 1:
        return 1, 1
    if n == 2:
        return 2, 1
    if n <= 4:
        return 2, 2
    return 3, 2


def _context_grid(n: int) -> tuple[int, int]:
    """Four drawings only when each one still has room. Two side by side, or one, when a piece needs it."""
    if n <= 1:
        return 1, 1
    if n == 2:
        return 2, 1
    return 2, 2


def component_pages(shots: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Pages of component drawings. A `room` of quarter fits four; half fits two; full is one large drawing.
    A drawing that needs more room starts its own page rather than being squeezed in."""
    rank = {"full": 1, "half": 2, "quarter": 4}
    pages: list[list[dict[str, Any]]] = []
    i, n = 0, len(shots)
    while i < n:
        take = rank.get(shots[i].get("room") or "quarter", 4)
        chunk = [shots[i]]
        i += 1
        while i < n and len(chunk) < take:
            if rank.get(shots[i].get("room") or "quarter", 4) < take:
                break
            chunk.append(shots[i])
            i += 1
        pages.append(chunk)
    return pages


def _measure_line(items: list[dict[str, Any]], T: dict[str, str]) -> str:
    """Sizes that could not be drawn as a line, one compact labelled list."""
    parts = []
    for d in items:
        label = {"length": T["L"], "cross": T["cross"], "thickness": T["thk"], "width": T["w"], "height": T["h"], "depth": T["d"]}.get(d.get("label") or "", "")
        if d.get("label") == "thickness" and d.get("unit") != "mm":
            label = f"{T['uph']} {T['thk']}"
        unit = T["mm"] if d.get("unit") == "mm" else T["cm"]
        bit = f"{label} {num(float(d.get('value') or 0))} {unit}".strip()
        if d.get("approximate"):
            bit += f" ({T['envelope']})"
        parts.append(bit)
    return " · ".join(parts)


def _dim_h(c: Canvas, sh: Sheet, x0: float, x1: float, y: float, text: str, lo: float, hi: float) -> None:
    """A horizontal size under its edge. A short edge keeps the text clear of the arrows and inside [lo, hi]."""
    c.setStrokeColor(DIM)
    c.setFillColor(DIM)
    c.setLineWidth(0.9)
    span = abs(x1 - x0)
    c.line(x0, y, x1, y)
    if span >= 16:
        _head(c, (x0, y), (x1, y))
        _head(c, (x1, y), (x0, y))
    sh.log.append(text)
    c.setFont("Sans-Bold", 11)
    out = shaped(text)
    tw = pdfmetrics.stringWidth(out, "Sans-Bold", 11)
    mid = (x0 + x1) / 2
    if tw + 2 < hi - lo:
        mid = min(max(mid, lo + tw / 2 + 1), hi - tw / 2 - 1)
    c.drawCentredString(mid, y - 14, out)


def _dim_v(c: Canvas, sh: Sheet, x: float, y0: float, y1: float, text: str, lo: float, hi: float) -> None:
    """A vertical size beside its edge, reading upward. A short edge shifts the text so it stays inside the card."""
    c.setStrokeColor(DIM)
    c.setFillColor(DIM)
    c.setLineWidth(0.9)
    c.line(x, y0, x, y1)
    if abs(y1 - y0) >= 16:
        _head(c, (x, y0), (x, y1))
        _head(c, (x, y1), (x, y0))
    sh.log.append(text)
    c.setFont("Sans-Bold", 11)
    out = shaped(text)
    tw = pdfmetrics.stringWidth(out, "Sans-Bold", 11)
    cy = (y0 + y1) / 2
    if abs(y1 - y0) < tw + 4:
        cy = min(max(y0 + tw / 2 + 2, lo + tw / 2 + 1), hi - tw / 2 - 1)
    c.saveState()
    c.translate(x + 14, cy)
    c.rotate(90)
    c.setFillColor(DIM)
    c.setFont("Sans-Bold", 11)
    c.drawCentredString(0, 0, out)
    c.restoreState()


def _head(c: Canvas, tip: tuple[float, float], toward: tuple[float, float]) -> None:
    ang = math.atan2(tip[1] - toward[1], tip[0] - toward[0])
    length = 3.4
    p = c.beginPath()
    p.moveTo(*tip)
    p.lineTo(tip[0] - length * math.cos(ang - 0.4), tip[1] - length * math.sin(ang - 0.4))
    p.lineTo(tip[0] - length * math.cos(ang + 0.4), tip[1] - length * math.sin(ang + 0.4))
    p.close()
    c.drawPath(p, stroke=0, fill=1)


def draw_piece_card(c: Canvas, sh: Sheet, box: tuple[float, float, float, float], row: dict[str, Any], lang: Lang, T: dict[str, str], mat_name: str, estimated: bool) -> None:
    """One component: its number, name, quantity, material, and an orthographic face with sizes parallel to the edges."""
    x, y, w, h = box
    c.setStrokeColor(LINE)
    c.setFillColor(WHITE)
    c.setLineWidth(0.7)
    c.roundRect(x, y, w, h, 4, stroke=1, fill=1)
    region = (x, y, w, h)
    name = shop_name(row, lang)
    qty = T["qty_n"].format(n=int(row.get("quantity") or 1))
    ref = str(row.get("ref") or "")
    ref_w = sh.text(region, 8, y + h - 16, ref, 12, bold=True, color=GOLD_REF)
    qw = pdfmetrics.stringWidth(shaped(qty), "Sans-Bold", 9)
    sh.text(region, w - 8 - qw, y + h - 16, qty, 9, bold=True, color=NAVY)
    sh.text(region, 8 + ref_w + 6, y + h - 16, name, 9.5, bold=True, width=max(20, w - ref_w - qw - 28))
    line_y = y + h - 30
    if mat_name:
        sh.text(region, 8, line_y, mat_name, 7.4, color=MUTED, width=w - 16)
        line_y -= 11
    if estimated:
        sh.text(region, 8, line_y, T["est_size"], 8, bold=True, color=GOLD_REF)
        line_y -= 12
    across, up, ak, uk, third, tk, unit = _piece_face(row)
    if across <= 0 or up <= 0:
        return
    top = line_y - 6
    bottom = y + 32
    right_g, left_g = 46.0, 10.0
    if third and unit == "mm":
        left_g = 96.0
    elif third:
        left_g = 72.0
    avail_w, avail_h = w - left_g - right_g, top - bottom
    if avail_w < 24 or avail_h < 24:
        return
    scale = min(avail_w / across, avail_h / up)
    rw, rh = across * scale, up * scale
    ox = x + left_g + (avail_w - rw) / 2
    oy = bottom + (avail_h - rh) / 2
    c.setStrokeColor(NAVY)
    c.setFillColor(HexColor("#F4F7FB"))
    c.setLineWidth(1.15)
    c.rect(ox, oy, rw, rh, stroke=1, fill=1)
    cm = T["cm"]
    _dim_h(c, sh, ox, ox + rw, oy - 9, f"{T[ak]} {num(across)} {cm}", x + 4, x + w - 8)
    _dim_v(c, sh, ox + rw + 10, oy, oy + rh, f"{T[uk]} {num(up)} {cm}", bottom, top)
    if third is None:
        return
    unit_word = T["mm"] if unit == "mm" else cm
    caption = f"{T[tk]} {num(third)} {unit_word}" + (f" · {T['enlarged']}" if unit == "mm" else "")
    sh.log.append(caption)
    c.setFont("Sans-Bold", 8)
    shown = shaped(caption)
    tw = pdfmetrics.stringWidth(shown, "Sans-Bold", 8)
    if unit == "mm":
        bw, bh = 12.0, min(max(rh * 0.45, 28.0), 52.0)
        bx, by = ox - 22, oy
        c.setFillColor(HexColor("#E7EEF6"))
        c.setStrokeColor(NAVY)
        c.setLineWidth(0.8)
        c.rect(bx, by, bw, bh, stroke=1, fill=1)
        c.setFillColor(DIM)
        c.setFont("Sans-Bold", 8)
        # one line, beside the edge it measures, so it cannot collide with itself
        if bx - tw - 3 >= x + 3:
            c.drawRightString(bx - 3, by + bh / 2 - 3, shown)
        else:
            c.drawString(x + 4, min(by + bh + 3, top - 11), shown)
    else:
        c.setFillColor(DIM)
        c.drawRightString(min(ox - 6, x + w - 8), oy + min(rh, 36) / 2, shown)


def _card_head(c: Canvas, sh: Sheet, box: tuple[float, float, float, float], row: dict[str, Any], lang: Lang, T: dict[str, str], mat_name: str, estimated: bool) -> float:
    """The card's name block. Returns the y under it, where the drawing starts."""
    x, y, w, h = box
    c.setStrokeColor(LINE)
    c.setFillColor(WHITE)
    c.setLineWidth(0.7)
    c.roundRect(x, y, w, h, 4, stroke=1, fill=1)
    region = (x, y, w, h)
    ref = str(row.get("ref") or "")
    name = shop_name(row, lang)
    qty = T["qty_n"].format(n=int(row.get("quantity") or 1))
    ref_w = sh.text(region, 8, y + h - 15, ref, 11, bold=True, color=GOLD_REF)
    qw = pdfmetrics.stringWidth(shaped(qty), "Sans-Bold", 8.5)
    sh.text(region, w - 8 - qw, y + h - 15, qty, 8.5, bold=True, color=NAVY)
    sh.text(region, 8 + ref_w + 5, y + h - 15, name, 9, bold=True, width=max(20, w - ref_w - qw - 26))
    line_y = y + h - 28
    ew = pdfmetrics.stringWidth(shaped(T["est_size"]), "Sans-Bold", 8) if estimated else 0
    if estimated:
        sh.text(region, w - 8 - ew, line_y, T["est_size"], 8, bold=True, color=GOLD_REF)
    if mat_name:
        sh.text(region, 8, line_y, mat_name, 7.6, color=MUTED, width=w - 28 - ew)
    return line_y - 6 if (mat_name or estimated) else line_y + 8


WOOD_MAPS = Path(__file__).resolve().parent.parent / "assets" / "woods"  # the site's built-in maps (frontend public/woods), small
BUILT_IN_MAP = re.compile(r"/woods/([a-z0-9_-]+)\.(?:jpg|png|webp)")


@lru_cache(maxsize=None)
def _wood_map(name: str) -> bytes | None:
    path = WOOD_MAPS / f"{name}.jpg"
    return path.read_bytes() if re.fullmatch(r"[a-z0-9_-]+", name) and path.is_file() else None


def swatch_image(g: dict[str, Any], textures: dict[str, bytes]) -> bytes | None:
    """The material's own picture: the customer's texture, a built-in wood map, or the map of the wood or finish
    they chose. None for a paint, an uploaded texture that could not be read, or a material without a map."""
    url = g.get("texture") or ""
    if url:
        found = BUILT_IN_MAP.fullmatch(url)
        return textures.get(url) or (_wood_map(found.group(1)) if found else None)
    return _wood_map(g["wood"]) if g.get("wood") else None


def draw_swatch(c: Canvas, g: dict[str, Any], textures: dict[str, bytes], x: float, y: float, size: float) -> None:
    tex = swatch_image(g, textures)
    glass = g.get("cls") in ("mirror", "glass") or g.get("kind") in ("glass", "mirror")
    if tex:
        c.drawImage(ImageReader(io.BytesIO(tex)), x, y, size, size)
    elif g.get("color") or glass:
        c.setFillColor(HexColor(g.get("color") or "#EEF1F4"))
        c.rect(x, y, size, size, stroke=0, fill=1)
        if glass:
            c.setStrokeColor(WHITE)
            c.setLineWidth(1.4)
            c.line(x + 4, y + size - 3, x + size * 0.55, y + 3)
    else:
        return  # no colour and no picture: no empty hatched swatch
    c.setStrokeColor(LINE)
    c.setLineWidth(0.5)
    c.rect(x, y, size, size, stroke=1, fill=0)


PANEL_W, SWATCH, PANEL_PAD = 156.0, 28.0, 6.0
P_NAME, P_NAME_LH, P_FACT, P_FACT_LH, P_GAP = 8.6, 10.6, 7.6, 9.6, 8.0
HEX_END = re.compile(r"^(.*?)\s*(#[0-9A-F]{6})$")


def _thickness(g: dict[str, Any], row: dict[str, Any], T: dict[str, str]) -> str | None:
    """The chosen material's thickness, else the piece's own as drawn; both when they differ."""
    drawn = (row.get("dims") or {}).get("thickness") if row.get("kind") in ("board", "glass") else None
    chosen = g.get("thickness_mm")
    if chosen:
        far = drawn is not None and abs(float(chosen) - float(drawn)) >= 1
        return f"{num(float(chosen))} {T['mm']}" + (f" · {T['m_drawn'].format(mm=num(float(drawn)))}" if far else "")
    return f"{num(float(drawn))} {T['mm']}" if drawn else None


def _panel_blocks(groups: list[dict[str, Any]], row: dict[str, Any], T: dict[str, str], room: float) -> tuple[list[dict[str, Any]], float, int]:
    """Each material of the piece as lines that fit the panel; as many as fit `room` (the rest counted)."""
    text_w = PANEL_W - 2 * PANEL_PAD - SWATCH - 5
    blocks, used = [], PANEL_PAD * 2
    for n, g in enumerate(groups):
        facts = list(g.get("facts") or [])
        thick = _thickness(g, row, T)
        if thick:
            facts.insert(min(len(facts), 2 if facts and facts[0][0] == T["m_material"] and len(facts) > 1 and facts[1][0] == T["m_board"] else 1), (T["m_thick"], thick))
        title = g.get("title") or g.get("name") or ""
        name = wrap(title, "Sans-Bold", P_NAME, text_w - 22, 2)
        facts = [f for f in facts if f[1] != title]  # the title already says it
        lines = []
        for label, value in facts:
            lw = pdfmetrics.stringWidth(shaped(f"{label}:"), "Sans", P_FACT) + 3
            lines.append((f"{label}:", lw, wrap(value, "Sans-Bold", P_FACT, max(30.0, text_w - lw), 2)))
        tag = T["est_photo"] if g.get("source") == "model" else None
        height = max(SWATCH, P_NAME_LH * len(name) + P_FACT_LH * (sum(len(v) for _, _, v in lines) + bool(tag)))
        more = len(groups) - n - 1
        if blocks and used + P_GAP + height + (P_FACT_LH if more else 0) > room:
            return blocks, used + P_FACT_LH, len(groups) - n
        used += (P_GAP if blocks else 0) + height
        blocks.append({"g": g, "name": name, "lines": lines, "tag": tag, "h": height})
    return blocks, used, 0


def draw_material_panel(c: Canvas, sh: Sheet, panel: tuple[float, float, float, float], blocks: list[dict[str, Any]], hidden: int, textures: dict[str, bytes], T: dict[str, str]) -> None:
    x, y, w, h = panel
    c.setFillColor(HexColor("#F8FAFC"))
    c.setStrokeColor(LINE)
    c.setLineWidth(0.5)
    c.roundRect(x, y, w, h, 3, stroke=1, fill=1)
    inner = (x + PANEL_PAD, y, w - 2 * PANEL_PAD, h)
    top = y + h - PANEL_PAD
    for k, b in enumerate(blocks):
        if k:
            c.setStrokeColor(LINE)
            c.line(x + PANEL_PAD, top - P_GAP / 2 + 0.5, x + w - PANEL_PAD, top - P_GAP / 2 + 0.5)
            top -= P_GAP
        g = b["g"]
        draw_swatch(c, g, textures, sh.xbox(inner, 0, SWATCH), top - SWATCH, SWATCH)
        tx = SWATCH + 5
        yy = top  # each line takes its height; the text sits on its lower part
        for n, line in enumerate(b["name"]):
            yy -= P_NAME_LH
            off = 0
            if n == 0:
                off = sh.text(inner, tx, yy + 2.4, g["ref"], P_NAME, bold=True, color=GOLD_REF) + 4
            sh.text(inner, tx + off, yy + 2.4, line, P_NAME, bold=True, color=NAVY, width=inner[2] - tx - off)
        for label, lw, values in b["lines"]:
            for n, value in enumerate(values):
                yy -= P_FACT_LH
                if n == 0:
                    sh.text(inner, tx, yy + 2.2, label, P_FACT, color=MUTED)
                # a colour code drawn on its own: "#" would move to the far end inside Arabic text
                word, code = (HEX_END.match(value).groups() if HEX_END.match(value) else (value, ""))
                ww = sh.text(inner, tx + lw, yy + 2.2, word, P_FACT, bold=True, color=INNER, width=inner[2] - tx - lw) if word else -4
                if code:
                    sh.text(inner, tx + lw + ww + 4, yy + 2.2, code, P_FACT, color=INNER)
        if b["tag"]:
            yy -= P_FACT_LH
            sh.text(inner, tx, yy + 2.2, b["tag"], P_FACT, bold=True, color=GOLD_REF, width=inner[2] - tx)
        top -= b["h"]
    if hidden:
        sh.text(inner, 0, top - P_FACT_LH, T["m_more"].format(n=hidden), P_FACT, color=MUTED)


def _ink(image: bytes) -> tuple[int, int, int, int] | None:
    """Where the drawing has ink, in image pixels (left, top, right, bottom)."""
    return Image.open(io.BytesIO(image)).convert("L").point(lambda v: 255 if v < 247 else 0).getbbox()


def _place_panel(area: tuple[float, float, float, float], ib: tuple[float, float, float, float], px: tuple[int, int], image: bytes, height: float,
                 rtl: bool) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float], tuple[float, float, float, float], bool]:
    """(the material panel, the drawing's own region, the image box, whether the panel lies inside that region).
    The drawing keeps its scale: beside it when the card's whitespace allows (the picture slides over, its blank
    margin clipped), else in a corner clear of the model, else over the start-top corner."""
    ax, ay, aw, ah = area
    s = ib[2] / px[0]
    bb = _ink(image) or (0, 0, px[0], px[1])
    cx0, cx1 = ib[0] + bb[0] * s, ib[0] + bb[2] * s
    cy0, cy1 = ib[1] + ib[3] - bb[3] * s, ib[1] + ib[3] - bb[1] * s
    room = 34.0  # the dimension lanes beside the model
    side = PANEL_W + 2 * PANEL_PAD
    py = ay + ah - PANEL_PAD - height
    if (cx1 - cx0) + 2 * room <= aw - side:
        panel = (ax + aw - PANEL_PAD - PANEL_W if rtl else ax + PANEL_PAD, py, PANEL_W, height)
        region = (ax, ay, aw - side, ah) if rtl else (ax + side, ay, aw - side, ah)
        dx = region[0] + region[2] / 2 - (cx0 + cx1) / 2
        return panel, region, (ib[0] + dx, ib[1], ib[2], ib[3]), False
    grown = rect(cx0 - room, cy0 - room, cx1 + room, cy1 + room)
    start, end = (ax + aw - PANEL_PAD - PANEL_W, ax + PANEL_PAD) if rtl else (ax + PANEL_PAD, ax + aw - PANEL_PAD - PANEL_W)
    for x0, y0 in ((start, py), (start, ay + PANEL_PAD), (end, py), (end, ay + PANEL_PAD)):
        if not rect(x0, y0, x0 + PANEL_W, y0 + height).intersects(grown):
            return (x0, y0, PANEL_W, height), area, ib, True
    return (start, py, PANEL_W, height), area, ib, True


def _component_ready(comp: dict[str, Any], images: dict[str, bytes]) -> bool:
    """A card is drawable when every picture it names is here. An older card names one picture on itself."""
    views = [v for v in (comp.get("views") or []) if isinstance(v, dict) and v.get("url")]
    if views:
        return all(images.get(v["url"]) for v in views)
    return bool(images.get(comp.get("url") or ""))


def _fit_ink(region: tuple[float, float, float, float], px: tuple[int, int], image: bytes, top_room: float) -> tuple[float, float, float, float]:
    """Scale a context picture so the furniture, not the blank margin, fills the pane."""
    x, y, w, h = region
    h -= top_room
    bb = _ink(image) or (0, 0, px[0], px[1])
    bw, bh = max(bb[2] - bb[0], 1), max(bb[3] - bb[1], 1)
    s = min(w / bw, h / bh) * 0.96
    ink_w, ink_h = bw * s, bh * s
    ink_x, ink_y = x + (w - ink_w) / 2, y + (h - ink_h) / 2
    return ink_x - bb[0] * s, ink_y - (px[1] - bb[3]) * s, px[0] * s, px[1] * s


def _id_marker(c: Canvas, region: tuple[float, float, float, float], image_box: tuple[float, float, float, float], px: tuple[int, int], mark: Any, ref: str) -> None:
    """A short leader from the component's ID to the orange piece."""
    if not isinstance(mark, (list, tuple)) or len(mark) != 2:
        return
    s = image_box[2] / px[0]
    mx = image_box[0] + float(mark[0]) * s
    my = image_box[1] + image_box[3] - float(mark[1]) * s
    rx, ry, rw, rh = region
    if mx < rx - 2 or mx > rx + rw + 2 or my < ry - 2 or my > ry + rh + 2:
        return
    left = mx - rx < rw / 2
    bx = min(max(mx + (18 if left else -18), rx + 14), rx + rw - 14)
    by = min(max(my + 14, ry + 12), ry + rh - 12)
    c.setStrokeColor(ORANGE)
    c.setFillColor(ORANGE)
    c.setLineWidth(1.15)
    c.line(bx, by, mx, my)
    c.circle(mx, my, 2.5, stroke=0, fill=1)
    label = str(ref)
    tw = pdfmetrics.stringWidth(label, "Sans-Bold", 7)
    bw, bh = tw + 8, 11
    c.setFillColor(NAVY)
    c.roundRect(bx - bw / 2, by - 3, bw, bh, 2, stroke=0, fill=1)
    c.setFillColor(WHITE)
    c.setFont("Sans-Bold", 7)
    c.drawCentredString(bx, by, label)


def _image_top(region: tuple[float, float, float, float], px: tuple[int, int], top_room: float) -> tuple[float, float, float, float]:
    """The picture under its caption, as large as the region allows, not floating in the middle of it."""
    x, y, w, h = region
    h -= top_room
    s = min(w / px[0], h / px[1])
    iw, ih = px[0] * s, px[1] * s
    return x + (w - iw) / 2, y + (h - ih), iw, ih


def _paint_fitted(c: Canvas, sh: Sheet, region: tuple[float, float, float, float], image_box: tuple[float, float, float, float], image: bytes, caption: str) -> None:
    c.saveState()
    clip = c.beginPath()
    clip.rect(*region)
    c.clipPath(clip, stroke=0, fill=0)
    c.drawImage(ImageReader(io.BytesIO(image)), image_box[0], image_box[1], image_box[2], image_box[3], mask="auto")
    c.restoreState()
    sh.log.append(caption)
    c.setFillColor(MUTED)
    c.setFont("Sans-Bold", 7.5)
    c.drawCentredString(region[0] + region[2] / 2, region[1] + region[3] - 10, shaped(caption))


def _draw_paired_card(c: Canvas, sh: Sheet, box: tuple[float, float, float, float], shot: dict[str, Any], images: dict[str, bytes], row: dict[str, Any], here: list[dict[str, Any]], estimated: bool, T: dict[str, str], rtl: bool, textures: dict[str, bytes], cards: list[dict[str, Any]]) -> None:
    """Where the piece sits, beside the piece itself (about 45% / 55%). A closer view stacks under the whole
    piece of furniture. A section stacks under the isolated drawing so that drawing stays wide."""
    line_y = _card_head(c, sh, box, row, "ar" if rtl else "en", T, "", estimated)
    if not estimated:
        line_y -= 14
    views = [v for v in (shot.get("views") or []) if isinstance(v, dict)]
    context = next((v for v in views if v.get("role") == "context" and images.get(v.get("url") or "")), None)
    made = sorted((v for v in views if v.get("role") in ("isolated", "section") and images.get(v.get("url") or "")), key=lambda v: 0 if v.get("role") == "isolated" else 1)
    x, y, w, _h = box
    pending = [d for v in made for d in (v.get("summary") or [])]
    reserve = 15 if pending else 0
    area = (x + 2, y + 2 + reserve, w - 4, line_y - y - 2 - reserve)
    gap = 6.0 if context else 0.0
    share = area[2] * 0.45 if context else 0.0
    make_w = area[2] - share - gap
    context_box = (sh.xbox(area, 0, share), area[1], share, area[3])
    make = (sh.xbox(area, share + gap, make_w), area[1], make_w, area[3])
    closer = next((v for v in views if v.get("role") == "detail" and images.get(v.get("url") or "")), None)
    drawn: list[dict[str, Any]] = []

    def paint_where(view: dict[str, Any], region: tuple[float, float, float, float], caption: str) -> None:
        img = images[view["url"]]
        px = (int(view.get("width") or 1), int(view.get("height") or 1))
        ib = _fit_ink(region, px, img, 12)
        _paint_fitted(c, sh, region, ib, img, caption)
        _id_marker(c, region, ib, px, view.get("mark"), str(row.get("ref") or ""))
        drawn.append({"role": view.get("role"), "image": ib, "region": region})

    if context and closer:
        split = 4.0
        top_h = (context_box[3] - split) * 0.58
        low_h = context_box[3] - split - top_h
        paint_where(context, (context_box[0], context_box[1] + low_h + split, context_box[2], top_h), T["where"])
        paint_where(closer, (context_box[0], context_box[1], context_box[2], low_h), T["detail_view"])
    elif context:
        paint_where(context, context_box, T["where"])
    if not made:
        cards.append({"ref": row.get("ref"), "box": box, "image": drawn[0]["image"] if drawn else (0, 0, 0, 0), "panel": None, "materials": [], "hidden": 0, "placed": [], "callouts": [], "views": drawn})
        return
    if len(made) == 1:
        slots = [(made[0], make, T["the_piece"])]
    else:
        split = 4.0
        main_h = (make[3] - split) * 0.64
        sec_h = make[3] - split - main_h
        slots = [
            (made[0], (make[0], make[1] + sec_h + split, make[2], main_h), T["the_piece"]),
            (made[1], (make[0], make[1], make[2], sec_h), T["section_view"]),
        ]
    iso, iso_region, iso_caption = slots[0]
    iso_img = images[iso["url"]]
    px = (int(iso.get("width") or 1), int(iso.get("height") or 1))
    ib0 = _image_top(iso_region, px, 12)
    blocks, used, hidden = _panel_blocks(here, row, T, iso_region[3] - 2 * PANEL_PAD)
    panel, region, ib, inside = _place_panel(iso_region, ib0, px, iso_img, used, rtl) if blocks else (None, iso_region, ib0, False)
    _paint_fitted(c, sh, iso_region, ib, iso_img, iso_caption)
    keep = [rect(panel[0], panel[1], panel[0] + panel[2], panel[1] + panel[3]).buffer(3)] if panel and inside else []
    if context:
        keep.append(rect(context_box[0], context_box[1], context_box[0] + context_box[2], context_box[1] + context_box[3]))
    lay = layout_view([dict(d) for d in iso.get("dims") or []], (region[0] - 1, region[1] - 1, region[2] + 2, region[3] + 1), ib, px, iso_img, T, keep or None, text_pt=12, roomy=True, summarise=True)
    draw_dims(c, lay, rtl)
    placed, callouts, unplaced = list(lay.placed), list(lay.callouts), list(lay.unplaced)
    drawn.append({"role": iso.get("role") or "isolated", "image": ib, "region": iso_region})
    for view, region2, caption in slots[1:]:
        img = images.get(view.get("url") or "")
        if not img:
            continue
        px2 = (int(view.get("width") or 1), int(view.get("height") or 1))
        ib2 = _image_top(region2, px2, 12)
        _paint_fitted(c, sh, region2, ib2, img, caption)
        lay2 = layout_view([dict(d) for d in view.get("dims") or []], (region2[0] - 1, region2[1] - 1, region2[2] + 2, region2[3] + 1), ib2, px2, img, T, keep or None, text_pt=11, roomy=True, summarise=True)
        draw_dims(c, lay2, rtl)
        placed.extend(lay2.placed)
        callouts.extend(lay2.callouts)
        unplaced.extend(lay2.unplaced)
        drawn.append({"role": view.get("role") or "section", "image": ib2, "region": region2})
    extra = [d for d in unplaced if not any(s.get("label") == d.get("label") and s.get("value") == d.get("value") for s in pending)]
    measure = _measure_line(pending + extra, T)
    if measure:
        sh.text((x, y, w, 14), 4, y + 4, measure, 7.2, color=MUTED, width=w - 8)
    if panel:
        draw_material_panel(c, sh, panel, blocks, hidden, textures, T)
    cards.append({"ref": row.get("ref"), "box": box, "image": ib, "panel": panel, "materials": [b["g"]["ref"] for b in blocks], "hidden": hidden, "placed": placed, "callouts": callouts, "views": drawn})


def draw_context_pages(c: Canvas, sh: Sheet, shots: list[dict[str, Any]], images: dict[str, bytes], schedule: list[dict[str, Any]], lang: Lang, T: dict[str, str], mat_of: dict[str, str], mats: list[dict[str, Any]], title: str, ref: str, total: int, rtl: bool,
                       textures: dict[str, bytes] | None = None, report: dict[str, Any] | None = None, first: int = 1) -> None:
    """Each piece framed on itself, its materials beside it. Four a page only when they stay readable."""
    by_ref = {r.get("ref"): r for r in schedule}
    estimated_mats = {m["ref"] for m in mats if m.get("source") == "model"}
    cards = report.setdefault("cards", []) if report is not None else []
    pages = component_pages(shots)
    for i, chunk in enumerate(pages):
        page_no = first + i + 1
        hy = PH - MARGIN - 22
        c.setFillColor(AMBER)
        c.rect(MARGIN, PH - MARGIN - 1.4, PW - 2 * MARGIN, 1.4, stroke=0, fill=1)
        head = (MARGIN, hy, PW - 2 * MARGIN, 20)
        sh.text(head, 0, hy + 4, T["pieces"], 12, bold=True, color=NAVY)
        sh.text(head, 130, hy + 5, f"{ref} · {title}", 8, color=MUTED, width=PW - 2 * MARGIN - 210)
        gen = f"{page_no} / {total}"
        gw = pdfmetrics.stringWidth(gen, "Sans-Bold", 9)
        sh.text(head, PW - 2 * MARGIN - gw, hy + 4, gen, 9, bold=True, color=NAVY)
        cols, rows = _context_grid(len(chunk))
        gap = 8.0
        top = hy - 6
        bottom = MARGIN + 16
        left, right = MARGIN, PW - MARGIN
        cw = (right - left - gap * (cols - 1)) / cols
        ch = (top - bottom - gap * (rows - 1)) / rows
        for n, shot in enumerate(chunk):
            row = by_ref.get(shot.get("ref")) or {"ref": shot.get("ref"), "name": shot.get("ref"), "quantity": 1}
            col, r = n % cols, n // cols
            box = (left + col * (cw + gap), top - (r + 1) * ch - r * gap, cw, ch)
            # every material the piece is made of (several when its parts differ), in M order
            here = [m for m in mats if row.get("ref") in m["refs"]] or [m for m in mats if m["ref"] == mat_of.get(shot.get("ref") or "")]
            dims = [dict(d) for d in shot.get("dims") or []]
            estimated = bool(row.get("verify")) or any(m["ref"] in estimated_mats for m in here)
            # the materials are in the panel: the name line keeps its place (the drawing its size)
            if shot.get("views"):
                _draw_paired_card(c, sh, box, shot, images, row, here, estimated, T, rtl, textures or {}, cards)
                continue
            line_y = _card_head(c, sh, box, row, lang, T, "", estimated)
            if not estimated:
                line_y -= 14
            img = images.get(shot.get("url") or "")
            if not img:
                continue
            x, y, w, h = box
            px = (int(shot.get("width") or 1), int(shot.get("height") or 1))
            pending = list(shot.get("summary") or [])
            reserve = 15 if pending else 0
            area = (x + 2, y + 2 + reserve, w - 4, line_y - y - 2 - reserve)
            ib = _image_box(area, px, 0)
            blocks, used, hidden = _panel_blocks(here, row, T, area[3] - 2 * PANEL_PAD)
            panel, region, ib, inside = _place_panel(area, ib, px, img, used, rtl) if blocks else (None, area, ib, False)
            c.saveState()
            clip = c.beginPath()
            clip.rect(*area)
            c.clipPath(clip, stroke=0, fill=0)
            c.drawImage(ImageReader(io.BytesIO(img)), ib[0], ib[1], ib[2], ib[3], mask="auto")
            c.restoreState()
            keep_out = [rect(panel[0], panel[1], panel[0] + panel[2], panel[1] + panel[3]).buffer(3)] if panel and inside else None
            lay = layout_view(dims, (region[0] - 1, region[1] - 1, region[2] + 2, region[3] + 1), ib, px, img, T, keep_out, text_pt=12, roomy=True, summarise=True)
            draw_dims(c, lay, rtl)
            extra = [d for d in lay.unplaced if not any(s.get("label") == d.get("label") and s.get("value") == d.get("value") for s in pending)]
            measure = _measure_line(pending + extra, T)
            if measure:
                sh.text((x, y, w, 14), 4, y + 4, measure, 7.2, color=MUTED, width=w - 8)
            if panel:
                draw_material_panel(c, sh, panel, blocks, hidden, textures or {}, T)
            cards.append({"ref": row.get("ref"), "box": box, "image": ib, "panel": panel, "materials": [b["g"]["ref"] for b in blocks], "hidden": hidden,
                          "placed": lay.placed, "callouts": lay.callouts})
        foot = (MARGIN, MARGIN, PW - 2 * MARGIN, 14)
        sh.text(foot, 0, MARGIN + 2, T["piece_foot"], 7.2, color=MUTED, width=PW - 2 * MARGIN - 70)
        c.showPage()


def draw_piece_pages(c: Canvas, sh: Sheet, pieces: list[dict[str, Any]], lang: Lang, T: dict[str, str], mat_of: dict[str, str], mats: list[dict[str, Any]], title: str, ref: str, total: int, first: int = 1) -> None:
    """Further landscape pages, 4–6 component drawings each (fewer on a short last page, drawn larger)."""
    names = {m["ref"]: m for m in mats}
    estimated_mats = {m["ref"] for m in mats if m.get("source") == "model"}
    per = 6
    pages = math.ceil(len(pieces) / per)
    for i in range(pages):
        chunk = pieces[i * per:(i + 1) * per]
        page_no = first + i + 1
        hx, hy = MARGIN, PH - MARGIN - 22
        c.setFillColor(AMBER)
        c.rect(MARGIN, PH - MARGIN - 1.4, PW - 2 * MARGIN, 1.4, stroke=0, fill=1)
        head = (MARGIN, hy, PW - 2 * MARGIN, 20)
        sh.text(head, 0, hy + 4, T["pieces"], 12, bold=True, color=NAVY)
        sh.text(head, 130, hy + 5, f"{ref} · {title}", 8, color=MUTED, width=PW - 2 * MARGIN - 210)
        gen = f"{page_no} / {total}"
        gw = pdfmetrics.stringWidth(gen, "Sans-Bold", 9)
        sh.text(head, PW - 2 * MARGIN - gw, hy + 4, gen, 9, bold=True, color=NAVY)
        cols, rows = _grid(len(chunk))
        gap = 8.0
        top = hy - 6
        bottom = MARGIN + 18
        left, right = MARGIN, PW - MARGIN
        cw = (right - left - gap * (cols - 1)) / cols
        ch = (top - bottom - gap * (rows - 1)) / rows
        for n, row in enumerate(chunk):
            col, r = n % cols, n // cols
            box = (left + col * (cw + gap), top - (r + 1) * ch - r * gap, cw, ch)
            mat_ref = mat_of.get(row.get("ref") or "")
            mat = names.get(mat_ref or "")
            mat_name = f"{mat_ref} · {mat['name']}" if mat else (mat_ref or "")
            draw_piece_card(c, sh, box, row, lang, T, mat_name, bool(row.get("verify")) or (mat_ref in estimated_mats if mat_ref else False))
        foot = (MARGIN, MARGIN, PW - 2 * MARGIN, 14)
        sh.text(foot, 0, MARGIN + 2, T["piece_foot"], 7.2, color=MUTED, width=PW - 2 * MARGIN - 70)
        c.showPage()


PZ = {
    "ar": {"title": "النص المخصّص والإضاءة", "text": "النص", "part": "المكوّن", "style": "النوع", "font": "الخط", "layout": "الاتجاه",
           "height": "ارتفاع الحرف", "depth": "العمق", "color": "اللون", "light": "الإضاءة", "horizontal": "أفقي", "vertical": "عمودي",
           "carved": "منحوت", "raised": "بارز", "incised": "محفور",
           "visual": "معاينة فقط: الحفر لم يُنفَّذ على ملف 3D، يحدّده الصانع", "geometry": "الحفر منفَّذ على ملف 3D",
           "size_col": "مقاس النص", "place": "الموضع (من اليسار × من الأسفل)", "finish": "الخشب", "wood": "سُمك الخشب",
           "lighting": "الإضاءة المطلوبة", "on": "تشغيل", "lamp": "مصباح الحروف", "letter": "الحرف", "name": "الاسم", "size": "المقاس",
           "body": "جسم المصباح", "decorations": "الأشكال المفرغة", "parts": "المكوّنات",
           "electrics": "الدائرة الكهربائية ومصدر الطاقة وطريقة التنفيذ يؤكدها الصانع.", "exact": "النص كما كتبه العميل حرفيًا:",
           "replaces": "يحل محل الكتابة الأصلية للقطعة (يُصنع في مكانها)",
           "neon": "كتابة بأنبوب نيون، بدل الكتابة الأصلية للقطعة"},
    "en": {"title": "Personalised text and lighting", "text": "Text", "part": "Part", "style": "Kind", "font": "Font", "layout": "Layout",
           "height": "Letter height", "depth": "Depth", "color": "Colour", "light": "Light", "horizontal": "Horizontal", "vertical": "Vertical",
           "carved": "Carved", "raised": "Raised", "incised": "Incised",
           "visual": "Preview only: not cut in the 3D file; the maker decides how", "geometry": "Cut in the 3D file",
           "size_col": "Text size", "place": "Position (from left × from bottom)", "finish": "Wood", "wood": "Wood thickness",
           "lighting": "Requested light", "on": "On", "lamp": "Letter lamp", "letter": "Letter", "name": "Name", "size": "Size",
           "body": "Body", "decorations": "Cut-out shapes", "parts": "Components",
           "electrics": "The wiring, power supply and how it is made are confirmed by the maker.", "exact": "The text exactly as the customer wrote it:",
           "replaces": "Replaces the part's original lettering (made in its place)",
           "neon": "Neon tube lettering, in place of the part's original lettering"},
}


def draw_personalisation_page(c: Canvas, sh: Sheet, p: dict[str, Any], lang: Lang, title: str, ref: str, page_no: int, total: int) -> None:
    """One page for the personalised text (exact, with its font, layout, sizes, colour, light and placement), the
    requested light and a letter lamp's settings. Engraving says whether it was cut in the 3D file or only previewed."""
    P = PZ[lang]
    hy = PH - MARGIN - 22
    c.setFillColor(AMBER)
    c.rect(MARGIN, PH - MARGIN - 1.4, PW - 2 * MARGIN, 1.4, stroke=0, fill=1)
    head = (MARGIN, hy, PW - 2 * MARGIN, 20)
    sh.text(head, 0, hy + 4, P["title"], 12, bold=True, color=NAVY)
    sh.text(head, 200, hy + 5, f"{ref} · {title}", 8, color=MUTED, width=PW - 2 * MARGIN - 290)
    gen = f"{page_no} / {total}"
    sh.text(head, PW - 2 * MARGIN - pdfmetrics.stringWidth(gen, "Sans-Bold", 9), hy + 4, gen, 9, bold=True, color=NAVY)
    box = (MARGIN, MARGIN + 20, PW - 2 * MARGIN, hy - MARGIN - 30)
    y = hy - 22
    texts = p.get("texts") or []
    if texts:
        sh.text(box, 0, y, P["exact"], 9, bold=True, color=NAVY)
        y -= 18
        cols = [("text", 0.17), ("part", 0.1), ("style", 0.07), ("font", 0.1), ("layout", 0.1), ("height", 0.07), ("size_col", 0.09), ("depth", 0.06), ("place", 0.12), ("finish", 0.12)]
        x = 0.0
        for key, w in cols:
            sh.text(box, x * box[2], y, P[key], 7.6, bold=True, color=MUTED, width=w * box[2] - 6)
            x += w
        for t in texts:
            y -= 17
            if y < box[1] + 80:
                break
            fmt = lambda v: "—" if v is None else f"{v:g}"  # noqa: E731
            values = {
                "text": t["text"], "part": t.get("part", ""), "style": P.get(t["style"], t["style"]), "font": t.get("font") or "",
                "layout": P.get(t.get("orientation", "horizontal"), ""), "height": f"{fmt(t.get('letter_height_mm'))} mm",
                "size_col": f"{fmt(t.get('width_mm'))} × {fmt(t.get('height_mm'))} mm" if t.get("width_mm") else "—",
                "depth": f"{fmt(t.get('depth_mm'))} mm",
                "place": f"{fmt(t.get('from_left_mm'))} × {fmt(t.get('from_bottom_mm'))} mm" if t.get("from_left_mm") is not None else "—",
                "finish": " · ".join(x for x in (t.get("finish") or "", t.get("color") or "") if x),
            }
            x = 0.0
            for key, w in cols:
                sh.text(box, x * box[2], y, str(values[key]), 10 if key == "text" else 8, bold=key == "text", color=NAVY, width=w * box[2] - 6)
                x += w
            notes = []
            if t.get("style") == "incised" and t.get("incision"):
                notes.append(P[t["incision"]])
            if t.get("replaces_part"):
                notes.append(P["neon"] if t.get("geometry") == "neon" else P["replaces"])
            if t.get("thickness_mm"):
                notes.append(f"{P['wood']}: {t['thickness_mm']:g} mm")
            if t.get("rotation"):
                notes.append(f"{round(t['rotation'])}°")
            if notes:
                y -= 11
                sh.text(box, 0.17 * box[2], y, " · ".join(notes), 7, color=MUTED, width=box[2] * 0.8)
        y -= 26
    light = p.get("lighting")
    if light:
        sh.text(box, 0, y, P["lighting"], 9, bold=True, color=NAVY)
        y -= 14
        kelvin = f" · {light['kelvin']} K" if light.get("kelvin") else ""
        sh.text(box, 0, y, f"{light.get('color')}{kelvin} · {round(float(light.get('intensity', 0)) * 100)}%", 8.5, color=NAVY, width=box[2] * 0.6)
        y -= 24
    lamp = p.get("lamp")
    if lamp:
        sh.text(box, 0, y, P["lamp"], 9, bold=True, color=NAVY)
        rows = [
            (P["letter"], lamp.get("letter", "")), (P["name"], lamp.get("name", "") or "—"),
            (P["size"], " × ".join(f"{round(float(lamp[k]) * 100, 1)}" for k in ("width", "height", "depth")) + " cm"),
            (P["body"], f"{lamp.get('body_material', '')} · {lamp.get('body_color', '')}"),
            (P["decorations"], ", ".join(lamp.get("decorations") or []) or "—"),
            (P["parts"], "Front panel · Back panel · Diffuser · LED light"),
        ]
        for k, v in rows:
            y -= 14
            sh.text(box, 0, y, k, 8, color=MUTED, width=box[2] * 0.18)
            sh.text(box, box[2] * 0.2, y, str(v), 9 if k in (P["letter"], P["name"]) else 8, bold=k in (P["letter"], P["name"]), color=NAVY, width=box[2] * 0.6)
        y -= 20
    if p.get("electrics_confirmed_by_vendor"):
        sh.text(box, 0, max(y, box[1] + 10), P["electrics"], 8.5, bold=True, color=AMBER, width=box[2])
    c.showPage()


# ---------------------------------------------------------------- page planning


def regions(complexity: str, n_views: int) -> dict[str, Any]:
    """The page's regions (x, y, w, h in pt, y up). No component table: the drawings take that space. A narrow
    sidebar holds the appearance, materials, shop notes and the link to the full specification."""
    x0, y0, w, h = MARGIN, MARGIN, PW - 2 * MARGIN, PH - 2 * MARGIN
    header, footer, gap = 72.0, 11.0, 4.0
    main_y = y0 + footer + gap
    main_h = h - header - footer - gap
    aside_w = 0.195 * w
    draw_w = w - aside_w - gap
    views: list[tuple[float, float, float, float]] = []
    if n_views <= 1:
        views = [(x0, main_y, draw_w, main_h)]
    elif n_views >= 4:
        # a perspective with the component numbers, beside the front elevation over the side and top ones
        a = draw_w * 0.5 - 2
        half = (main_h - 4) / 2
        rw = draw_w - a - 4
        views = [(x0, main_y, a, main_h), (x0 + a + 4, main_y + half + 4, rw, half), (x0 + a + 4, main_y, (rw - 4) / 2, half),
                 (x0 + a + 4 + (rw - 4) / 2 + 4, main_y, (rw - 4) / 2, half)]
    elif n_views >= 3 and complexity != "complex":
        # A third view only when the capture asked for one (a part the two main views cannot show).
        a = draw_w * 0.62 - 3
        half = (main_h - 4) / 2
        views = [(x0, main_y, a, main_h), (x0 + a + 4, main_y + half + 4, draw_w - a - 4, half), (x0 + a + 4, main_y, draw_w - a - 4, half)]
    else:
        first = 0.5 if complexity == "complex" else 0.62
        a = draw_w * first - 3
        views = [(x0, main_y, a, main_h), (x0 + a + 4, main_y, draw_w - a - 4, main_h)]
    aside = (x0 + draw_w + gap, main_y, aside_w, main_h)
    return {"header": (x0, PH - MARGIN - header, w, header), "views": views, "aside": aside, "footer": (x0, y0, w, footer)}


# ---- a room's piece page (A4 layout printed on A3 by A3Canvas): views arranged by their shapes, a readable table

A3_SCALE = math.sqrt(2)  # A3 is A4 × √2: the A4 layout printed on A3, every text and line 1.41× larger
ROOM_DIM_PT = 12.0  # 17 pt on the A3 page
ROOM_FIRST, ROOM_LANE = 16.0, 21.0  # a room page's lanes for its larger sizes
ROOM_ARROW = 7.5
ROOM_EXT = HexColor("#3D4C63")  # extension lines dark enough to follow on paper
TITLE_ROOM = 18.0  # a view's title line
MAIN_SHARE = 0.62  # the perspective (component numbers) at this share of its row's height: the elevations get the room
CARD_DIM_PT = 11.4  # a component card's sizes: 16 pt on the A3 page
CARD_MIN_H = 104.0


class A3Canvas(Canvas):
    """A3 landscape pages drawn from the A4 layout at √2."""

    def __init__(self, out: Any, **kw: Any):
        super().__init__(out, pagesize=landscape(A3), **kw)
        self._scaled()

    def _scaled(self) -> None:
        self.scale(A3_SCALE, A3_SCALE)
        self._blank = list(self._code)

    def showPage(self) -> None:
        super().showPage()
        self._scaled()

    def save(self) -> None:
        if self._code == self._blank:  # the page after the last one: only its scale, nothing drawn
            self._code = []
        super().save()


def crop_view(v: dict[str, Any], image: bytes | None, pad: int = 6) -> tuple[dict[str, Any], bytes | None]:
    """A view cut to the drawing and its measured points (its sizes and hardware boxes moved with it): the page
    then sets each side's margin for the sizes that go there."""
    box = _ink(image) if image else None
    if not box:
        return v, image
    im = Image.open(io.BytesIO(image))
    pts = [p for d in v.get("dims") or [] for p in (d.get("a"), d.get("b")) if p]
    x0 = max(0, int(min([box[0]] + [p[0] for p in pts])) - pad)
    y0 = max(0, int(min([box[1]] + [p[1] for p in pts])) - pad)
    x1 = min(im.width, int(max([box[2]] + [p[0] for p in pts])) + pad + 1)
    y1 = min(im.height, int(max([box[3]] + [p[1] for p in pts])) + pad + 1)
    out = io.BytesIO()
    im.crop((x0, y0, x1, y1)).save(out, "PNG")
    moved = lambda p: [p[0] - x0, p[1] - y0] if p else p  # noqa: E731
    dims = [{**d, "a": moved(d.get("a")), "b": moved(d.get("b"))} for d in v.get("dims") or []]
    blocks = [[b0 - x0, b1 - y0, b2 - x0, b3 - y0] for b0, b1, b2, b3 in v.get("blocks") or []]
    parts = [{**q, "box": [q["box"][0] - x0, q["box"][1] - y0, q["box"][2] - x0, q["box"][3] - y0]} for q in v.get("parts") or []]
    return {**v, "width": x1 - x0, "height": y1 - y0, "dims": dims, "blocks": blocks, "parts": parts}, out.getvalue()


_SIDE = {"x:bottom": "b", "x:top": "t", "y:left": "l", "y:right": "r"}


def reserve(v: dict[str, Any], T: dict[str, str]) -> dict[str, float]:
    """Each side's margin (pt) for the sizes laid on it: one lane per size, the width of its level names where the
    heights from the floor are drawn as levels, a little air where there is nothing; a view with component numbers
    keeps room for them all round."""
    count = {"l": 0, "r": 0, "t": 0, "b": 0}
    loose = 0
    levels = ladder_groups(v.get("dims") or [])
    on_ladder = {id(d) for g in levels.values() for d in g}
    for d in v.get("dims") or []:
        if _marker(d) or not d.get("visible", True) or id(d) in on_ladder:
            continue
        side = _SIDE.get(d.get("chain") or "")
        if side and d.get("placement") == "outside":
            count[side] += 1
        elif not str(d.get("label") or "").startswith("compartment"):
            loose += 1
    marks = any(_marker(d) or d.get("ref") for d in v.get("dims") or [])
    lane = lambda k: ROOM_FIRST + ROOM_LANE * k + 2 if k else 0.0  # noqa: E731
    out = {k: max(lane(n), 22.0 if marks else 8.0) for k, n in count.items()}
    if loose:  # sizes of parts inside the outline step out on whichever side is nearest
        for k in out:
            out[k] = max(out[k], lane(1))
    for k, g in levels.items():
        out[k] += 18 + max(pdfmetrics.stringWidth(shaped(named_dim(d, T)), "Sans-Bold", ROOM_DIM_PT) for d in g)
    return out


def arrange(views: list[tuple[dict[str, Any], dict[str, float]]], area: tuple[float, float, float, float], gap: float = 4.0) -> list[tuple[float, float, float, float]]:
    """The views' regions in `area`: in rows of at most two, each view as wide as its drawing at the row's height plus
    its margins; the perspective (`main`) at MAIN_SHARE; the arrangement that draws the front and side largest."""
    x0, y0, W, H = area
    rank = {"front": 0, "closed": 0, "side": 1, "open": 1, "interior": 2, "top": 3, "main": 4}
    order = sorted(range(len(views)), key=lambda i: rank.get(views[i][0].get("key") or "", 3))
    n = len(order)
    if not n:
        return []

    def ar(i: int) -> float:
        v = views[i][0]
        return max(0.2, float(v.get("width") or 1) / float(v.get("height") or 1))

    def share(i: int) -> float:
        return MAIN_SHARE if views[i][0].get("key") == "main" and n > 1 else 1.0

    def weight(i: int) -> float:  # a view with more sizes to carry gets more of the page
        if share(i) < 1:
            return 0.35
        key = {"front": 3.0, "closed": 3.0, "side": 2.0, "open": 2.0}.get(views[i][0].get("key") or "", 1.0)
        return key * (0.6 + 0.2 * sum(1 for d in views[i][0].get("dims") or [] if d.get("visible", True) and not _marker(d)))

    best = None
    for cuts in range(1 << max(0, n - 1)):
        rows, row = [], [order[0]] if order else []
        for k in range(1, n):
            if cuts >> (k - 1) & 1:
                rows.append(row)
                row = []
            row.append(order[k])
        rows.append(row)
        if max(len(r) for r in rows) > 2:  # never more than two drawings side by side
            continue
        hs, ms = [], []
        for r in rows:
            side = sum(views[i][1]["l"] + views[i][1]["r"] for i in r) + gap * (len(r) - 1)
            hs.append(max(1.0, (W - side) / sum(share(i) * ar(i) for i in r)))
            ms.append(max(views[i][1]["t"] + views[i][1]["b"] + TITLE_ROOM for i in r))
        k = min(1.0, (H - gap * (len(rows) - 1) - sum(ms)) / sum(hs))
        if k <= 0:
            continue
        score = sum((share(i) * k * h) ** 2 * ar(i) * weight(i) for r, h in zip(rows, hs) for i in r)
        if best is None or score > best[0]:
            best = (score, rows, [h * k for h in hs], ms)
    if best is None:
        return [area] * len(views)
    _, rows, hs, ms = best
    spare = (H - gap * (len(rows) - 1) - sum(h + m for h, m in zip(hs, ms))) / len(rows)
    out: dict[int, tuple[float, float, float, float]] = {}
    top = y0 + H
    for r, h, m in zip(rows, hs, ms):
        rh = h + m + spare
        widths = [share(i) * h * ar(i) + views[i][1]["l"] + views[i][1]["r"] for i in r]
        extra = (W - gap * (len(r) - 1) - sum(widths)) / len(r)
        x = x0
        for i, w in zip(r, widths):
            out[i] = (x, top - rh, w + extra, rh)
            x += w + extra + gap
        top -= rh + gap
    return [out[i] for i in range(len(views))]


ROLE_ORDER = ["leg", "frame", "armrest", "tabletop", "backrest", "seat", "headboard", "footboard", "side_rail", "apron", "cushion", "slats",
              "top", "rail", "shelf", "door", "drawer"]


def _dims_key(d: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(sorted((k, round(float(v), 1)) for k, v in d.items() if isinstance(v, (int, float))))


def component_groups(schedule: list[dict[str, Any]], mats: list[dict[str, Any]], mat_of: dict[str, str], lang: Lang, T: dict[str, str], family: str) -> list[dict[str, Any]]:
    """The manufacturing components a room page draws, genuinely identical ones together (same name, sizes, material
    and certainty: their quantities added), the structural ones first (legs, frames, armrests, tabletops…)."""
    names = {m["ref"]: m for m in mats}
    out: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in manufacturing_rows(schedule):
        mref = mat_of.get(row.get("ref") or "")
        mat = f"{mref} {names[mref]['name']}" if mref in names else T["tbc"]
        est = bool(row.get("verify") or row.get("envelope"))
        name = shop_name(row, lang, family)
        key = (name, _dims_key(row.get("dims") or {}), mat, est)
        if key in out:
            out[key]["qty"] += int(row.get("quantity") or 1)
            out[key]["refs"].append(str(row.get("ref") or ""))
        else:
            out[key] = {"row": row, "refs": [str(row.get("ref") or "")], "name": name, "qty": int(row.get("quantity") or 1), "mat": mat, "est": est,
                        "size": size_text({**row, "kind": None, "envelope": False} if row.get("kind") == "upholstery" else {**row, "envelope": False}, T, (names.get(mref or "") or {}).get("thickness_mm"))}
    rank = {r: i for i, r in enumerate(ROLE_ORDER)}
    return sorted(out.values(), key=lambda g: rank.get(g["row"].get("role") or "", len(ROLE_ORDER)))


def component_pictures(views: list[tuple[dict[str, Any], bytes | None]], refs: list[str]) -> dict[str, dict[str, Any]]:
    """Each component's enlarged picture: cut from the elevation that shows it largest (with air around it), where
    it sits in that picture (px) and its size across and up (cm)."""
    best: dict[str, tuple[float, dict[str, Any], bytes]] = {}
    for v, image in views:
        if not image or v.get("camera") != "ortho":
            continue
        for q in v.get("parts") or []:
            x0, y0, x1, y1 = q["box"]
            area = (x1 - x0) * (y1 - y0)
            if q["ref"] in refs and area > 4 and area > best.get(q["ref"], (0.0,))[0]:
                best[q["ref"]] = (area, q, image)
    out = {}
    for ref, (_, q, image) in best.items():
        im = Image.open(io.BytesIO(image))
        x0, y0, x1, y1 = q["box"]
        pad = 0.18 * max(x1 - x0, y1 - y0) + 6
        cx0, cy0 = max(0, int(x0 - pad)), max(0, int(y0 - pad))
        cx1, cy1 = min(im.width, int(x1 + pad) + 1), min(im.height, int(y1 + pad) + 1)
        buf = io.BytesIO()
        im.crop((cx0, cy0, cx1, cy1)).save(buf, "PNG")
        out[ref] = {"image": buf.getvalue(), "px": (cx1 - cx0, cy1 - cy0), "box": (x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0), "size": tuple(q["size"])}
    return out


def _card_line(c: Canvas, a: tuple[float, float], b: tuple[float, float], colour: Any) -> None:
    c.setStrokeColor(colour)
    c.setFillColor(colour)
    c.setLineWidth(1.4)
    c.line(*a, *b)
    arrow(c, a, b, 6.0)
    arrow(c, b, a, 6.0)


def draw_card(c: Canvas, sh: "Sheet", box: tuple[float, float, float, float], g: dict[str, Any], pic: dict[str, Any] | None, T: dict[str, str]) -> dict[str, Any]:
    """One component enlarged: its number, name and quantity; its picture (cut from the elevation, or its face drawn
    to scale from its sizes) with its width and height on it; its sizes, material and whether they are estimates.
    Returns where its parts were drawn (for checks)."""
    x, y, w, h = box
    c.setStrokeColor(LINE)
    c.setLineWidth(0.7)
    c.roundRect(x, y, w, h, 4, stroke=1, fill=0)
    refs = ", ".join(g["refs"])
    qty = f"×{g['qty']}"
    qw = pdfmetrics.stringWidth(qty, "Sans-Bold", 11) + 10
    rw = sh.text(box, 7, y + h - 15, refs, 10.5, bold=True, color=GOLD_REF, width=w * 0.4)
    room_ = w - rw - qw - 22  # a long name a little smaller before it is cut
    nsize = max(7.5, min(10.0, 10.0 * room_ / (pdfmetrics.stringWidth(shaped(g["name"]), "Sans-Bold", 10) or 1)))
    sh.text(box, 7 + rw + 6, y + h - 15, g["name"], nsize, bold=True, color=NAVY, width=room_)
    qx = sh.xbox(box, w - qw - 6, qw)
    c.setFillColor(AMBER)
    c.roundRect(qx, y + h - 19, qw, 15, 3, stroke=0, fill=1)
    c.setFillColor(NAVY)
    c.setFont("Sans-Bold", 11)
    c.drawCentredString(qx + qw / 2, y + h - 15, qty)
    sh.log.append(qty)
    # an estimate: ≈ and gold on its size line (the footer says what ≈ means)
    size_line = ("≈ " if g["est"] else "") + g["size"]
    lines = [(t, 8.2, GOLD_REF if g["est"] else NAVY, False) for t in wrap(size_line, "Sans", 8.2, w - 14, 2)] + [(g["mat"], 8.0, AMBER if g["mat"] == T["tbc"] else MUTED, False)]
    ty = y + 6 + 9 * (len(lines) - 1)
    for text, size, colour, bold in lines:
        sh.text(box, 7, ty, text, size, bold=bold, color=colour, width=w - 14)
        ty -= 9
    out: dict[str, Any] = {"box": box, "texts": [t for t, *_ in lines]}
    # the picture between the name and the sizes, with room for its two sizes below it and beside it
    top, bottom = y + h - 24, y + 4 + 9 * len(lines)
    across, up = pic["size"] if pic else _piece_face(g["row"])[:2]
    if not across or not up:
        return out
    sign = "≈" if g["est"] else ""
    across_text, up_text = f"{sign}{num(float(across))} {T['cm']}", f"{sign}{num(float(up))} {T['cm']}"
    side_w = pdfmetrics.stringWidth(shaped(up_text), "Sans-Bold", CARD_DIM_PT) + 22
    area = (x + 8, bottom + CARD_DIM_PT + 14, w - 16 - side_w, top - bottom - CARD_DIM_PT - 16)
    if area[2] < 20 or area[3] < 20:
        return out
    if pic:
        pw, ph = pic["px"]
        s_ = min(area[2] / pw, area[3] / ph)
        ox, oy = area[0] + (area[2] - pw * s_) / 2, area[1] + (area[3] - ph * s_) / 2
        c.drawImage(ImageReader(io.BytesIO(pic["image"])), ox, oy, pw * s_, ph * s_, mask="auto")
        bx0, by0, bx1, by1 = pic["box"]
        r = (ox + bx0 * s_, oy + (ph - by1) * s_, ox + bx1 * s_, oy + (ph - by0) * s_)
    else:  # no picture of it: its face from its sizes, to scale
        s_ = min(area[2] / float(across), area[3] / float(up))
        rw_, rh_ = float(across) * s_, float(up) * s_
        r = (area[0] + (area[2] - rw_) / 2, area[1] + (area[3] - rh_) / 2, area[0] + (area[2] + rw_) / 2, area[1] + (area[3] + rh_) / 2)
        c.setStrokeColor(NAVY)
        c.setFillColor(HexColor("#E9EEF5"))
        c.setLineWidth(1.4)
        c.rect(r[0], r[1], r[2] - r[0], r[3] - r[1], stroke=1, fill=1)
    colour = GOLD_REF if g["est"] else DIM
    ly, lx = r[1] - 9, r[2] + 9
    c.setStrokeColor(ROOM_EXT)
    c.setLineWidth(0.8)
    for e in (((r[0], r[1] - 2), (r[0], ly - 3)), ((r[2], r[1] - 2), (r[2], ly - 3)), ((r[2] + 2, r[1]), (lx + 3, r[1])), ((r[2] + 2, r[3]), (lx + 3, r[3]))):
        c.line(*e[0], *e[1])
    _card_line(c, (r[0], ly), (r[2], ly), colour)
    _card_line(c, (lx, r[1]), (lx, r[3]), colour)
    c.setFont("Sans-Bold", CARD_DIM_PT)
    c.setFillColor(colour)
    c.drawCentredString((r[0] + r[2]) / 2, ly - CARD_DIM_PT - 1, shaped(across_text))
    c.drawString(lx + 5, (r[1] + r[3]) / 2 - CARD_DIM_PT * 0.36, shaped(up_text))
    sh.log.extend([across_text, up_text])
    out.update(part=r, across=across_text, up=up_text)
    return out


def room_regions(views: list[tuple[dict[str, Any], bytes | None]], T: dict[str, str]) -> dict[str, Any]:
    """A room's piece page: the header; the drawings (front and side first, at most two side by side) across most of
    the page; a column of enlarged components, the materials, the customer's words and the code."""
    x0, y0, w, h = MARGIN, MARGIN, PW - 2 * MARGIN, PH - 2 * MARGIN
    header, footer, gap = 72.0, 11.0, 4.0
    body_y = y0 + footer + gap
    body_h = h - header - footer - gap * 2
    side_w = 0.3 * w
    draw_w = w - side_w - gap
    # each size on the first view that carries it (front, side, top): the others keep their drawing's room
    rank = {"front": 0, "closed": 0, "side": 1, "open": 1, "interior": 2, "top": 3, "main": 4}
    seen: set[str] = set()
    trimmed_views: dict[int, dict[str, Any]] = {}
    for i in sorted(range(len(views)), key=lambda i: rank.get(views[i][0].get("key") or "", 3)):
        v = views[i][0]
        dims = []
        for d in v.get("dims") or []:
            if not _marker(d) and (_essential(d) or d.get("what")):
                if dim_key(d) in seen:
                    continue
                seen.add(dim_key(d))
            dims.append(d)
        trimmed_views[i] = {**v, "dims": dims}
    views = [(trimmed_views[i], img) for i, (_, img) in enumerate(views)]
    # ponytail: a top view left with no size of its own (all on the front and side) gives its room to the elevations
    keys = {v.get("key") for v, _ in views}
    if {"front", "side"} <= keys:
        views = [(v, img) for v, img in views if v.get("key") != "top" or any(not _marker(d) for d in v.get("dims") or [])]
    margins = [reserve(v, T) for v, _ in views]
    boxes = arrange([(v, m) for (v, _), m in zip(views, margins)], (x0, body_y, draw_w, body_h))
    return {"header": (x0, PH - MARGIN - header, w, header), "views": boxes, "margins": margins, "side": (x0 + draw_w + gap, body_y, side_w, body_h),
            "footer": (x0, y0, w, footer), "room_views": views}


def draw_piece_body(c: Canvas, sh: "Sheet", R: dict[str, Any], P: dict[str, Any], lang: Lang, T: dict[str, str], rtl: bool, textures: dict[str, bytes],
                    page_url: str | None, note: str, report: dict[str, Any]) -> None:
    """A room page's drawings and its component column. On the drawings: the overall sizes and the family's own
    (seat, armrest, backrest, leg, tabletop); every component a number tied to it; its own sizes on its card."""
    views = R["room_views"]
    markers = any(_marker(d) for v, _ in views for d in v.get("dims") or [])
    numbered: set[str] = set()
    shown: set[str] = set()
    for i, (region, (v, img)) in enumerate(zip(R["views"], views)):
        x, y, w, h = region
        c.setStrokeColor(LINE)
        c.setLineWidth(0.6)
        c.roundRect(x, y, w, h, 4, stroke=1, fill=0)
        title = v["title"][lang] if isinstance(v.get("title"), dict) else str(v.get("title") or "")
        sh.text(region, 8, y + h - 14, title, 10, bold=True, color=NAVY, width=w - 16)
        tbw = min(w - 8, pdfmetrics.stringWidth(shaped(title), "Sans-Bold", 10) + 10)
        blocks = [rect(x + w - tbw - 4 if rtl else x + 4, y + h - 18, x + w - 4 if rtl else x + 4 + tbw, y + h - 3)]
        px = (int(v.get("width") or 1), int(v.get("height") or 1))
        m = R["margins"][i]
        ib = _image_box((x + m["l"], y + m["b"], w - m["l"] - m["r"], h - m["b"] - m["t"]), px, TITLE_ROOM)
        s_ = ib[2] / px[0]
        for bx0, by0, bx1, by1 in v.get("blocks") or []:
            blocks.append(rect(ib[0] + bx0 * s_, ib[1] + ib[3] - by1 * s_, ib[0] + bx1 * s_, ib[1] + ib[3] - by0 * s_).buffer(0.8))
        if img:
            c.drawImage(ImageReader(io.BytesIO(img)), ib[0], ib[1], ib[2], ib[3], mask="auto")
        dims = [dict(d) for d in v.get("dims") or []]
        keep = [d for d in dims if not _marker(d) and (_essential(d) or d.get("what"))]
        badges = []
        for d in dims:  # one number per component: its marker, or (an older capture) the first of its sizes
            ref = d.get("ref")
            if ref and ref not in numbered and (_marker(d) or (not markers and d not in keep)):
                numbered.add(ref)
                badges.append(d)
        lay = layout_view(keep, (x, y, w, h - TITLE_ROOM + 2), ib, px, img, T, blocks, shown, text_pt=ROOM_DIM_PT, clear=True)
        place_badges(lay, badges, ib, px)
        draw_dims(c, lay, rtl, strong=True)
        report["views"].append({"key": v.get("key"), "region": region, "image": ib, "placed": lay.placed, "callouts": lay.callouts, "blocks": blocks[1:],
                                "on_drawing": [p.text for p in lay.placed if not p.inside and lay.sil.hits(p.label.buffer(-0.5))], "panel": lay.panel})

    # ---- the column: enlarged components, then the materials, the customer's words and the code
    sx, sy, sw, sh_ = R["side"]
    side = R["side"]
    mats = P["mats"]
    shown_mats = mats[:4]
    tw_ = sw - (54 if page_url else 0)  # the materials and the customer's words beside the code
    note_lines = wrap(note, "Sans", 8, tw_, 3) if note else []
    foot_h = max(14 + 18 * len(shown_mats) + (10 if len(mats) > 4 else 0) + ((24 + 10 * len(note_lines)) if note_lines else 0) + (16 if page_url else 0), 50 if page_url else 0)
    cards_h = sh_ - foot_h - 6
    groups = P["groups"]
    cols = 1 if len(groups) <= 3 else 2
    per_col = max(1, int(cards_h // CARD_MIN_H))
    cap = per_col * cols
    shown_g = groups if len(groups) <= cap else groups[: cap - 1]
    rest = groups[len(shown_g):]
    rows_n = max(1, math.ceil(len(shown_g) / cols))
    card_h = min(176.0, (cards_h - (14 if rest else 0) - 4 * (rows_n - 1)) / rows_n)
    card_w = (sw - 4 * (cols - 1)) / cols
    pics = P["pictures"]
    report["cards"] = []
    for k, g in enumerate(shown_g):
        r_, col = divmod(k, cols)
        cx = sx + (card_w + 4) * ((cols - 1 - col) if rtl else col)
        cy = sy + sh_ - (r_ + 1) * card_h - r_ * 4
        drawn = draw_card(c, sh, (cx, cy, card_w, card_h), g, pics.get(g["refs"][0]), T)
        report["cards"].append({**drawn, "refs": g["refs"], "qty": g["qty"], "est": g["est"], "picture": g["refs"][0] in pics})
    if rest:
        refs = ", ".join(r for g in rest for r in g["refs"])
        sh.text(side, 0, sy + sh_ - rows_n * card_h - (rows_n - 1) * 4 - 12, T["more_parts"].format(refs=refs), 8, color=MUTED, width=sw)
    report["more_refs"] = [r for g in rest for r in g["refs"]]
    yy = sy + foot_h - 12
    sh.text(side, 0, yy, T["materials"], 9, bold=True, color=NAVY, width=sw)
    for g_ in shown_mats:
        yy -= 18
        draw_swatch(c, g_, textures, sh.xbox(side, 0, 14), yy - 5, 14)
        sh.text(side, 20, yy + 2, f"{g_['ref']} {g_['name']}", 8.6, bold=True, color=NAVY, width=tw_ - 22)
        if g_.get("detail"):
            sh.text(side, 20, yy - 6, g_["detail"], 6.8, color=MUTED, width=tw_ - 22)
    if len(mats) > 4:
        yy -= 10
        sh.text(side, 20, yy, T["m_more"].format(n=len(mats) - 4), 7.4, color=MUTED, width=tw_ - 22)
    report["materials_drawn"] = [g_["ref"] for g_ in shown_mats]
    if note_lines:
        yy -= 24
        sh.text(side, 0, yy, T["requirements"], 9, bold=True, color=NAVY, width=tw_)
        for line in note_lines:
            yy -= 10
            sh.text(side, 0, yy, line, 8, color=NAVY, width=tw_)
    if page_url:
        qr(c, page_url, sx if rtl else sx + sw - 44, sy, 44)
        sh.text(side, 0, sy + 3, T["scan"], 7.4, color=MUTED, width=tw_)


# ---------------------------------------------------------------- materials (resolved, grouped, every one listed)

CLASS = {  # the model's own material analysis (estimated from its photo): a category, never a board or a thickness
    "painted_wood": ("طلاء على خشب", "Painted wood"), "wood_veneer": ("قشرة خشب", "Wood veneer"), "solid_wood": ("خشب طبيعي", "Solid wood"),
    "laminate": ("فورمايكا / HPL", "Laminate / HPL"), "melamine": ("ميلامين", "Melamine"), "mirror": ("مرآة", "Mirror"), "glass": ("زجاج", "Glass"),
    "metal": ("معدن", "Metal"), "fabric": ("قماش تنجيد", "Upholstery fabric"), "leather": ("جلد", "Leather"),
}
FINISH = {"matte": ("مطفي", "matte"), "satin": ("نصف لامع", "satin"), "gloss": ("لامع", "gloss")}
SAME_COLOUR = 5.5  # ΔE (CIE76) linking estimated finishes of one kind into one material (lighting varies a sample;
# a door row 2–5 apart is one paint, a plinth 6.7+ darker is its own)


def _sheen(edit: dict[str, Any]) -> str | None:
    """The sheen a paint was put on with: the edit's roughness (as frontend/lib/designs/viewParts.ts reads it)."""
    r = edit.get("roughness")
    return None if r is None else "gloss" if r < 0.3 else "satin" if r < 0.6 else "matte"


def _lab(hexcolor: str) -> tuple[float, float, float]:
    h = hexcolor.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
    x = (0.4124 * lin[0] + 0.3576 * lin[1] + 0.1805 * lin[2]) / 0.95047
    y = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    z = (0.0193 * lin[0] + 0.1192 * lin[1] + 0.9505 * lin[2]) / 1.08883
    f = [t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116 for t in (x, y, z)]
    return 116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])


def _hex(value: Any) -> str | None:
    v = str(value or "").strip()
    v = v if v.startswith("#") else f"#{v}"
    return v.upper() if re.fullmatch(r"#[0-9A-Fa-f]{6}", v) else None


def colour_name(hexcolor: str | None, lang: Lang) -> str:
    """A plain colour word for a known colour code (the code itself is printed beside it)."""
    if not hexcolor:
        return ""
    lum, a, b = _lab(hexcolor)
    chroma = math.hypot(a, b)
    ar = lang == "ar"
    if chroma < 9:
        names = [(90, "أبيض", "white"), (72, "رمادي فاتح", "light grey"), (50, "رمادي", "grey"), (28, "رمادي غامق", "dark grey"), (-1, "أسود", "black")]
        return next(n[1] if ar else n[2] for n in names if lum > n[0])
    hue = math.degrees(math.atan2(b, a)) % 360
    if 40 <= hue < 100 and lum < 55:
        base = ("بني", "brown")
    elif 40 <= hue < 100:
        base = ("بيج", "beige")
    else:
        base = next(n for n in [(40, "أحمر", "red"), (100, "أصفر", "yellow"), (200, "أخضر", "green"), (290, "أزرق", "blue"), (361, "بنفسجي", "purple")] if hue < n[0])[1:]
    tone = ("فاتح", "light") if lum > 72 else ("غامق", "dark") if lum < 35 else None
    if ar:
        return f"{base[0]} {tone[0]}" if tone else base[0]
    return f"{tone[1]} {base[1]}" if tone else base[1]


def materials_of(design: dict[str, Any], schedule: list[dict[str, Any]], parts_color: dict[str, str | None], lang: Lang,
                 model: dict[str, dict[str, Any]] | None = None) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Every material the order needs, M1…, each with the components using it. Resolved in order: the customer's
    own choice on the part (the board, its thickness, the surface on it, the paint), then the model's own material
    record (its category and finish, estimated from its photo: marked so), then only the colour the drawing shows.
    One material per distinct specification: the same choice on several parts is one; estimated finishes of one
    kind whose colours are within SAME_COLOUR (lighting, not a different paint) are one. Nothing is invented: what
    is not known is said to be unspecified."""
    T = L[lang]
    ar = lang == "ar"
    chosen = {m.get("part_id"): m for m in design.get("materials") or [] if m.get("part_id")}
    model = model or {}
    groups: list[dict[str, Any]] = []
    of_row: dict[str, str] = {}

    def group_for(pid: str) -> dict[str, Any]:
        edit = chosen.get(pid) or {}
        m = edit.get("material") or {}
        if m.get("kind"):
            paint = m.get("paint") or {}
            key = repr((m.get("kind"), m.get("name"), m.get("wood_type"), m.get("thickness_mm"), (m.get("finish") or {}).get("name"), m.get("color_name"), edit.get("color"), edit.get("mapUrl"),
                        paint.get("name"), paint.get("color"), _sheen(edit) if paint or m["kind"] == "paint" else None))
            g = next((x for x in groups if x["key"] == key), None)
            if not g:
                g = {"key": key, "source": "chosen", "material": m, "kind": m["kind"], "sheen": _sheen(edit), "color": _hex(edit.get("color")), "texture": edit.get("mapUrl"), "refs": []}
                groups.append(g)
            return g
        rec = model.get(pid) or {}
        anchor = model.get(rec.get("group") or "") or {}  # the record says it is the same finish as that part
        cls = rec.get("class") if rec.get("class") in CLASS else None
        finish = rec.get("finish") if rec.get("finish") in FINISH else anchor.get("finish") if anchor.get("finish") in FINISH else None
        color = _hex(edit.get("color")) or _hex(anchor.get("color")) or _hex(rec.get("color")) or _hex(parts_color.get(pid))
        # A picture pasted on the part, with no wood or fabric chosen: that picture is the finish.
        picture = edit.get("mapUrl") if isinstance(edit.get("mapUrl"), str) and edit.get("mapUrl") else None
        for g in groups:  # linked to any member of a group of the same kind and finish: one material
            if g.get("texture") != picture:
                continue
            if g["source"] in ("model", "unknown") and g.get("cls") == cls and g.get("finish") == finish and (
                    (color and any(math.dist(_lab(color), _lab(x)) <= SAME_COLOUR for x in g["colors"])) or (not color and not g["colors"])):
                if color and color not in g["colors"]:
                    g["colors"].append(color)
                return g
        g = {"key": repr((cls, finish, color, picture)), "source": "model" if cls else "unknown", "cls": cls, "finish": finish, "color": color, "colors": [color] if color else [], "texture": picture, "refs": []}
        groups.append(g)
        return g

    for row in schedule:
        if row.get("kind") == "hardware":
            continue
        for pid in row.get("ids") or []:
            g = group_for(pid)
            if row["ref"] not in g["refs"]:
                g["refs"].append(row["ref"])
            of_row.setdefault(row["ref"], g["key"])
    out = [g for g in groups if g["refs"]]
    coded = lambda h: f"{colour_name(h, lang)} {h}" if h else ""  # noqa: E731
    named = lambda name, h: f"{name} {h}".strip() if name else coded(h)  # the customer's own colour word, else ours  # noqa: E731
    for i, g in enumerate(out):
        g["ref"] = f"M{i + 1}"
        # a textured finish (wood, fabric) is its texture: its base colour (white under the texture) is never named
        swatch = coded(g["color"]) if g.get("color") and not g.get("texture") else ""
        # `facts`: what the component cards print beside each drawing, one labelled line each (board, thickness,
        # surface, paint, colour, sheen); `wood`: the built-in wood map of a visible, unpainted wood or finish.
        facts: list[tuple[str, str]] = []
        g["wood"] = None
        if g["source"] == "chosen":
            m, kind = g["material"], g["kind"]
            paint = m.get("paint") if kind == "wood" else (m if kind == "paint" else None)
            paint = paint or {}
            paint_hex = _hex(paint.get("color")) or (g["color"] if paint else None)
            paint_text = " · ".join(x for x in (paint.get("name"), paint.get("color_name")) if x)
            if kind == "wood":
                body, finish = _type_text(m, lang)
                wtype = m.get("wood_type") or ""
                if ar and body and wtype in WOOD_TYPES["ar"] and not re.search(r"[؀-ۿ]", m.get("name") or "x"):
                    body = WOOD_TYPES["ar"][wtype]  # a Latin trade name beside Arabic would read out of order
                g["title"] = body or finish or (T["m_board"] if m.get("thickness_mm") else T["finish_colour"])
                g["name"] = (body or finish or T["m_board"]) + (f" — {num(float(m['thickness_mm']))} {T['mm']}" if m.get("thickness_mm") else "")
                g["detail"] = " · ".join(x for x in ((f"{T['surface']}: {finish}" if finish else ""), (f"{T['paint']}: {paint_text}" if paint_text else ""),
                                                     m.get("color_name") or "", swatch) if x)
                facts.append((T["m_board"], body or T["m_unset"]))
                if m.get("thickness_mm"):
                    g["thickness_mm"] = float(m["thickness_mm"])
                if finish:
                    facts.append((T["surface"], finish))
                if paint:
                    facts.append((T["paint"], paint.get("name") or T["m_unset"]))
                    if paint_hex or paint.get("color_name"):
                        facts.append((T["m_colour"], named(paint.get("color_name"), paint_hex)))
                else:
                    if m.get("color_name") or swatch:
                        facts.append((T["m_colour"], named(m.get("color_name"), g["color"] if swatch else None)))
                    surface = (m.get("finish") or {}).get("wood_type") or wtype
                    g["wood"] = surface if surface in WOOD_TYPES["en"] else None
            else:
                category = T.get({"paint": "paint", "fabric": "fabric", "leather": "fabric", "glass": "glass", "mirror": "glass", "metal": "metal"}.get(kind, ""), "")
                g["name"] = g["title"] = m.get("name") or category or T["finish_colour"]
                g["detail"] = " · ".join(x for x in (category, m.get("color_name") or "", swatch) if x)
                if kind == "paint":
                    facts += [(T["m_board"], T["m_unset"]), (T["paint"], paint.get("name") or g["title"])]
                    if paint_hex or paint.get("color_name"):
                        facts.append((T["m_colour"], named(paint.get("color_name"), paint_hex)))
                else:
                    facts.append((T["m_material"], " · ".join(x for x in (category, m.get("name") or "") if x) or T["m_unset"]))
                    if m.get("color_name") or swatch:
                        facts.append((T["m_colour"], named(m.get("color_name"), g["color"] if swatch else None)))
                if m.get("thickness_mm"):
                    g["thickness_mm"] = float(m["thickness_mm"])
            if paint and g["sheen"]:
                facts.append((T["m_sheen"], FINISH[g["sheen"]][0 if ar else 1]))
            if paint_hex:
                g["color"] = paint_hex
            if paint:
                g["texture"] = None  # an opaque paint is what is seen, never the map under it
        elif g["source"] == "model":
            name = CLASS[g["cls"]][0 if ar else 1]
            g["name"] = g["title"] = name  # said to be estimated on its own line (the tag), never mixed into the name
            board = "" if g["cls"] in ("mirror", "glass", "metal", "fabric", "leather") else T["board_tbd"]
            g["detail"] = " · ".join(x for x in (board, FINISH[g["finish"]][0 if ar else 1] if g.get("finish") else "", swatch) if x)
            facts.append((T["m_material"], name))
            if board:
                facts.append((T["m_board"], T["m_unset"]))
            if g.get("finish"):
                facts.append((T["m_sheen"], FINISH[g["finish"]][0 if ar else 1]))
            if swatch:
                facts.append((T["m_colour"], swatch))
        else:
            # A colour or a pasted picture, with no board known: say only what is known. Never a blank "unspecified" card.
            if g.get("texture"):
                g["name"] = g["title"] = T["surface_pattern"]
                g["detail"] = ""
            elif swatch:
                g["name"] = g["title"] = T["finish_colour"]
                g["detail"] = swatch
                facts.append((T["finish_colour"], swatch))
            else:
                g["name"] = g["title"] = ""
                g["detail"] = ""
        g["facts"] = facts
    # Nothing known (no board, finish, colour or picture): the card and its references go, the geometry stays.
    out = [g for g in out if g.get("name")]
    for i, g in enumerate(out):
        g["ref"] = f"M{i + 1}"
    by_key = {g["key"]: g["ref"] for g in out}
    return out, {ref: by_key[key] for ref, key in of_row.items() if key in by_key}


def size_text(row: dict[str, Any], T: dict[str, str], chosen_mm: float | None = None) -> str:
    """A component's sizes by what it is: a board L × W × T; a leg L × cross-section; glass W × H × T; an assembly
    its envelope W × H × D, said to be one. A board whose chosen material is another thickness says both (the
    drawing's and the material's): one is never silently put for the other."""
    d, kind = row.get("dims") or {}, row.get("kind")
    cm, mm = T["cm"], T["mm"]
    if kind == "board":
        text = f"{T['L']} {num(d['length'])} × {T['w']} {num(d['width'])} {cm} · {T['thk']} {num(d['thickness'])} {mm}"
        if chosen_mm and abs(float(chosen_mm) - float(d["thickness"])) >= 1:
            text += f" ({T['chosen_mm'].format(mm=num(float(chosen_mm)))})"
        return text
    if kind == "leg":
        cross = f"{num(d['cross_a'])}×{num(d['cross_b'])}" if abs(d.get("cross_a", 0) - d.get("cross_b", 0)) > 0.05 else f"{num(d['cross_a'])}×{num(d['cross_a'])}"
        return f"{T['L']} {num(d['length'])} · {T['cross']} {cross} {cm}"
    if kind == "glass":
        return f"{T['w']} {num(d['width'])} × {T['h']} {num(d['height'])} {cm} · {T['thk']} {num(d['thickness'])} {mm}"
    if kind == "hardware":
        return f"{T['L']} {num(d['length'])} {cm}" if d.get("length") else T["set"]
    if kind == "upholstery":
        names = {"width": T["width"], "height": T["height"], "depth": T["depth"], "thickness": T["thk"]}
        bits = [f"{names[key]} {num(d[key])}" for key in ("width", "height", "depth", "thickness") if d.get(key)]
        return f"{T['uph']}: " + " · ".join(bits) + f" {cm}"
    # an envelope reads W × D × H like the furniture's own; a measured piece the same, labelled
    text = f"{T['w']} {num(d.get('width', 0))} × {T['d']} {num(d.get('depth', 0))} × {T['h']} {num(d.get('height', 0))} {cm}"
    return f"{text} ({T['envelope']})" if row.get("envelope") else text


GROUP_NAMES = [  # several grouped parts named for all of them (English pattern over their names → Arabic, English)
    (lambda ns: all(re.search(r"\bside", n, re.I) for n in ns), ("الألواح الجانبية", "Side panels")),
    (lambda ns: {bool(re.search(r"\btop\b", n, re.I)) for n in ns} == {True, False} and all(re.search(r"\b(top|bottom|base)\b", n, re.I) for n in ns), ("اللوح العلوي والسفلي", "Top and bottom panels")),
    (lambda ns: all(re.search(r"drawer", n, re.I) for n in ns), ("واجهات أدراج", "Drawer fronts")),
    (lambda ns: all(re.search(r"\bdoor", n, re.I) for n in ns), ("ضلف", "Doors")),
    (lambda ns: all(re.search(r"shel", n, re.I) for n in ns), ("رفوف", "Shelves")),
    (lambda ns: all(re.search(r"divider|partition", n, re.I) for n in ns), ("فواصل رأسية", "Vertical dividers")),
]


def _readable(name: str) -> str:
    """A model's node name as words ("Left_side_panel" → "Left side panel")."""
    text = re.sub(r"\s+", " ", name.replace("_", " ")).strip()
    return text[:1].upper() + text[1:]


SEATING_AR = [
    (r"arm", "مسند الذراع"), (r"back", "الظهر"), (r"cushion|pad", "وسادة"), (r"seat", "المقعد"), (r"\blegs?\b|feet|foot", "رجل"),
    (r"rail|frame|base|apron|stretcher|support", "هيكل / عارضة"), (r"head ?board", "لوح الرأس"), (r"foot ?board", "لوح القدم"), (r"top", "السطح"),
    (r"ornament|carv|decor|gold|trim|handle|knob|ring", "حلية زخرفية"),
]


def shop_name(row: dict[str, Any], lang: Lang, family: str | None = None) -> str:
    """The component's name as the workshop says it. A row of several parts is named for all of them ("Side
    panels", "Top and bottom panels"), never after the first one ("Left side panel × 2")."""
    # the capture's own readable name (by what the part does in its family), when it gave one
    label = row.get("label_ar") if lang == "ar" else row.get("label")
    if label:
        return str(label)
    names = [_readable(n) for n in row.get("names") or [] if n]
    if len(set(names)) > 1:
        for test, (ar, en) in GROUP_NAMES:
            if test(names):
                return ar if lang == "ar" else en
        own = row.get("names_ar") if lang == "ar" else names
        return " / ".join((own or names)[:2]) + (" …" if len(names) > 2 else "")
    if lang == "en":
        return _readable(row.get("name") or "") or row.get("ref")
    own = (row.get("name_ar") or "").strip()
    if own and re.search(r"[؀-ۿ]", own):
        return own
    text = (row.get("name") or "").lower().replace("_", " ")
    side = " يمين" if "right" in text else " شمال" if "left" in text else ""
    family = family or row.get("_family")
    for pattern, word in (SEATING_AR if family and family != "storage" else SHOP_AR):
        if re.search(pattern, text):
            return word + side
    return own or row.get("name") or row.get("ref")


FAMILY_SPEC_KEYS = {"overall", "seat_height", "seat", "armrest", "backrest", "base_frame", "legs", "cushions", "upholstery", "foam", "tabletop", "apron",
                    "decoration", "mattress", "headboard", "side_rail", "footboard", "mattress_support"}


def size_bits(size: dict[str, Any], T: dict[str, str]) -> str:
    """Labelled sizes, W × D × H first (cm), then a length or a section, then a thickness (mm)."""
    cm_bits = [f"{T['s_' + k]} {num(float(size[k]))}" for k in ("w", "d", "h", "l") if size.get(k)]
    text = " × ".join(cm_bits) + (f" {T['cm']}" if cm_bits else "")
    if size.get("a"):
        text += f"{' · ' if text else ''}{T['s_a']} {num(float(size['a']))} {T['cm']}"
    if size.get("t"):
        text += f"{' · ' if text else ''}{T['s_t']} {num(float(size['t']))} {T['mm']}"
    return text


def family_spec_line(spec: dict[str, Any], T: dict[str, str]) -> str:
    """One family construction detail: its measured sizes, its count, its components; "to be confirmed" when the
    model cannot tell it (never a made-up value)."""
    k, v, size, ref = spec.get("key"), spec.get("value"), spec.get("size") or {}, spec.get("ref")
    label = T[f"sp_{k}"]
    words = {"fabric": T["fabric"], "leather": T["fabric"], "wood": T["solid"], "paint": T["paint"], "glass": T["glass"], "metal": T["metal"]}
    if k == "seat_height":
        body = f"{num(float(v))} {T['cm']}" if isinstance(v, (int, float)) else T["tbc"]
    elif size:
        count = T["s_n"].format(n=int(v)) + " " if isinstance(v, (int, float)) and k in ("legs", "cushions", "armrest", "side_rail", "apron") and v > 1 else ""
        body = count + size_bits(size, T)
        if isinstance(v, str) and v in words:
            body += f" · {words[v]}"
    elif isinstance(v, (int, float)):
        body = str(int(v))
    elif isinstance(v, str) and v:
        body = words.get(v, v)
    else:
        body = T["tbc"]
    return f"{label}: {body}" + (f" ({ref})" if ref and body != T["tbc"] else "")


def spec_lines(specs: list[dict[str, Any]], T: dict[str, str], lang: Lang) -> list[str]:
    """The construction details, one short line each; what the design cannot tell is "to be specified"."""
    out: list[str] = []
    sides: dict[str, list[str]] = {}
    for s_ in specs:
        k, v, ref, extra = s_.get("key"), s_.get("value"), s_.get("ref"), s_.get("extra")
        if k == "hinge_side":
            sides.setdefault(str(v), []).append(ref or "")
            continue
        if k == "compartment":
            heights = f" × {ref}" if ref else ""
            out.append(T["sp_compartment"].format(n=v, w=num(float(extra or 0)), h=heights.replace(" + ", " + ")))
        elif k in ("open_clearance", "drawer_clearance"):
            out.append(T[f"sp_{k}"].format(total=num(float(extra or 0)), more=num(float(v or 0))))
        elif k == "drawer_box":
            out.append(f"{T['sp_drawer_box']}: {v} {T['cm']}" + (f" × {num(float(extra))}" if extra and extra > 1 else "") + (f" ({ref})" if ref else ""))
        elif k in ("handles", "locks"):
            out.append(T[f"sp_{k}"].format(n=v) + (f" ({T['L']} {num(float(extra))} {T['cm']})" if extra else ""))
        elif k in FAMILY_SPEC_KEYS:
            out.append(family_spec_line(s_, T))
        elif v is None:
            out.append(f"{T[f'sp_{k}']}: {T['tbd']}")
        else:
            unit = {"plinth": T["cm"], "back_panel": T["mm"]}.get(k or "", "")
            out.append(f"{T[f'sp_{k}']}: {num(float(v)) if isinstance(v, (int, float)) else v}{(' ' + unit) if unit else ''}")
    if sides:  # one line per side: refs and Arabic never share a long mixed line
        word = {"left": T["left"], "right": T["right"], "top": T["top"], "bottom": T["bottom"]}
        for i, (side, refs) in enumerate(sides.items()):
            out.insert(1 + i if out else i, f"{T['hinges_on'].format(side=word.get(side, side))}: {', '.join(r for r in refs if r)}")
    return out


# ---- legacy captures (before the work order): the parts table, read with the same semantics as the frontend ----

LEG_WORD = re.compile(r"\b(legs?|feet|foot|posts?)\b|رجل|أرجل|قائم", re.I)
GLASS_WORD = re.compile(r"\b(mirrors?|glass)\b|مرآة|مرايا|زجاج", re.I)
SOFT_WORD = re.compile(r"\b(mattress(es)?|pillows?|blankets?|duvets?|quilts?|throws?|cushions?)\b|مرتبة|مخدة|وسادة|بطانية|لحاف", re.I)
FIT_WORD = re.compile(r"\b(handles?|knobs?|pulls?|hinges?|locks?|slides?|screws?)\b|مقبض|مفصلة|قفل|مجرى", re.I)


def legacy_schedule(parts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Schedule rows from an older capture's parts table. A board only when it really is one (a thin side ≤ 6 cm, the
    others ≥ 4× it); a group of legs fused into one envelope is an assembly to verify — its height is never a board
    thickness (the old cutting list read a 47 × 44 × 48 cm legs envelope as a 44.4 cm board)."""
    rows: list[dict[str, Any]] = []
    for p in parts:
        name = f"{p.get('name') or ''} {p.get('name_ar') or ''}"
        if SOFT_WORD.search(name) or FIT_WORD.search(name) or not p.get("main", p.get("shown", True)):
            continue
        s = [float(p.get(k) or 0) for k in ("width", "height", "depth")]
        a, b, c = sorted(s)
        if GLASS_WORD.search(name) or p.get("kind") == "glass":
            kind, dims = "glass", {"width": s[0] if s[0] >= s[2] else s[2], "height": s[1], "thickness": round(a * 10)}
        elif LEG_WORD.search(name) and c >= 3 * b and b <= 15:
            kind, dims = "leg", {"length": c, "cross_a": b, "cross_b": a}
        elif a <= 6 and b >= 4 * a and c >= 4 * a:
            kind, dims = "board", {"length": c, "width": b, "thickness": round(a * 10)}
        else:
            kind, dims = "assembly", {"width": s[0], "height": s[1], "depth": s[2]}
        envelope = kind == "assembly"
        key = (p.get("main_name") or p.get("name"), kind, p.get("material"), p.get("added"), tuple(sorted(dims.items())))
        same = next((r for r in rows if r["_key"] == key), None)
        if same:
            same["quantity"] += int(p.get("quantity") or 1)
            same["ids"].append(p["id"])
            continue
        rows.append({"_key": key, "ref": "", "ids": [p["id"]], "name": p.get("name") or p["id"], "name_ar": p.get("name_ar") or "", "kind": kind, "added": bool(p.get("added")),
                     "quantity": int(p.get("quantity") or 1), "dims": dims, "verify": envelope and bool(LEG_WORD.search(name)), "envelope": envelope, "group": p.get("group") or "structure"})
    for i, r in enumerate(rows):
        r.pop("_key")
        r["ref"] = f"P{i + 1}"
    return rows


# ---------------------------------------------------------------- drawing


class Sheet:
    """Text and boxes in reading order inside a region: x measured from the region's start edge (right in Arabic)."""

    def __init__(self, c: Canvas, rtl: bool):
        self.c, self.rtl = c, rtl
        self.log: list[str] = []  # every string drawn (logical order): what the page says, for checks

    def text(self, region: tuple[float, float, float, float], x: float, y: float, text: str, size: float = 8, bold: bool = False, color=NAVY, width: float | None = None) -> float:
        rx, _, rw, _ = region
        font = "Sans-Bold" if bold else "Sans"
        body = fit(text, font, size, width) if width else text
        self.log.append(body)
        out = shaped(body)
        self.c.setFont(font, size)
        self.c.setFillColor(color)
        if self.rtl:
            self.c.drawRightString(rx + rw - x, y, out)
        else:
            self.c.drawString(rx + x, y, out)
        return pdfmetrics.stringWidth(out, font, size)

    def xbox(self, region: tuple[float, float, float, float], x: float, w: float) -> float:
        rx, _, rw, _ = region
        return rx + rw - x - w if self.rtl else rx + x


def arrow(c: Canvas, tip: tuple[float, float], toward: tuple[float, float], size: float = ARROW) -> None:
    ang = math.atan2(tip[1] - toward[1], tip[0] - toward[0])
    p = c.beginPath()
    p.moveTo(*tip)
    p.lineTo(tip[0] - size * math.cos(ang - 0.33), tip[1] - size * math.sin(ang - 0.33))
    p.lineTo(tip[0] - size * math.cos(ang + 0.33), tip[1] - size * math.sin(ang + 0.33))
    p.close()
    c.drawPath(p, stroke=0, fill=1)


def draw_dims(c: Canvas, lay: DimLayout, rtl: bool, strong: bool = False) -> None:
    """`strong` (a room page): heavier lines, larger arrowheads, estimates in amber."""
    c.saveState()
    c.setLineCap(1)
    head = ROOM_ARROW if strong else ARROW
    for p in lay.placed:  # extension lines first, then dimension lines, then labels (no line ever over a label)
        c.setStrokeColor(ROOM_EXT if strong else EXT)
        c.setLineWidth(1.0 if strong else 0.7)
        for e0, e1 in p.ext:
            c.line(*e0, *e1)
    for p in lay.placed:
        col = TEAL if p.dim.get("label", "").startswith("compartment") else GOLD_REF if strong and p.dim.get("approximate") else DIM
        c.setStrokeColor(col)
        c.setFillColor(col)
        c.setLineWidth(1.7 if strong else 1.15)
        L_ = math.dist(p.a, p.b) or 1
        u = ((p.b[0] - p.a[0]) / L_, (p.b[1] - p.a[1]) / L_)
        if p.dim.get("_level"):  # a level: the datum from the floor, its arrow at the level
            c.line(*p.a, *p.b)
            arrow(c, p.b, p.a, head)
            continue
        if p.short:
            t = head + 3
            c.line(p.a[0] - u[0] * t, p.a[1] - u[1] * t, p.b[0] + u[0] * t, p.b[1] + u[1] * t)
            arrow(c, p.a, (p.a[0] - u[0], p.a[1] - u[1]), head)
            arrow(c, p.b, (p.b[0] + u[0], p.b[1] + u[1]), head)
        else:
            c.line(*p.a, *p.b)
            arrow(c, p.a, p.b, head)
            arrow(c, p.b, p.a, head)
    for p in lay.placed:
        col = TEAL if p.dim.get("label", "").startswith("compartment") else GOLD_REF if strong and p.dim.get("approximate") else DIM
        c.saveState()
        c.translate(*p.centre)
        c.rotate(p.angle)
        out = shaped(p.text)
        tw = pdfmetrics.stringWidth(out, "Sans-Bold", p.size) + 4
        th = p.size * 1.3
        c.setFillColor(WHITE)
        c.rect(-tw / 2, -th / 2, tw, th, stroke=0, fill=1)
        c.setFillColor(col)
        c.setFont("Sans-Bold", p.size)
        c.drawCentredString(0, -p.size * 0.36, out)
        c.restoreState()
    for co in lay.callouts:  # each number's leader line, ending in a dot on its part
        if not co.tag or not co.anchor or math.dist(co.at, co.anchor) <= CALLOUT_R + 0.5:
            continue
        r = math.dist(co.at, co.anchor)
        c.setStrokeColor(AMBER)
        c.setFillColor(AMBER)
        c.setLineWidth(0.8)
        c.line(co.at[0] + (co.anchor[0] - co.at[0]) * CALLOUT_R / r, co.at[1] + (co.anchor[1] - co.at[1]) * CALLOUT_R / r, *co.anchor)
        c.circle(co.anchor[0], co.anchor[1], 1.5, stroke=0, fill=1)
    for co in lay.callouts:
        if not co.tag:
            continue
        c.setFillColor(WHITE)
        c.setStrokeColor(AMBER)
        c.setLineWidth(0.8)
        c.circle(co.at[0], co.at[1], CALLOUT_R, stroke=1, fill=1)
        c.setFillColor(NAVY)
        c.setFont("Sans-Bold", 6.2)
        c.drawCentredString(co.at[0], co.at[1] - 2.2, co.tag)
    c.restoreState()


def qr(c: Canvas, url: str, x: float, y: float, size: float) -> None:
    widget = QrCodeWidget(url)
    x0, y0, x1, y1 = widget.getBounds()
    d = Drawing(size, size, transform=[size / (x1 - x0), 0, 0, size / (y1 - y0), 0, 0])
    d.add(widget)
    renderPDF.draw(d, c, x, y)


def _image_box(region: tuple[float, float, float, float], px: tuple[int, int], top_room: float) -> tuple[float, float, float, float]:
    x, y, w, h = region
    h -= top_room
    s = min(w / px[0], h / px[1])
    iw, ih = px[0] * s, px[1] * s
    return x + (w - iw) / 2, y + (h - ih) / 2, iw, ih


# ---------------------------------------------------------------- the page




# Printed sizes and line heights (≈ 1.3–1.45 × the font), one set for the whole page.
SPEC_PT, SPEC_LH = 7.4, 9.2  # the construction details
NOTE_PT, NOTE_LH = 7.4, 9.2  # the customer's requirements
MAT_PT, MAT_LH, MAT_SMALL, MAT_SMALL_LH, MAT_GAP = 7.6, 9.4, 6.6, 8.2, 3.0  # the materials


def _balanced(rows: list[Any], heights: list[float], tables: int) -> list[list[Any]]:
    """One table, or two whose heights are as even as the rows allow (13 like rows: 7 and 6; a two-line row
    counts for its height)."""
    if tables == 1 or len(rows) < 2:
        return [rows]
    total = sum(heights)
    best, acc = 1, 0.0
    for i in range(1, len(rows)):
        acc += heights[i - 1]
        if max(acc, total - acc) <= max(sum(heights[:best]), total - sum(heights[:best])):
            best = i
    return [rows[:best], rows[best:]]


def _columns(rows: list[Any]) -> list[list[Any]]:
    """The schedule in one table, or two balanced ones (13 rows: 7 and 6) when it would be tall."""
    return _balanced(rows, [1.0] * len(rows), 2 if len(rows) > 6 else 1)


def plan_order(task: dict[str, Any], lang: Lang = "ar", *, images: dict[str, bytes] | None = None, model_materials: dict[str, dict[str, Any]] | None = None,
               one_page: bool = False, views: list[dict[str, Any]] | None = None, **_: Any) -> dict[str, Any]:
    """Everything a piece's work order is drawn from, and its page count, before anything is drawn: the room's
    report numbers its whole document from these. Raises MissingDrawings like build."""
    T = L[lang]
    images = images or {}
    spec = task.get("spec") or {}
    design = spec.get("design") or {}
    meta = design.get("views") or {}
    wo = meta.get("work_order") or {}
    quantity = int(spec.get("quantity") or 1)
    schedule = [dict(r) for r in (wo.get("schedule") or legacy_schedule(meta.get("parts") or []))]
    colors = {p.get("id"): p.get("color") for p in meta.get("parts") or []}
    mats, mat_of = materials_of(design, schedule, colors, lang, model_materials)
    complexity = wo.get("complexity") or ("complex" if (meta.get("opened") or 0) else "medium")
    family = family_of(design, wo, meta)
    for row in schedule:  # every name on every page read for this family (a sofa's back is no cabinet back panel)
        row["_family"] = family
    raw_specs = list(wo.get("specs") or [])
    if family != "storage" and not (meta.get("opened") or 0):
        # an older capture read a sofa's ornaments as handles and its frame as shelves: no cabinet detail on a piece
        # that does not open
        raw_specs = [x for x in raw_specs if x.get("key") not in CABINET_SPECS]
    spec_text = spec_lines(raw_specs, T, lang)
    requested = centimetres(design.get("dimensions") or {})
    measured = {k: float(v) for k, v in (meta.get("overall") or {}).items() if k in ("width", "height", "depth") and v}
    # A capture that scaled the model up to centimetres stored as metres: every axis is about 100× the real piece.
    if requested and measured and all(k in measured and requested[k] > 0 and 50 < measured[k] / requested[k] < 150 for k in requested):
        measured = {k: measured[k] / 100 for k in measured}
    # Component drawings: complex furniture, and a medium piece with more than four parts to cut, gets them instead
    # of crowding those sizes onto the assembly. A capture that rendered each piece in place has those pictures as
    # its component pages, and never falls back to generic diagrams: every cut piece needs its picture.
    cut = manufacturing_rows(schedule)
    contextual = not one_page and (bool(wo.get("components")) or (bool(wo) and int(meta.get("version") or 1) >= CONTEXT_VERSION))
    shots: list[dict[str, Any]] = []
    if contextual:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for comp in wo.get("components") or []:
            grouped.setdefault(comp.get("ref"), []).append(comp)
        missing = [r.get("ref") for r in cut if not any(_component_ready(comp, images) for comp in grouped.get(r.get("ref")) or [])]
        if missing:
            raise MissingDrawings(missing)
        shots = [comp for r in cut for comp in grouped.get(r.get("ref")) or []]
    draw_pieces = not one_page and not contextual and bool(cut) and (complexity == "complex" or (complexity != "simple" and len(cut) > 4))
    page_pieces = cut if draw_pieces else []
    # Every piece has its printed schedule and specifications (the assembly page alone when `one_page`).
    section = None if one_page or not schedule else schedule_section(task, wo, meta, schedule, mats, mat_of, raw_specs, spec_text, requested, measured, family, lang)
    sched_pages = len(section["plan"]) if section else 0
    # a room's piece page has no schedule pages, but its room page still says whether it is ready
    ready = section["ready"] if section else readiness(spec, wo, meta, schedule, mats, mat_of, raw_specs, requested, measured, T)
    personal = None if one_page else design.get("personalisation") or None
    total_pages = 1 + sched_pages + (len(component_pages(shots)) if shots else math.ceil(len(page_pieces) / 6) if page_pieces else 0) + (1 if personal else 0)
    return {"spec": spec, "design": design, "meta": meta, "wo": wo, "quantity": quantity, "schedule": schedule, "mats": mats, "mat_of": mat_of,
            "complexity": complexity, "family": family, "spec_text": spec_text, "requested": requested, "measured": measured, "cut": cut, "shots": shots,
            "draw_pieces": draw_pieces, "page_pieces": page_pieces, "section": section, "sched_pages": sched_pages, "personal": personal, "total_pages": total_pages,
            "ready": ready, "one_page": one_page,
            # a room page: each view cut to its drawing once (identical pieces share it), and the table's rows
            "room_views": (rv := [crop_view(v, images.get(v.get("url") or "")) for v in views or []] if one_page else None),
            "groups": (gs := component_groups(schedule, mats, mat_of, lang, T, family) if one_page else None),
            "pictures": component_pictures(rv, [r for g in gs for r in g["refs"]]) if one_page else None}


def build(task: dict[str, Any], lang: Lang = "ar", *, views: list[dict[str, Any]] | None = None, images: dict[str, bytes] | None = None,
          appearance: bytes | None = None, appearance_ai: bool = False, textures: dict[str, bytes] | None = None, customer: str | None = None,
          page_url: str | None = None, now: datetime | None = None, model_materials: dict[str, dict[str, Any]] | None = None,
          canvas: Canvas | None = None, pages: tuple[int, int] | None = None, one_page: bool = False, plan: dict[str, Any] | None = None) -> tuple[bytes, dict[str, Any]]:
    """(the PDF: A4 landscape, one assembly page plus component pages when the piece needs them; the layout report).
    `canvas`: draw this piece's pages onto it (a room's report, every piece in one PDF) and return no bytes: the
    caller saves it. `pages`: (this piece's first page number, the document's page count) so a room's report is
    numbered as one document; the layout report's "pages" stays this piece's own count. `one_page`: the assembly
    page alone (a room's report has one page a model): its part sizes stay on the drawing, no component or
    personalisation pages.
    `model_materials`: the source model's own record per part (its category, finish and colour), used where the
    customer chose nothing. `plan`: plan_order's result, when the caller already has it (identical room pieces)."""
    T = L[lang]
    rtl = lang == "ar"
    images = images or {}
    textures = textures or {}
    P = plan or plan_order(task, lang, images=images, model_materials=model_materials, one_page=one_page, views=views)
    one_page = P["one_page"]
    spec, design, meta, wo, quantity = P["spec"], P["design"], P["meta"], P["wo"], P["quantity"]
    schedule, mats, mat_of, complexity = P["schedule"], P["mats"], P["mat_of"], P["complexity"]
    specs = P["spec_text"]
    shown_views = views or []
    note = (task.get("description") or "").strip()
    shots, page_pieces, draw_pieces, personal, cut = P["shots"], P["page_pieces"], P["draw_pieces"], P["personal"], P["cut"]
    total_pages, section, sched_pages = P["total_pages"], P["section"], P["sched_pages"]
    made_refs = {r.get("ref") for r in (page_pieces or cut)}

    # No component table. The drawings take that space; the sidebar holds the appearance, materials,
    # shop notes and the link to the full specification (every component size stays in `schedule`).
    R = room_regions(P["room_views"], T) if one_page else regions(complexity, len(shown_views))
    out = io.BytesIO()
    c = canvas or Canvas(out, pagesize=(PW, PH), pageCompression=1)
    if canvas is None:
        c.setTitle(f"{T['title']}: {task.get('title') or ''}")
        c.setAuthor("Sha2ty")
    sh = Sheet(c, rtl)
    report: dict[str, Any] = {"regions": R, "views": [], "pages": total_pages, "piece_count": len(shots) or len(page_pieces),
                              "family": P["family"], "readiness": P["ready"], "schedule_pages": sched_pages}

    # ---- header: each fact in its own place. Overall sizes sit in their own box, clear of the title.
    hx, hy, hw, hh = R["header"]
    hr = R["header"]
    c.setFillColor(AMBER)
    c.rect(hx, hy, hw, 1.6, stroke=0, fill=1)
    logo_size = 18.0
    logo_w = logo_size + 6 + pdfmetrics.stringWidth("sha2ty", "Sans-Bold", logo_size * 0.72)
    logo(c, sh.xbox(hr, 0, logo_w), hy + hh - 28, size=logo_size)
    dim_w, text_x = 158.0, logo_w + 12
    stack_w = hw - dim_w - 10
    panel = (sh.xbox(hr, stack_w + 8, dim_w), hy + 3, dim_w, hh - 6)
    c.setStrokeColor(LINE)
    c.setLineWidth(0.7)
    c.setFillColor(WHITE)
    c.roundRect(*panel, 3, stroke=1, fill=1)
    sh.text(hr, text_x, hy + hh - 14, T["title"], 11, bold=True, color=NAVY, width=stack_w - text_x)
    ref = f"#{str(task.get('id', ''))[:8].upper()}"
    half = (stack_w - text_x) * 0.48
    sh.text(hr, text_x, hy + hh - 26, f"{T['ref']} {ref}", 7.2, color=MUTED, width=half)
    sh.text(hr, text_x + half + 8, hy + hh - 26, f"{T['date']} {_date(task.get('created_at'))}", 7.2, color=MUTED, width=half)
    title = readable_title(task.get("title") or design.get("title") or "")
    qty_text = f"{T['qty']}: {quantity} {T['pcs']}"
    qw = pdfmetrics.stringWidth(shaped(qty_text), "Sans-Bold", 9) + 12
    name_w = max(40.0, stack_w - text_x - qw - 8)
    name_lines = wrap(title, "Sans-Bold", 10, name_w, 2) or [""]
    for i, line in enumerate(name_lines):
        sh.text(hr, text_x, hy + 30 - i * 12, line, 10, bold=True, color=NAVY, width=name_w)
    # Beside the name itself. A short name must not push the badge across into the size panel.
    line_w = min(pdfmetrics.stringWidth(shaped(name_lines[0]), "Sans-Bold", 10), name_w) if name_lines[0] else 0
    qx = sh.xbox(hr, text_x + line_w + 6, qw)
    c.setFillColor(AMBER)
    c.roundRect(qx, hy + 22, qw, 14, 3, stroke=0, fill=1)
    c.setFillColor(NAVY)
    c.setFont("Sans-Bold", 9)
    c.drawCentredString(qx + qw / 2, hy + 25.5, shaped(qty_text))
    sh.log.append(qty_text)
    facts = []
    if customer:
        facts.append(f"{T['customer']}: {customer}")
    if task.get("location"):
        facts.append(f"{T['location']}: {task['location']}")
    if task.get("deadline"):
        facts.append(f"{T['deadline']}: {_date(task.get('deadline'))}")
    if task.get("budget_max"):
        facts.append(f"{T['budget']}: {_money(task.get('budget_max'), lang)}")
    if facts:
        sh.text(hr, text_x, hy + 6, "  ·  ".join(facts), 7, color=MUTED, width=stack_w - text_x)
    requested, measured = P["requested"], P["measured"]
    sizes = requested or measured
    sh.text(panel, 8, panel[1] + panel[3] - 12, T["overall"], 7.4, bold=True, color=NAVY, width=dim_w - 14)
    y_dim = panel[1] + panel[3] - 24
    for key in ("width", "height", "depth"):
        if not sizes.get(key):
            continue
        sh.text(panel, 8, y_dim, f"{T[key]}: {num(sizes[key])} {T['cm']}", 8, bold=True, color=NAVY, width=dim_w - 14)
        y_dim -= 11
    if requested and measured and any(abs(requested[k] - float(measured.get(k) or 0)) > 1 for k in requested):
        note = T["sized_apart"] if design.get("resize_mode") == "independent" else T["model_size"]
        sh.text(panel, 8, panel[1] + 4, f"{note}: " + " · ".join(f"{num(float(measured[k]))}" for k in ("width", "height", "depth") if measured.get(k)), 6.2, color=MUTED, width=dim_w - 14)
    text_box = (panel[0] + dim_w + 8, hy, stack_w, hh) if rtl else (hx, hy, stack_w, hh)
    report["header"] = {"stack": text_box, "panel": panel, "badge": (qx, hy + 22, qw, 14)}

    if one_page:
        draw_piece_body(c, sh, R, P, lang, T, rtl, textures, page_url, note, report)
    else:
        # ---- the technical views (a size drawn on one view is not called out again on another)
        shown_dims: set[str] = set()
        for region, v in zip(R["views"], shown_views):
            x, y, w, h = region
            c.setStrokeColor(LINE)
            c.setLineWidth(0.6)
            c.roundRect(x, y, w, h, 4, stroke=1, fill=0)
            title_text = v["title"][lang] if isinstance(v.get("title"), dict) else str(v.get("title") or "")
            tbw = pdfmetrics.stringWidth(shaped(title_text), "Sans-Bold", 8.2) + 10
            tech = (v.get("technical") or {}).get(lang) if isinstance(v.get("technical"), dict) else None
            title_box = rect(x + w - tbw - 4 if rtl else x + 4, y + h - 15, x + w - 4 if rtl else x + 4 + tbw, y + h - 3)
            sh.text(region, 8, y + h - 12, title_text, 8.2, bold=True, color=NAVY, width=w - 16)
            blocks = [title_box]
            top_room = 16
            if tech:
                sh.text(region, 8, y + h - 22, tech, 6.8, color=MUTED, width=w - 16)
                blocks.append(rect(x + 2, y + h - 25, x + w - 2, y + h - 15))
                top_room = 26
            img = images.get(v.get("url") or "")
            px = (int(v.get("width") or 1), int(v.get("height") or 1))
            ib = _image_box((x + 2, y + 2, w - 4, h - 4), px, top_room)
            s_ = ib[2] / px[0]
            # hardware on the drawing: no label may cover a handle or a lock
            for bx0, by0, bx1, by1 in v.get("blocks") or []:
                blocks.append(rect(ib[0] + bx0 * s_, ib[1] + ib[3] - by1 * s_, ib[0] + bx1 * s_, ib[1] + ib[3] - by0 * s_).buffer(0.8))
            if img:
                c.drawImage(ImageReader(io.BytesIO(img)), ib[0], ib[1], ib[2], ib[3], mask="auto")
            keep, badges = split_assembly_dims([dict(d) for d in v.get("dims") or []], keep_parts=not (draw_pieces or shots))
            if draw_pieces or shots:
                badges = [d for d in badges if d.get("ref") in made_refs]
            lay = layout_view(keep, (x, y, w, h - top_room + 2), ib, px, img, T, blocks, shown_dims)
            place_badges(lay, badges, ib, px)
            draw_dims(c, lay, rtl)
            report["views"].append({"key": v.get("key"), "region": region, "image": ib, "placed": lay.placed, "callouts": lay.callouts, "blocks": blocks[1 + bool(tech):]})

        # ---- aside: the expected final appearance (smaller when the materials need the room), then EVERY material,
        # each its own block: the ID and name; confirmed (the customer's choice) or estimated, with its finish; its parts.
        ax, ay, aw, ah = R["aside"]
        aside = R["aside"]
        SW = 20.0

        def mat_lines(g: dict[str, Any], width: float, lines: int = 2) -> tuple[list[str], list[str], list[str]]:
            # Finish and board only. No "confirm with the customer" line on the printed page.
            name = wrap(g["name"], "Sans-Bold", MAT_PT, width - 22, lines)
            detail = wrap(g.get("detail") or "", "Sans", MAT_SMALL, width, lines) if g.get("detail") else []
            refs = wrap(", ".join(g["refs"]), "Sans", MAT_SMALL, width, lines)
            return name, detail, refs

        def block_h(g: dict[str, Any], width: float, lines: int) -> float:
            name, detail, refs = mat_lines(g, width, lines)
            return max(SW + 4, MAT_LH * len(name) + MAT_SMALL_LH * (len(detail) + len(refs))) + MAT_GAP

        # The photo stays small. Materials, shop notes and the link share the rest of the sidebar.
        note_w = aw - 8
        note_lines = wrap(note, "Sans", NOTE_PT, note_w, 1000) if note else []
        spec_wrapped = [] if section else [wrap(line, "Sans", SPEC_PT, note_w, 2) for line in specs]
        spec_h = (12 + SPEC_LH * sum(len(x) for x in spec_wrapped)) if specs else 0
        none_lines = [] if note else wrap(f"{T['requirements']}: {T['none']}", "Sans", NOTE_PT, note_w, 2)
        note_h = (12 + NOTE_LH * min(len(note_lines), 5)) if note else (4 + NOTE_LH * len(none_lines))
        qr_h = 50 if page_url else 0
        # Materials keep a real share. Whatever is left goes to the appearance photo, so a short sidebar
        # does not leave a blank band above the link.
        room = max(64.0, ah * 0.38)
        lines, two = 2, False
        heights = [block_h(g, aw - SW - 6, 2) for g in mats]
        if sum(heights) > room:
            lines = 1
            heights = [block_h(g, aw - SW - 6, 1) for g in mats]
            if sum(heights) > room:
                two = True
        col_w = (aw - 8) / 2 if two else aw
        if two:
            heights = [block_h(g, col_w - SW - 6, 1) for g in mats]
        split_ = _balanced(list(range(len(mats))), heights, 2) if two else [list(range(len(mats)))]
        need_h = max(sum(heights[i] for i in col) for col in split_)
        used = 18 + need_h + spec_h + note_h + qr_h
        pic_h = min(0.42 * ah, max(72.0, ah - used))
        c.setStrokeColor(LINE)
        c.roundRect(ax, ay + ah - pic_h, aw, pic_h, 4, stroke=1, fill=0)
        sh.text(aside, 6, ay + ah - 12, T["appearance"], 8.4, bold=True)
        if appearance:
            im = Image.open(io.BytesIO(appearance))
            ib = _image_box((ax + 3, ay + ah - pic_h + (10 if appearance_ai else 3), aw - 6, pic_h - (13 if appearance_ai else 6)), im.size, 15)
            c.drawImage(ImageReader(io.BytesIO(appearance)), *ib, mask="auto")
        if appearance_ai:
            sh.text(aside, 6, ay + ah - pic_h + 3.5, T["appearance_ai"], 6.0, color=MUTED, width=aw - 10)
        my0 = ay + ah - pic_h - (15 if mats else 0)
        if mats:
            sh.text(aside, 0, my0, T["materials"], 8.8, bold=True)
        split = split_[0] if mats else []
        drawn_refs = []
        tops = [my0 - 8, my0 - 8]
        for i, g in enumerate(mats):
            col = 0 if (not two or i in split) else 1
            region = (ax + (col_w + 8) * ((1 - col) if rtl else col), ay, col_w, ah) if two else (ax, ay, aw, ah)
            top = tops[col]
            tops[col] -= heights[i]
            width = col_w - SW - 6
            name, detail, refs = mat_lines(g, width, lines)
            draw_swatch(c, g, textures, sh.xbox(region, 0, SW), top - SW, SW)
            y = top - MAT_PT
            # the ID on its own, then the name: mixed scripts in one string would reorder
            idw = sh.text(region, SW + 6, y, g["ref"], MAT_PT, bold=True, color=GOLD_REF)
            for k, line in enumerate(name):
                sh.text(region, SW + 6 + (idw + 5 if k == 0 else 0), y, line, MAT_PT, bold=True, width=width - (idw + 5 if k == 0 else 0))
                y -= MAT_LH
            for line in detail:
                sh.text(region, SW + 6, y + 1.2, line, MAT_SMALL, color=MUTED, width=width)
                y -= MAT_SMALL_LH
            for line in refs:
                sh.text(region, SW + 6, y + 1.2, line, MAT_SMALL, color=NAVY, width=width)
                y -= MAT_SMALL_LH
            drawn_refs.append(g["ref"])
        report["materials_drawn"] = drawn_refs

        # The component list stays in the report (and the linked request). It is not drawn on this page.
        report["schedule_shown"] = 0
        report["schedule_total"] = len(schedule)
        report["schedule_columns"] = []
        report["schedule_font"] = None
        report["row_heights"] = {}

        # Shop notes under the materials, in the sidebar. Specs first (how to build it), then the customer's words.
        floor = min(tops) - 8
        q = 40 if page_url else 0
        # Notes stop above the link. A short note lets the link sit right under it; a long one keeps the link.
        bottom = ay + (q + 16 if page_url else 2)
        yy = floor
        report["notes_cut"] = False
        shown_specs = 0
        # a room page keeps room for the customer's words (never pushed off by the details) and says what it left out
        spec_bottom = bottom
        if spec_wrapped and yy - 12 > spec_bottom:
            sh.text(aside, 0, yy, T["specs"], 8.2, bold=True)
            yy -= 3
            for lines_ in spec_wrapped:
                if yy - SPEC_LH * len(lines_) < spec_bottom:
                    break
                for n, line in enumerate(lines_):
                    yy -= SPEC_LH
                    sh.text(aside, 8 if n else 0, yy, line, SPEC_PT, color=NAVY, width=note_w - (8 if n else 0))
                shown_specs += 1
            yy -= 14  # the next heading's own line: never on the last detail
        if note and yy - NOTE_LH > bottom:
            sh.text(aside, 0, yy, T["requirements"], 8.2, bold=True)
            yy -= 2
            room_lines = max(1, int((yy - bottom) // NOTE_LH))
            cut = len(note_lines) > room_lines
            for line in (note_lines[: room_lines - 1] + [T["continued"]]) if cut else note_lines:
                yy -= NOTE_LH
                if yy < bottom:
                    break
                sh.text(aside, 0, yy, line, NOTE_PT, color=HexColor("#9A5B00") if line == T["continued"] else NAVY, width=note_w)
            report["notes_cut"] = cut
        elif none_lines and yy - NOTE_LH > bottom:
            for line in none_lines:
                yy -= NOTE_LH
                if yy < bottom:
                    break
                sh.text(aside, 0, yy, line, NOTE_PT, color=MUTED, width=note_w)
        report["specs_shown"] = shown_specs
        report["specs"] = specs
        if page_url:
            qr_y = max(ay + 2, yy - q - 10)
            qx = ax if rtl else ax + aw - q
            qr(c, page_url, qx, qr_y, q)
            c.setFont("Sans", 5.4)
            c.setFillColor(MUTED)
            cap = shaped(fit(T["scan"], "Sans", 5.4, aw - q - 8))
            cap_y = qr_y + q / 2 - 2
            (c.drawRightString if rtl else c.drawString)(ax + aw - 2 if rtl else ax + 2, cap_y, cap)

    # ---- footer
    fx, fy_, fw, _ = R["footer"]
    foot = R["footer"]
    foot_text = T["room_foot"] if one_page else (T["assembly_foot"] if P["family"] == "storage" else T["assembly_foot_family"]) if (page_pieces or shots or section) else T["footer"]
    sh.text(foot, 0, fy_ + 2, foot_text, 6.8, color=MUTED, width=fw * 0.72)
    c.setFont("Sans", 6.8)
    c.setFillColor(MUTED)
    first, grand = pages or (1, total_pages)
    page = f"{first} / {grand}"
    gen = f"{T['generated']} {(now or datetime.now(timezone.utc)).strftime('%d/%m/%Y %H:%M')} · {page}"
    (c.drawString if rtl else c.drawRightString)(fx if rtl else fx + fw, fy_ + 2, shaped(gen))
    sh.log.append(gen)
    c.showPage()
    if section:
        draw_schedule_pages(c, sh, section, schedule, quantity, mats, mat_of, lang, T, title, ref, first + 1, grand, report)
    if shots:
        draw_context_pages(c, sh, shots, images, schedule, lang, T, mat_of, mats, title, ref, grand, rtl, textures, report, first=first + sched_pages)
    elif page_pieces:
        draw_piece_pages(c, sh, page_pieces, lang, T, mat_of, mats, title, ref, grand, first=first + sched_pages)
    if personal:
        draw_personalisation_page(c, sh, personal, lang, title, ref, first + total_pages - 1, grand)
    if canvas is None:
        c.save()
    report["materials"] = mats
    report["schedule"] = schedule
    report["mat_of"] = mat_of
    report["texts"] = sh.log + [p.text for v in report["views"] for p in v["placed"]]
    return out.getvalue(), report


# ---------------------------------------------------------------- the schedule and specification pages


SCHED_ROW_H = 13.0  # one schedule row, pt
SCHED_PT = 7.6
FLOW_PT, FLOW_LH = 7.6, 9.6  # the details under the table: specs, materials, readiness, the customer's words
SCHED_COLS = (("c_id", 0.05), ("c_part", 0.24), ("c_per", 0.07), ("c_total", 0.07), ("c_dims", 0.33), ("c_mat", 0.24))
_SCHED_TOP = PH - MARGIN - 30 - 16  # under the page head and the family line
_SCHED_BOTTOM = MARGIN + 16


def _refs(refs: list[str], most: int = 8) -> str:
    refs = [r for r in refs if r]
    return ", ".join(refs[:most]) + (f" (+{len(refs) - most})" if len(refs) > most else "")


def readiness(spec: dict[str, Any], wo: dict[str, Any], meta: dict[str, Any], schedule: list[dict[str, Any]], mats: list[dict[str, Any]],
              mat_of: dict[str, str], specs: list[dict[str, Any]], requested: dict[str, float], measured: dict[str, float], T: dict[str, str]) -> dict[str, Any]:
    """The report's manufacturing readiness, deterministic from what was measured and specified (no model call).
    Blocking: an unknown scale, requested and drawn sizes that differ, a component without its drawing or without
    any material. Listed, not blocking: estimated sizes, model-derived materials, details to be confirmed. Never
    "verified" on geometry alone: only when the request says its details were verified (`manufacturing_verified`)."""
    v = wo.get("validation") or {}
    lines: list[str] = []
    blocking = False
    if not v.get("scale_known", meta.get("scale_known", True)):
        lines.append(T["is_scale"])
        blocking = True
    off = [f"{T[k]} {num(requested[k])} / {num(measured[k])} {T['cm']}" for k in ("width", "depth", "height")
           if requested.get(k) and measured.get(k) and abs(requested[k] - measured[k]) > max(1.0, 0.01 * requested[k])]
    if off:
        lines.append(T["is_size"].format(what=", ".join(off)))
        blocking = True
    if v.get("undrawn"):
        lines.append(T["is_undrawn"].format(refs=_refs(v["undrawn"])))
        blocking = True
    made = manufacturing_rows(schedule)
    no_mat = [r["ref"] for r in made if r.get("ref") not in mat_of]
    if no_mat:
        lines.append(T["is_mat_missing"].format(refs=_refs(no_mat)))
        blocking = True
    estimated_mats = {m["ref"] for m in mats if m.get("source") == "model"}
    est = [r["ref"] for r in made if mat_of.get(r.get("ref") or "") in estimated_mats]
    if est:
        lines.append(T["is_mat_est"].format(refs=_refs(est)))
    rough = v.get("estimated") or [r["ref"] for r in schedule if r.get("verify") or r.get("envelope")]
    if rough:
        lines.append(T["is_estimated"].format(refs=_refs(rough)))
    if v.get("unmarked"):
        lines.append(T["is_unmarked"].format(refs=_refs(v["unmarked"])))
    open_ = [T[f"sp_{s_['key']}"] for s_ in specs if s_.get("key") in FAMILY_SPEC_KEYS and s_.get("value") is None and not s_.get("size")]
    open_ += [T[f"sp_{s_['key']}"] for s_ in specs if s_.get("key") in ("runners", "hinge_count", "edge_banding") and s_.get("value") is None]
    if open_:
        lines.append(T["is_specs"].format(what=", ".join(open_)))
    lines.append(T["is_hidden"])
    status = "verified" if spec.get("manufacturing_verified") is True and not blocking else "confirm" if blocking else "ready"
    return {"status": status, "lines": lines, "blocking": blocking}


def _flow_lines(sections: list[tuple[str, list[tuple[str, Any]]]], width: float) -> list[tuple[str, float, bool, Any, float]]:
    """(text, size, bold, colour, indent) lines of every section, wrapped to a column's width (nothing cut)."""
    out: list[tuple[str, float, bool, Any, float]] = []
    for title, items in sections:
        if not items:
            continue
        out.append((title, 8.4, True, NAVY, 0.0))
        for text, colour in items:
            for n, line in enumerate(wrap(text, "Sans", FLOW_PT, width - (6 if text.startswith("  ") else 0), 1000)):
                out.append((line, FLOW_PT, False, colour, 8.0 if n or text.startswith("  ") else 0.0))
        out.append(("", FLOW_PT, False, NAVY, 0.0))
    return out


def _flow(lines: list[Any], first_h: float, page_h: float, cols: int = 3) -> list[list[list[Any]]]:
    """Lines into newspaper columns: the first page's columns are `first_h` tall (under the table), the next ones
    full height. A section title never ends a column."""
    pages: list[list[list[Any]]] = []
    i, h = 0, first_h
    while i < len(lines):
        page_h_now = h
        page: list[list[Any]] = []
        # the columns of a page that holds the rest are balanced, not one long column beside empty ones
        fits = int(h // FLOW_LH)
        per = min(fits, max(math.ceil((len(lines) - i) / cols) + 2, 6)) if (len(lines) - i) <= fits * cols else fits
        for _ in range(cols):
            col: list[Any] = []
            used = 0.0
            while i < len(lines) and used + FLOW_LH <= h and len(col) < per:
                col.append(lines[i])
                used += FLOW_LH
                i += 1
            if col and col[-1][2] and i < len(lines):  # a title alone at the bottom moves on
                col.pop()
                i -= 1
            page.append(col)
        pages.append(page)
        h = page_h
        if not any(page) and page_h_now >= page_h and i < len(lines):  # a line taller than a page: never loop forever
            i += 1
    return pages or [[[], [], []]]


def schedule_plan(rows: list[dict[str, Any]], flow_lines: list[Any]) -> list[dict[str, Any]]:
    """The schedule section's pages: the table (as many rows as fit), then the details flowing under it and onto
    further pages. Planned before drawing, so the document's page count is known first."""
    full = int((_SCHED_TOP - 14 - _SCHED_BOTTOM) // SCHED_ROW_H)
    plan: list[dict[str, Any]] = []
    i = 0
    while True:
        rest = len(rows) - i
        take = min(rest, full)
        below = _SCHED_TOP - 14 - take * SCHED_ROW_H - 18 - _SCHED_BOTTOM
        plan.append({"rows": (i, i + take), "flow_h": below if i + take >= len(rows) else 0.0})
        i += take
        if i >= len(rows):
            break
    flows = _flow(flow_lines, max(0.0, plan[-1]["flow_h"]), _SCHED_TOP - _SCHED_BOTTOM)
    if flows and not any(flows[0]) and len(flows) > 1:  # no room under the table: start on a page of its own
        flows = flows[1:]
        plan[-1]["flow"] = []
        for f in flows:
            plan.append({"rows": (0, 0), "flow_h": _SCHED_TOP - _SCHED_BOTTOM, "flow": f})
    else:
        plan[-1]["flow"] = flows[0]
        for f in flows[1:]:
            plan.append({"rows": (0, 0), "flow_h": _SCHED_TOP - _SCHED_BOTTOM, "flow": f})
    return plan


def schedule_section(task: dict[str, Any], wo: dict[str, Any], meta: dict[str, Any], schedule: list[dict[str, Any]], mats: list[dict[str, Any]],
                     mat_of: dict[str, str], specs: list[dict[str, Any]], spec_text: list[str], requested: dict[str, float], measured: dict[str, float],
                     family: str, lang: Lang) -> dict[str, Any]:
    """Everything the schedule pages print, and their plan. Every row with its own material (or "to be confirmed"),
    materials by where they come from, the readiness and the customer's words in full."""
    T = L[lang]
    spec = task.get("spec") or {}
    ready = readiness(spec, wo, meta, schedule, mats, mat_of, specs, requested, measured, T)
    by_source: dict[str, list[tuple[str, Any]]] = {"chosen": [], "model": [], "missing": []}
    for m in mats:
        src = "chosen" if m.get("source") == "chosen" else "model" if m.get("source") == "model" else "missing"
        facts = " · ".join(f"{k}: {v}" for k, v in m.get("facts") or [] if v)
        note = f" ({T['m_appearance']})" if src != "chosen" and m.get("texture") else ""
        by_source[src].append((f"{m['ref']} {m['name']} — {_refs(m['refs'], 12)}", NAVY))
        if facts or note:
            by_source[src].append((f"  {facts}{note}", MUTED))
    no_mat = [r["ref"] for r in manufacturing_rows(schedule) if r.get("ref") not in mat_of]
    if no_mat:
        by_source["missing"].append((f"{_refs(no_mat, 20)} — {T['mat_none']}", AMBER))
    status = T[{"ready": "st_ready", "confirm": "st_confirm", "verified": "st_verified"}[ready["status"]]]
    note = (task.get("description") or "").strip()
    width = (PW - 2 * MARGIN - 2 * 14) / 3
    sections = [
        (T["specs"], [(line, NAVY) for line in spec_text]),
        (f"{T['materials']} — {T['src_chosen']}", by_source["chosen"]),
        (f"{T['materials']} — {T['src_model']}", by_source["model"]),
        (f"{T['materials']} — {T['src_missing']}", by_source["missing"]),
        (f"{T['ready_title']}: {status}", [(line, MUTED if line == T["is_hidden"] else NAVY) for line in ready["lines"]]),
        (T["requirements"], [(note or T["none"], NAVY if note else MUTED)]),
    ]
    lines = _flow_lines(sections, width)
    return {"ready": ready, "status": status, "lines": lines, "width": width, "plan": schedule_plan(schedule, lines), "family": family}


def draw_schedule_pages(c: Canvas, sh: Sheet, section: dict[str, Any], schedule: list[dict[str, Any]], quantity: int, mats: list[dict[str, Any]], mat_of: dict[str, str],
                        lang: Lang, T: dict[str, str], title: str, ref: str, first_page: int, total: int, report: dict[str, Any]) -> None:
    """The component schedule (ID, component, quantity per item and in total, labelled sizes, material), then the
    construction details, the materials by source, the readiness and the customer's requirements, on as many pages
    as they need: never cut, never shrunk below reading size."""
    names = {m["ref"]: m for m in mats}
    full = (MARGIN, MARGIN, PW - 2 * MARGIN, PH - 2 * MARGIN)
    W = full[2]
    for n, page in enumerate(section["plan"]):
        page_no = first_page + n
        hy = PH - MARGIN - 22
        c.setFillColor(AMBER)
        c.rect(MARGIN, PH - MARGIN - 1.4, W, 1.4, stroke=0, fill=1)
        head = (MARGIN, hy, W, 20)
        sh.text(head, 0, hy + 4, T["sched_title"] if n == 0 else T["sched_cont"], 12, bold=True, color=NAVY, width=W * 0.5)
        sh.text(head, W * 0.52, hy + 5, f"{ref} · {title}", 8, color=MUTED, width=W * 0.36)
        gen = f"{page_no} / {total}"
        sh.text(head, W - pdfmetrics.stringWidth(gen, "Sans-Bold", 9), hy + 4, gen, 9, bold=True, color=NAVY)
        fam = f"{T['family']}: {T['fam_' + section['family']]}  ·  {T['qty']}: {quantity} {T['pcs']}  ·  {T['ready_title']}: {section['status']}"
        sh.text(full, 0, _SCHED_TOP + 4, fam, 8.2, bold=True, color=AMBER if section["ready"]["blocking"] else TEAL, width=W)
        y = _SCHED_TOP - 10
        start, end = page["rows"]
        if end > start:
            x = 0.0
            for key, frac in SCHED_COLS:
                sh.text(full, x, y, T[key], 7.4, bold=True, color=MUTED, width=frac * W - 6)
                x += frac * W
            for row in schedule[start:end]:
                y -= SCHED_ROW_H
                c.setStrokeColor(LINE)
                c.setLineWidth(0.5)
                c.line(MARGIN, y + SCHED_ROW_H - 3, MARGIN + W, y + SCHED_ROW_H - 3)
                per = int(row.get("quantity") or 1)
                mref = mat_of.get(row.get("ref") or "")
                mat = f"{mref} {names[mref]['name']}" if mref in names else ("—" if row.get("kind") == "hardware" else T["tbc"])
                values = (str(row.get("ref") or ""), shop_name(row, lang, section["family"]), str(per), str(per * quantity), size_text(row, T, (names.get(mref or "") or {}).get("thickness_mm")), mat)
                x = 0.0
                for (key, frac), text in zip(SCHED_COLS, values):
                    colour = AMBER if text == T["tbc"] else GOLD_REF if key == "c_id" else NAVY
                    sh.text(full, x, y, text, SCHED_PT, bold=key in ("c_id", "c_part"), color=colour, width=frac * W - 6)
                    x += frac * W
            report.setdefault("schedule_rows_drawn", []).extend(r.get("ref") for r in schedule[start:end])
            y -= 18
        else:
            y = _SCHED_TOP - 4
        col_w = section["width"]
        for k, col in enumerate(page.get("flow") or []):
            cx = k * (col_w + 14)
            yy = y
            for text, size, bold, colour, indent in col:
                if text:
                    sh.text(full, cx + indent, yy, text, size, bold=bold, color=colour, width=col_w - indent)
                yy -= FLOW_LH
        report.setdefault("flow_drawn", []).extend(t for col in page.get("flow") or [] for t, *_ in col if t)
        c.showPage()


ROOM_T: dict[str, dict[str, str]] = {
    "en": {"title": "Room Work Order", "pieces": "Pieces to make", "piece": "Piece", "qty": "Qty", "size": "W × D × H (cm)", "more": "and {n} more"},
    "ar": {"title": "طلب تنفيذ غرفة", "pieces": "القطع المطلوب تنفيذها", "piece": "القطعة", "qty": "الكمية", "size": "ع × ع × ا (سم)", "more": "و{n} أخرى"},
}


def trimmed(image: bytes, pad: float = 0.02) -> bytes:
    """The picture cropped to what is in it: the border of the background colour (a corner's) taken off, a small
    margin kept. Unchanged when it is all background or cannot be read."""
    try:
        from PIL import ImageChops
        im = Image.open(io.BytesIO(image)).convert("RGB")
        bg = Image.new("RGB", im.size, im.getpixel((0, 0)))
        box = ImageChops.difference(im, bg).convert("L").point(lambda v: 255 if v > 18 else 0).getbbox()
        if not box:
            return image
        w, h = im.size
        px, py = int(w * pad), int(h * pad)
        box = (max(0, box[0] - px), max(0, box[1] - py), min(w, box[2] + px), min(h, box[3] + py))
        if (box[2] - box[0]) * (box[3] - box[1]) >= 0.97 * w * h:
            return image
        out = io.BytesIO()
        im.crop(box).save(out, "PNG")
        return out.getvalue()
    except Exception:  # noqa: BLE001 - a picture that cannot be read is drawn as it came
        return image


def draw_room_page(c: Canvas, task: dict[str, Any], lang: Lang, picture: bytes | None, rows: list[dict[str, Any]], page_no: int, total: int,
                   customer: str | None = None) -> list[str]:
    """A room request's first page: the whole room, tightly framed and large; the request's reference, customer,
    delivery date and the room's TOTAL budget (once: never repeated as a piece's own); every piece to make by its
    readable name, with its quantity, overall size, the pages of its work order and its readiness. Returns what the
    page says (for checks)."""
    T, R = L[lang], ROOM_T[lang]
    sh = Sheet(c, lang == "ar")
    full = (MARGIN, MARGIN, PW - 2 * MARGIN, PH - 2 * MARGIN)
    W = full[2]
    top = PH - MARGIN
    c.setFillColor(AMBER)
    c.rect(MARGIN, top - 1.6, W, 1.6, stroke=0, fill=1)
    logo(c, sh.xbox(full, 0, 80), top - 32, size=18)
    sh.text(full, 92, top - 18, R["title"], 13, bold=True, color=NAVY, width=360)
    sh.text(full, 92, top - 32, f"{T['room_ref']} #{str(task.get('id', ''))[:8].upper()}   ·   {T['date']} {_date(task.get('created_at'))}", 7.4, color=MUTED, width=360)
    sh.text(full, 0, top - 54, readable_title(str(task.get("title") or "")), 15, bold=True, color=NAVY, width=W)
    facts = [f"{T['customer']}: {customer}"] if customer else []
    facts += [f"{T['location']}: {task['location']}"] if task.get("location") else []
    facts += [f"{T['deadline']}: {_date(task.get('deadline'))}"] if task.get("deadline") else []
    if task.get("budget_max"):
        low = task.get("budget_min")
        money = f"{_money(low, lang)} – {_money(task['budget_max'], lang)}" if low and low != task["budget_max"] else _money(task["budget_max"], lang)
        facts.append(f"{T['total_budget']}: {money}")
    if facts:
        sh.text(full, 0, top - 68, "  ·  ".join(facts), 8.4, color=NAVY, width=W)

    # the room large; beside it one card per piece: its number, name, quantity, size, pages and readiness
    body_top, body_bottom = top - 80, MARGIN + 18
    n = len(rows)
    cols = 1 if n <= 8 else 2
    list_w = 236.0 * cols + 8 * (cols - 1)
    pic_w = W - list_w - 12
    pic_h = body_top - body_bottom
    shot = trimmed(picture) if picture else None
    if shot:  # the frame takes the picture's own shape (never an empty band above and below it)
        iw, ih = Image.open(io.BytesIO(shot)).size
        pic_h = min(pic_h, (pic_w - 6) * ih / iw + 6)
    pic = (sh.xbox(full, 0, pic_w), body_top - pic_h, pic_w, pic_h)
    c.setStrokeColor(LINE)
    c.setLineWidth(0.7)
    c.roundRect(*pic, 4, stroke=1, fill=0)
    if shot:
        c.drawImage(ImageReader(io.BytesIO(shot)), pic[0] + 3, pic[1] + 3, pic[2] - 6, pic[3] - 6, preserveAspectRatio=True, anchor="c", mask="auto")
    lst = (sh.xbox(full, W - list_w, list_w), body_bottom, list_w, body_top - body_bottom)
    sh.text(lst, 0, body_top - 14, R["pieces"], 12, bold=True, color=NAVY, width=list_w)
    card_h, gap = 52.0, 6.0
    per_col = max(1, int((body_top - 24 - body_bottom + gap) // (card_h + gap)))
    shown = rows if n <= per_col * cols else rows[: per_col * cols - 1]
    card_w = (list_w - 8 * (cols - 1)) / cols
    for i, row in enumerate(shown, 1):
        col, k = divmod(i - 1, per_col)
        box = (sh.xbox(lst, col * (card_w + 8), card_w), body_top - 24 - (k + 1) * card_h - k * gap, card_w, card_h)
        cx, cy, cw, ch = box
        c.setStrokeColor(LINE)
        c.setLineWidth(0.7)
        c.roundRect(cx, cy, cw, ch, 4, stroke=1, fill=0)
        nx = sh.xbox(box, 8, 22) + 11
        c.setFillColor(AMBER)
        c.circle(nx, cy + ch - 17, 10, stroke=0, fill=1)
        c.setFillColor(NAVY)
        c.setFont("Sans-Bold", 11)
        c.drawCentredString(nx, cy + ch - 21, str(i))
        qty = f"×{row.get('qty') or 1}"
        sh.text(box, 36, cy + ch - 20, readable_title(str(row.get("title") or "")), 10.5, bold=True, color=NAVY, width=cw - 80)
        sh.text(box, cw - 8 - pdfmetrics.stringWidth(qty, "Sans-Bold", 11), cy + ch - 20, qty, 11, bold=True, color=NAVY)
        size = row.get("size") or {}
        dims = " × ".join(num(size[k_] * 100) for k_ in ("width", "depth", "height") if size.get(k_))
        first, last = row.get("pages") or (None, None)
        pages = (f"{first}–{last}" if last and last != first else str(first)) if first else ""
        bits = [f"{dims} {T['cm']}" if dims else "", T["page_n"].format(pages=pages) if pages else ""]
        sh.text(box, 36, cy + 20, "  ·  ".join(b for b in bits if b), 9, color=NAVY, width=cw - 44)
        sh.text(box, 36, cy + 8, str(row.get("status") or ""), 8.4, bold=True, color=TEAL if row.get("ready") else AMBER, width=cw - 44)
    if len(shown) < n:
        sh.text(lst, 0, body_bottom + 2, R["more"].format(n=n - len(shown)), 8.4, color=MUTED, width=list_w)
    label = f"{page_no} / {total}"
    sh.text(full, 0, MARGIN + 2, label, 8, bold=True, color=NAVY)
    c.showPage()
    return sh.log
