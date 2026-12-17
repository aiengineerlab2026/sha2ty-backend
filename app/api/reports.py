"""The carpenter work order of an implementation request (services/work_order.py), for whoever may see the request:
its customer, the vendors it is open to (or who made an offer), and admins. A room request's report holds every
piece on one page of one PDF."""

from __future__ import annotations

from typing import Annotated, Any, Literal
from uuid import UUID

import asyncio
import io
import json
import re
from urllib.parse import urlparse

import httpx
from PIL import Image
from fastapi import APIRouter, Header, HTTPException, Query, Request, status
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool

from pydantic import BaseModel
from reportlab.pdfgen.canvas import Canvas

from app.api.admin import token_valid
from app.api.designs import Designs, User
from app.api.marketplace import DesignViews, check_views, spec_from_version
from app.core.config import get_settings

from app.services import report_photos, work_order
from app.services.auth import service_headers, user_id_from_bearer
from app.services.cdn import file_prefixes

router = APIRouter(prefix="/api/tasks", tags=["requests"])
design_report_router = APIRouter(prefix="/api/designs", tags=["designs"])
MAX_PICTURE = 24 * 1024 * 1024  # the parts sheet of a model with many parts is the largest picture


async def _rows(client: httpx.AsyncClient, path: str) -> list[dict[str, Any]]:
    settings = get_settings()
    try:
        response = await client.get(f"{settings.supabase_url.rstrip('/')}/rest/v1/{path}", headers=service_headers(settings))
    except httpx.HTTPError as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "Could not read the request.") from exc
    if response.status_code >= 400:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "Could not read the request.")
    return response.json()


def may_see(task: dict[str, Any], user_id: str, vendor: dict[str, Any] | None, bids: list[dict[str, Any]]) -> bool:
    """The customer; an approved vendor it is open to (published, open or theirs alone) or who made an offer."""
    if task.get("customer_id") == user_id:
        return True
    if not vendor or vendor.get("status", "approved") != "approved":
        return False
    if any(b.get("vendor_id") == user_id for b in bids):
        return True
    return task.get("status") == "published" and (task.get("audience") != "vendor_exclusive" or task.get("exclusive_vendor_id") == user_id)


async def _picture(client: httpx.AsyncClient, url: str | None) -> bytes | None:
    """A picture of the model (its thumbnail, a view), only from the platform's own storage (never an arbitrary URL)."""
    if not url or not url.startswith(file_prefixes(get_settings())) or ".." in url:
        return None
    try:
        response = await client.get(url, timeout=15)
    except httpx.HTTPError:
        return None
    return response.content if response.status_code < 400 and len(response.content) <= MAX_PICTURE else None


async def _drawing(client: httpx.AsyncClient, url: str | None, attempts: int = 2) -> bytes:
    """A picture the work order cannot go out without (a view, a component drawing): read again once before failing."""
    for _ in range(attempts):
        image = await _picture(client, url)
        if image:
            return image
    raise HTTPException(status.HTTP_502_BAD_GATEWAY, "Could not read the model drawings for this work order. Try again.")


async def _customer(client: httpx.AsyncClient, user_id: str | None) -> str | None:
    """The name of who made the request (their account's name; no email), None when it cannot be read."""
    settings = get_settings()
    if not user_id:
        return None
    try:
        response = await client.get(f"{settings.supabase_url.rstrip('/')}/auth/v1/admin/users/{user_id}", headers=service_headers(settings))
    except httpx.HTTPError:
        return None
    meta = (response.json().get("user_metadata") or {}) if response.status_code < 400 else {}
    return (meta.get("full_name") or meta.get("name") or "").strip() or None


class ReportBody(BaseModel):
    """Pictures made by whoever downloads, for this report only (the request's own are older): never stored here."""

    views: DesignViews


@router.post("/{task_id}/report")
async def report_with_views(
    task_id: UUID,
    body: ReportBody,
    request: Request,
    lang: Annotated[Literal["ar", "en"], Query()] = "ar",
    page: Annotated[str | None, Query(max_length=300)] = None,
    authorization: Annotated[str | None, Header()] = None,
    x_admin_token: Annotated[str | None, Header()] = None,
) -> Response:
    check_views(body.views)
    return await _report(task_id, request, lang, authorization, x_admin_token, body.views.model_dump(), page)


@router.get("/{task_id}/report")
async def report(
    task_id: UUID,
    request: Request,
    lang: Annotated[Literal["ar", "en"], Query()] = "ar",
    page: Annotated[str | None, Query(max_length=300)] = None,
    authorization: Annotated[str | None, Header()] = None,
    x_admin_token: Annotated[str | None, Header()] = None,
) -> Response:
    return await _report(task_id, request, lang, authorization, x_admin_token, page=page)


def page_link(page: str | None, task_id: UUID) -> str | None:
    """The request's own page on the site the reader downloads from (the QR on the work order), when it really is
    that page: http(s), the path /tasks/<this id>, nothing else. Opening it still needs the reader's own sign-in."""
    if not page or len(page) > 300:
        return None
    url = urlparse(page)
    ok = url.scheme in ("https", "http") and url.netloc and url.path.rstrip("/") == f"/tasks/{task_id}" and not url.query and not url.fragment
    return page if ok and (url.scheme == "https" or url.hostname in ("localhost", "127.0.0.1")) else None


async def _report(task_id: UUID, request: Request, lang: Literal["ar", "en"], authorization: str | None, x_admin_token: str | None, views_now: dict[str, Any] | None = None,
                  page: str | None = None) -> Response:
    """The one-page work order for whoever may see the request (customer, its vendors, admins); `views_now`: drawings
    made just now from the request's own frozen model (newer than its stored ones)."""
    client: httpx.AsyncClient = request.app.state.auth_http
    task, trusted = await _seen_task(client, task_id, authorization, x_admin_token)
    design = (task.get("spec") or {}).get("design") or {}
    if views_now and design:
        design["views"] = views_now
    customer = await _customer(client, task.get("customer_id")) if trusted else None
    inputs = await _order_inputs(client, request, task)
    pdf, _ = await run_in_threadpool(lambda: _build(task, lang, inputs, customer, page_link(page, task_id)))
    return Response(pdf, media_type="application/pdf", headers={
        "Content-Disposition": f'attachment; filename="sha2ty-work-order-{str(task_id)[:8]}.pdf"',
        "Cache-Control": "no-store",
    })


async def _seen_task(client: httpx.AsyncClient, task_id: UUID, authorization: str | None, x_admin_token: str | None) -> tuple[dict[str, Any], bool]:
    """The request, for whoever may see it (else 404, not 403: it stays unseen), and whether the reader may see who
    asked: the customer, admins, and the vendor whose offer was accepted."""
    admin = bool(x_admin_token and token_valid(x_admin_token, get_settings()))
    user_id = None if admin else await user_id_from_bearer(authorization, get_settings(), client)
    task = (await _rows(client, f"freelance_tasks?id=eq.{task_id}&select=*") or [None])[0]
    bids = await _rows(client, f"task_bids?task_id=eq.{task_id}&select=vendor_id,status") if task else []
    if not task:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Request not found.")
    if not admin:
        vendor = (await _rows(client, f"vendors?id=eq.{user_id}&select=id,status") or [None])[0]
        if not may_see(task, user_id, vendor, bids):
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Request not found.")
    trusted = admin or task.get("customer_id") == user_id or any(b.get("vendor_id") == user_id and b.get("status") == "accepted" for b in bids)
    return task, trusted


FETCHES = 8  # storage reads in flight for one report
ROOM_PIECES = 3  # room pieces read at once (each with its own FETCHES)


async def _gather(n: int, jobs: list[Any]) -> list[Any]:
    """Run coroutines with at most `n` in flight, results in order."""
    gate = asyncio.Semaphore(n)

    async def one(job: Any) -> Any:
        async with gate:
            return await job
    return await asyncio.gather(*(one(j) for j in jobs))


async def _order_inputs(client: httpx.AsyncClient, request: Request, task: dict[str, Any], ai: bool = True) -> dict[str, Any]:
    """What one model's work order is drawn from: its views, drawings, appearance picture, textures and the source
    model's own materials (read once, however many times it is drawn). Reads run in parallel (FETCHES at once).
    `ai=False` (a room's report): the model's own render is its appearance, never a generated picture."""
    design = (task.get("spec") or {}).get("design") or {}
    meta = design.get("views") or {}
    work = meta.get("work_order") or {}
    images: dict[str, bytes] = {}
    if work:
        # The work order's own drawings and each component drawn in place: every one must be read (a page never
        # goes out with a view missing, and never swaps a component's picture for a generic diagram).
        wanted: list[str] = []
        for item in work.get("views") or []:
            if item.get("url"):
                wanted.append(item["url"])
        for comp in work.get("components") or []:
            if comp.get("url"):
                wanted.append(comp["url"])
            for view in comp.get("views") or []:
                if isinstance(view, dict) and view.get("url"):
                    wanted.append(view["url"])
        wanted = list(dict.fromkeys(wanted))
        images.update(zip(wanted, await _gather(FETCHES, [_drawing(client, u) for u in wanted])))
        views = work["views"]
        render = await _picture(client, work.get("appearance_url"))
    else:
        # An older capture: its two pictures (their dimensions drawn in), and the model's thumbnail for its look.
        views = []
        for key, url in (("closed", meta.get("closed_url")), ("open", meta.get("open_url"))):
            image = await _picture(client, url) if url and meta.get("version", 1) >= LEGACY_VIEWS else None
            if image:
                w, h = Image.open(io.BytesIO(image)).size
                images[url] = image
                views.append({"key": key, "url": url, "width": w, "height": h, "title": LEGACY_TITLES[key], "dims": []})
        render = await _picture(client, design.get("thumbnail_url"))
    if ai:
        picture, generated = await report_photos.appearance(render, get_settings(), request.app.state.openai_http)
    else:
        picture, generated = render, False
    urls = list({m.get("mapUrl") for m in design.get("materials") or [] if m.get("mapUrl")})
    found, model_materials = await asyncio.gather(_gather(FETCHES, [_picture(client, u) for u in urls]),
                                                  _model_materials(client, (design.get("source") or {}).get("model_id")))
    textures = {u: image for u, image in zip(urls, found) if image}
    return {"views": views, "images": images, "appearance": picture, "appearance_ai": generated, "textures": textures, "model_materials": model_materials}


def _build(task: dict[str, Any], lang: Literal["ar", "en"], inputs: dict[str, Any], customer: str | None, page_url: str | None, **more: Any) -> tuple[bytes, dict[str, Any]]:
    """work_order.build on fetched inputs; 409 when the component drawings are missing (the browser makes them again)."""
    try:
        return work_order.build(task, lang, **inputs, customer=customer, page_url=page_url, **more)
    except work_order.MissingDrawings as exc:
        # The browser makes the drawings again from the request's saved model and sends them (ReportButton).
        raise HTTPException(status.HTTP_409_CONFLICT, {"code": "component_drawings_missing", "refs": list(exc.args[0]),
                                                       "message": "The component drawings of this request are incomplete."}) from exc


async def _model_materials(client: httpx.AsyncClient, model_id: str | None) -> dict[str, dict[str, Any]]:
    """The source model's own material record per part (its category, finish and colour from its photo reading):
    what the order says where the customer chose nothing. Empty when it cannot be read (never a failed report)."""
    if not model_id or not re.fullmatch(r"[0-9a-fA-F-]{36}", str(model_id)):
        return {}
    try:
        rows = await _rows(client, f"models?id=eq.{model_id}&select=components")
    except HTTPException:
        return {}
    doc = (rows[0].get("components") if rows else None) or {}
    if not isinstance(doc, dict):
        return {}
    analysis = doc.get("analysis") if isinstance(doc.get("analysis"), dict) else {}
    reading = {c.get("id"): c for c in analysis.get("components") or [] if isinstance(c, dict) and c.get("id")}
    out: dict[str, dict[str, Any]] = {}
    for comp in doc.get("components") or []:
        if not isinstance(comp, dict) or not comp.get("id"):
            continue
        # A generated GLB stores `material` as the glTF material index, not a record.
        raw = comp.get("material")
        mat = raw if isinstance(raw, dict) else {}
        seen = reading.get(comp.get("analysisId") or comp.get("id")) or {}
        if not isinstance(seen, dict):
            seen = {}
        cls = mat.get("class") or seen.get("materialClass")
        if cls in (None, "other", "generated"):
            continue
        # the reading's own colour for the design's intent (a photo sample carries the room's light)
        out[comp["id"]] = {"class": cls, "finish": seen.get("finish"), "color": seen.get("color") or mat.get("color"),
                           "group": mat.get("group") if mat.get("group") != comp["id"] else None}
    return out


LEGACY_VIEWS = 2  # older captures with numbered markers instead of dimensions are never shown
LEGACY_TITLES = {"closed": {"ar": "المنظر المغلق", "en": "Closed view"}, "open": {"ar": "المنظر المفتوح", "en": "Opened view"}}


# ---- room requests: one work order per piece, in one PDF -------------------------------------------------------

def piece_item(p: dict[str, Any], saved: dict[str, Any] | None = None) -> dict[str, Any]:
    """A room's placed piece (floor_plans.items, camelCase) as a design's item, the same way the browser builds it
    for the drawings (lib/designs/roomReport.ts): its file, its size in the room, its parts and the customer's
    materials on them. `saved`: the customised design's own item (My designs) the piece was placed from: its
    materials are the carpenter's (board, thickness, finish), not only the colours the planner keeps."""
    names = p.get("partNames") or {}
    doc = p.get("partDocument") or {"components": [{"id": k, "name": v, "editable": False} for k, v in names.items()]}
    catalog = p.get("catalogSize") or {}
    return {
        "source": {"model_id": p.get("modelId"), "title": p.get("title") or "", "glb_url": p.get("glbUrl"),
                   "width_m": catalog.get("width"), "height_m": catalog.get("height"), "depth_m": catalog.get("depth")},
        "dimensions": {"width": p.get("width_m"), "height": p.get("height_m"), "depth": p.get("depth_m")},
        "components": doc,
        "material_edits": {**(p.get("materialEdits") or {}), **((saved or {}).get("material_edits") or {})},
        "removed_parts": p.get("removedParts") or (saved or {}).get("removed_parts") or [],
    }


async def _saved_item(client: httpx.AsyncClient, p: dict[str, Any], owner: str | None) -> dict[str, Any] | None:
    """The customised design version a piece was placed from, when the request's customer owns it (never someone
    else's design); None for a catalogue piece or when it cannot be read (the planner's colours still go out)."""
    design, number = p.get("designId"), p.get("designVersion")
    if not owner or not design or not re.fullmatch(r"[0-9a-fA-F-]{36}", str(design)) or not isinstance(number, int):
        return None
    try:
        mine = await _rows(client, f"designs?id=eq.{design}&owner_id=eq.{owner}&select=id")
        rows = await _rows(client, f"design_versions?design_id=eq.{design}&number=eq.{number}&select=data") if mine else []
    except HTTPException:
        return None
    return ((rows[0].get("data") or {}).get("item") if rows else None) or None


# Not the carpenter's: lights (as the catalogue recognises them, lib/plan/categories.ts) and appliances.
NOT_MADE = {"door", "lighting", "ceiling_light", "air_conditioner", "tv"}
LIGHT_WORDS = re.compile(r"lamp|light|lantern|neon|chandelier|pendant|أباجورة|اباجورة|ابجورة|أباجوره|مصباح|لمبة|إضاءة|اضاءة|كشاف|فانوس|نيون|نجفة", re.I)


def room_pieces(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The room's pieces a carpenter makes, identical ones together (same model, file, size and materials): each
    {"ids": [instance ids], "item": the placed piece}. Doors, lights, appliances and pieces without a 3D file are
    left out."""
    groups: dict[str, dict[str, Any]] = {}
    for p in items:
        if p.get("category") in NOT_MADE or LIGHT_WORDS.search(str(p.get("title") or "")) or not p.get("glbUrl") or not p.get("instanceId"):
            continue
        key = json.dumps([p.get("modelId"), p.get("glbUrl"), p.get("width_m"), p.get("height_m"), p.get("depth_m"),
                          p.get("materialEdits") or {}, p.get("removedParts") or []], sort_keys=True)
        groups.setdefault(key, {"ids": [], "item": p})["ids"].append(p["instanceId"])
    return list(groups.values())


class RoomReportBody(BaseModel):
    """Each piece's drawings, made in the browser from its file, keyed by one of its instance ids; the whole room's
    picture (uploaded to Sha2ty first) for the room's page, when the browser could take one."""

    views: dict[str, DesignViews]
    room_url: str | None = None


@router.post("/{task_id}/room-report")
async def room_report(
    task_id: UUID,
    body: RoomReportBody,
    request: Request,
    lang: Annotated[Literal["ar", "en"], Query()] = "ar",
    page: Annotated[str | None, Query(max_length=300)] = None,
    authorization: Annotated[str | None, Header()] = None,
    x_admin_token: Annotated[str | None, Header()] = None,
) -> Response:
    """A room request's report: each piece's work order (its drawings, dimensions and materials, as a single model's
    request has it), one after another in one PDF. The pieces come from the request's own floor plan, never from the
    body; only their drawings do, checked like every request's."""
    if len(body.views) > 60:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Too many pieces.")
    for views in body.views.values():
        check_views(views)
    client: httpx.AsyncClient = request.app.state.auth_http
    task, trusted = await _seen_task(client, task_id, authorization, x_admin_token)
    plan = (await _rows(client, f"floor_plans?id=eq.{task['plan_id']}&select=items") or [None])[0] if task.get("plan_id") else None
    pieces = room_pieces((plan or {}).get("items") or [])
    if not pieces:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "This request has no room pieces with a 3D file.")
    missing = [p["ids"][0] for p in pieces if not any(i in body.views for i in p["ids"])]
    if missing:
        raise HTTPException(status.HTTP_409_CONFLICT, {"code": "piece_drawings_missing", "ids": missing, "message": "The drawings of some pieces are missing."})
    customer = await _customer(client, task.get("customer_id")) if trusted else None
    saved = await asyncio.gather(*(_saved_item(client, p["item"], task.get("customer_id")) for p in pieces))
    tasks = []
    for piece, kept in zip(pieces, saved):
        views = next(body.views[i] for i in piece["ids"] if i in body.views)
        item = piece_item(piece["item"], kept)
        spec = spec_from_version({"id": piece["ids"][0], "title": item["source"]["title"]}, {"id": piece["ids"][0], "number": 1, "data": {"item": item}})
        spec["design"]["views"] = views.model_dump()
        # the room's budget is the whole room's: never printed as each piece's own; each placed piece is one item
        tasks.append({**task, "title": work_order.readable_title(item["source"]["title"] or task.get("title") or ""), "budget_min": None, "budget_max": None,
                      "spec": {**spec, "quantity": 1}, "_count": len(piece["ids"])})
    picture_job = _picture(client, body.room_url) if body.room_url else asyncio.sleep(0, None)
    inputs, picture = await asyncio.gather(room_inputs(client, request, tasks), picture_job)
    orders = list(zip(tasks, inputs))
    rows = [{"title": t["title"], "qty": t["_count"], "size": t["spec"]["design"].get("dimensions")} for t in tasks]
    room = {"task": task, "picture": picture, "rows": rows}
    pdf = await run_in_threadpool(lambda: room_pdf(orders, lang, customer, page_link(page, task_id), room))
    return Response(pdf, media_type="application/pdf", headers={
        "Content-Disposition": f'attachment; filename="sha2ty-room-{str(task_id)[:8]}.pdf"',
        "Cache-Control": "no-store",
    })


async def room_inputs(client: httpx.AsyncClient, request: Request, tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each room piece's inputs, ROOM_PIECES at once, without generated pictures (the piece's own render)."""
    return await _gather(ROOM_PIECES, [_order_inputs(client, request, t, ai=False) for t in tasks])


def _plan(task: dict[str, Any], lang: Literal["ar", "en"], inputs: dict[str, Any], **more: Any) -> dict[str, Any]:
    """work_order.plan_order on fetched inputs; 409 when a piece's component drawings are missing."""
    try:
        return work_order.plan_order(task, lang, **inputs, **more)
    except work_order.MissingDrawings as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, {"code": "component_drawings_missing", "refs": list(exc.args[0]),
                                                       "message": "The component drawings of this request are incomplete."}) from exc


def room_pdf(orders: list[tuple[dict[str, Any], dict[str, Any]]], lang: Literal["ar", "en"], customer: str | None, page_url: str | None, room: dict[str, Any] | None = None,
             log: list[Any] | None = None) -> bytes:
    """The room's report in one PDF: a page for the whole room when there is one (`room`: the request, the room's
    picture and its pieces' rows), then ONE page for every placed piece (its views, its compact component table,
    its materials): N pieces, N + 1 pages. Identical pieces (an order's task "_count") are each their own page,
    "name · k/n", drawn from one plan and one set of drawings."""
    plans = [_plan(task, lang, inputs, one_page=True) for task, inputs in orders]
    counts = [int(task.get("_count") or 1) for task, _ in orders]
    start = 2 if room else 1
    spans = []
    for n in counts:
        spans.append((start, start + n - 1))
        start += n
    total = start - 1
    out = io.BytesIO()
    canvas = work_order.A3Canvas(out, pageCompression=1)  # A3: the drawings and their sizes printed larger
    canvas.setTitle(f"Sha2ty: {(room or {}).get('task', {}).get('title') or ''}")
    canvas.setAuthor("Sha2ty")
    if room:
        T = work_order.L[lang]
        rows = []
        for row, p, span in zip(room["rows"], plans, spans):
            ready = p["ready"]
            status = T[{"ready": "st_ready", "confirm": "st_confirm", "verified": "st_verified"}[ready["status"]]]
            rows.append({**row, "pages": span, "status": status, "ready": ready["status"] in ("ready", "verified")})
        said = work_order.draw_room_page(canvas, room["task"], lang, room.get("picture"), rows, 1, total, customer)
        if log is not None:
            log.append({"room": said, "rows": rows})
    for (task, inputs), plan, n, (first, _last) in zip(orders, plans, counts, spans):
        for k in range(n):
            one = {**task, "title": f"{task['title']} · {k + 1}/{n}"} if n > 1 else task
            _, report = work_order.build(one, lang, **inputs, customer=customer, page_url=page_url, canvas=canvas, pages=(first + k, total), plan=plan)
            if log is not None:  # what each piece's page says (for checks)
                log.append(report)
    canvas.save()
    return out.getvalue()


@design_report_router.post("/{design_id}/report")
async def design_report(
    design_id: UUID,
    body: ReportBody,
    request: Request,
    user_id: User,
    store: Designs,
    lang: Annotated[Literal["ar", "en"], Query()] = "ar",
) -> Response:
    """The carpenter work order for a saved customised model, without publishing a request."""
    design = await store.get_design(design_id, user_id)
    if design.get("kind") != "item":
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Reports are for a furniture model, not a room.")
    if not design.get("current_version_id"):
        raise HTTPException(status.HTTP_409_CONFLICT, "Save the design first.")
    check_views(body.views)
    version = await store.version(design_id, version_id=design["current_version_id"])
    spec = spec_from_version(design, version)
    spec["design"]["views"] = body.views.model_dump()
    spec["quantity"] = 1
    task = {
        "id": str(design_id),
        "title": design.get("title") or spec["design"].get("title") or "",
        "customer_id": user_id,
        "description": "",
        "status": "draft",
        "spec": spec,
    }
    client: httpx.AsyncClient = request.app.state.auth_http
    customer = await _customer(client, user_id)
    inputs = await _order_inputs(client, request, task)
    pdf, _ = await run_in_threadpool(lambda: _build(task, lang, inputs, customer, None))
    return Response(pdf, media_type="application/pdf", headers={
        "Content-Disposition": f'attachment; filename="sha2ty-carpenter-{str(design_id)[:8]}.pdf"',
        "Cache-Control": "no-store",
    })
