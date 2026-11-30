"""The one-page carpenter work order of an implementation request (services/work_order.py), for whoever may see the
request: its customer, the vendors it is open to (or who made an offer), and admins."""

from __future__ import annotations

from typing import Annotated, Any, Literal
from uuid import UUID

import io
import re
from urllib.parse import urlparse

import httpx
from PIL import Image
from fastapi import APIRouter, Header, HTTPException, Query, Request, status
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool

from pydantic import BaseModel

from app.api.admin import token_valid
from app.api.marketplace import DesignViews, check_views
from app.core.config import get_settings

from app.services import report_photos, work_order
from app.services.auth import service_headers, user_id_from_bearer
from app.services.cdn import file_prefixes

router = APIRouter(prefix="/api/tasks", tags=["requests"])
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
    admin = bool(x_admin_token and token_valid(x_admin_token, get_settings()))
    user_id = None if admin else await user_id_from_bearer(authorization, get_settings(), client)
    task = (await _rows(client, f"freelance_tasks?id=eq.{task_id}&select=*") or [None])[0]
    bids = await _rows(client, f"task_bids?task_id=eq.{task_id}&select=vendor_id,status") if task else []
    if not task:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Request not found.")
    if not admin:
        vendor = (await _rows(client, f"vendors?id=eq.{user_id}&select=id,status") or [None])[0]
        if not may_see(task, user_id, vendor, bids):
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Request not found.")  # 404, not 403: it stays unseen
    # The customer, admins, and the vendor whose offer was accepted see who asked (and may get the 3D file).
    trusted = admin or task.get("customer_id") == user_id or any(b.get("vendor_id") == user_id and b.get("status") == "accepted" for b in bids)
    design = (task.get("spec") or {}).get("design") or {}
    if views_now and design:
        design["views"] = views_now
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
        for url in wanted:
            images[url] = await _drawing(client, url)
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
    picture, generated = await report_photos.appearance(render, get_settings(), request.app.state.openai_http)
    textures = {}
    for url in {m.get("mapUrl") for m in design.get("materials") or [] if m.get("mapUrl")}:
        image = await _picture(client, url)
        if image:
            textures[url] = image
    customer = await _customer(client, task.get("customer_id")) if trusted else None
    model_materials = await _model_materials(client, (design.get("source") or {}).get("model_id"))
    try:
        pdf, _ = await run_in_threadpool(lambda: work_order.build(task, lang, views=views, images=images, appearance=picture, appearance_ai=generated, textures=textures,
                                                                  customer=customer, page_url=page_link(page, task_id), model_materials=model_materials))
    except work_order.MissingDrawings as exc:
        # The browser makes the drawings again from the request's saved model and sends them (ReportButton).
        raise HTTPException(status.HTTP_409_CONFLICT, {"code": "component_drawings_missing", "refs": list(exc.args[0]),
                                                       "message": "The component drawings of this request are incomplete."}) from exc
    return Response(pdf, media_type="application/pdf", headers={
        "Content-Disposition": f'attachment; filename="sha2ty-work-order-{str(task_id)[:8]}.pdf"',
        "Cache-Control": "no-store",
    })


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
