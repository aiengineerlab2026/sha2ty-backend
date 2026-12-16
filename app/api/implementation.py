"""The implementation workflow after a bid is accepted (supabase/implementation.sql).

The database holds the rules: every milestone action, complaint and response is one call to a security-definer
function that checks the person's role on the request, locks it, validates the transition and records history and
notifications atomically. This API authenticates the person (or the admin session), passes who acts, and handles
private files: uploads checked by content and stored privately, downloads only through short-lived signed links
given to the request's parties and the admin. Payment details and evidence never go through public routes or logs.
"""

from __future__ import annotations

import hashlib
import logging
from datetime import date, datetime, timezone
from typing import Annotated, Any, Literal
from urllib.parse import quote
from uuid import UUID

import httpx
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator
from starlette.background import BackgroundTask

from app.api.admin import require_admin
from app.api.designs import User
from app.core.config import get_settings
from app.services import private_files
from app.services.auth import service_headers
from app.services.cdn import CdnError

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["implementation"])

PARTY_ACTIONS = (
    "pay_initial", "pay_remaining", "confirm_payment", "dispute_payment", "material_update", "materials_ready", "provide_materials",
    "materials_received", "start_execution", "progress", "ready_for_review", "submit_review", "approve_product", "request_corrections",
    "schedule_delivery", "mark_dispatched", "mark_delivered", "confirm_received",
)
ADMIN_ACTIONS = ("pause", "resume", "cancel", "resolve_payment", "resolve_payments", "admin_note")
PAYLOAD_KEYS = {"amount", "method_id", "reference", "note", "files", "payment_id", "progress", "delivery_date", "arrangements", "tracking", "decision"}
CATEGORIES = Literal["payment", "materials", "delay", "quality", "delivery", "other"]
# What a database refusal means to the caller (errcodes raised in implementation.sql, and PostgreSQL's own).
STATUS_OF = {
    "42501": status.HTTP_403_FORBIDDEN, "P0002": status.HTTP_404_NOT_FOUND, "22023": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "22P02": status.HTTP_422_UNPROCESSABLE_CONTENT, "23514": status.HTTP_422_UNPROCESSABLE_CONTENT, "22007": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "40001": status.HTTP_409_CONFLICT, "23505": status.HTTP_409_CONFLICT, "P0001": status.HTTP_409_CONFLICT,
}
READ_LIMIT = (100 << 20) + 1


class Payload(BaseModel):
    """An action's details; the database validates their meaning."""

    amount: float | None = Field(default=None, ge=0, le=1e10)
    method_id: UUID | None = None
    reference: str | None = Field(default=None, max_length=120)
    note: str | None = Field(default=None, max_length=2000)
    files: list[UUID] = Field(default_factory=list, max_length=10)
    payment_id: UUID | None = None
    progress: int | None = Field(default=None, ge=0, le=100)
    delivery_date: date | None = None
    arrangements: str | None = Field(default=None, max_length=1000)
    tracking: str | None = Field(default=None, max_length=300)
    decision: Literal["confirm", "void"] | None = None

    model_config = {"extra": "forbid"}


class ActionBody(BaseModel):
    action: Literal[PARTY_ACTIONS]  # type: ignore[valid-type]
    payload: Payload = Field(default_factory=Payload)
    key: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{8,80}$")
    revision: int | None = Field(default=None, ge=0)


class AdminActionBody(BaseModel):
    action: Literal[ADMIN_ACTIONS]  # type: ignore[valid-type]
    payload: Payload = Field(default_factory=Payload)


class ComplaintBody(BaseModel):
    category: CATEGORIES
    description: str = Field(min_length=10, max_length=4000)
    files: list[UUID] = Field(default_factory=list, max_length=10)
    key: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{8,80}$")

    @field_validator("description")
    @classmethod
    def strip(cls, v: str) -> str:
        if len(v.strip()) < 10:
            raise ValueError("Describe the problem in at least 10 characters.")
        return v.strip()


class ResponseBody(BaseModel):
    body: str = Field(min_length=1, max_length=4000)
    files: list[UUID] = Field(default_factory=list, max_length=10)


class AdminResponseBody(BaseModel):
    body: str = Field(min_length=1, max_length=4000)
    status: Literal["open", "under_review", "awaiting_response", "resolved", "closed"] | None = None


# ---- PostgREST --------------------------------------------------------------------------------------------------

def _base() -> str:
    return get_settings().supabase_url.rstrip("/") + "/rest/v1"


def _refusal(response: httpx.Response) -> HTTPException:
    try:
        body = response.json()
    except ValueError:
        body = {}
    code = str(body.get("code") or "")
    message = str(body.get("message") or "")
    if code in STATUS_OF:
        return HTTPException(STATUS_OF[code], message or "Not allowed.")
    logger.warning("Implementation call failed (%s %s)", response.status_code, code)  # no payloads: they hold payment details
    return HTTPException(status.HTTP_502_BAD_GATEWAY, "The request could not be updated. Try again.")


async def _rows(client: httpx.AsyncClient, path: str) -> list[dict[str, Any]]:
    response = await client.get(f"{_base()}/{path}", headers=service_headers(get_settings()))
    if response.status_code >= 400:
        raise _refusal(response)
    return response.json()


async def _rpc(client: httpx.AsyncClient, fn: str, args: dict[str, Any]) -> Any:
    response = await client.post(f"{_base()}/rpc/{fn}", json=args, headers=service_headers(get_settings()))
    if response.status_code >= 400:
        raise _refusal(response)
    return response.json()


async def _agreement(client: httpx.AsyncClient, task_id: UUID) -> dict[str, Any]:
    rows = await _rows(client, f"task_agreements?task_id=eq.{task_id}&select=*")
    if not rows:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "This request has no implementation agreement.")
    return rows[0]


def _role(agreement: dict[str, Any], user_id: str) -> Literal["customer", "vendor"]:
    if str(agreement["customer_id"]) == user_id:
        return "customer"
    if str(agreement["vendor_id"]) == user_id:
        return "vendor"
    raise HTTPException(status.HTTP_403_FORBIDDEN, "Only the customer and the hired vendor can see this.")


async def _involved_role(client: httpx.AsyncClient, task_id: UUID, user_id: str) -> Literal["customer", "vendor"]:
    """Customer of the request, or a vendor who bid, chatted, is exclusive, or was hired — including before an agreement."""
    rows = await _rows(client, f"freelance_tasks?id=eq.{task_id}&select=customer_id,exclusive_vendor_id")
    if not rows:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Request not found.")
    task = rows[0]
    if str(task["customer_id"]) == user_id:
        return "customer"
    if str(task.get("exclusive_vendor_id") or "") == user_id:
        return "vendor"
    hired = await _rows(client, f"task_agreements?task_id=eq.{task_id}&select=vendor_id")
    if hired and str(hired[0]["vendor_id"]) == user_id:
        return "vendor"
    if await _rows(client, f"task_bids?task_id=eq.{task_id}&vendor_id=eq.{user_id}&select=id&limit=1"):
        return "vendor"
    if await _rows(client, f"task_messages?task_id=eq.{task_id}&vendor_id=eq.{user_id}&select=id&limit=1"):
        return "vendor"
    raise HTTPException(status.HTTP_403_FORBIDDEN, "Only the customer or a vendor on this request can raise a complaint.")


async def _attach_complaint_thread(client: httpx.AsyncClient, request: Request, complaints: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not complaints:
        return complaints
    ids = ",".join(str(c["id"]) for c in complaints)
    responses = await _rows(client, f"task_complaint_responses?complaint_id=in.({ids})&select=*&order=created_at.asc")
    response_ids = ",".join(str(r["id"]) for r in responses)
    file_ids = ",".join(filter(None, [ids, response_ids]))
    files = await _rows(client, f"task_files?linked_id=in.({file_ids})&select=id,uploader_role,filename,content_type,size_bytes,linked_type,linked_id,created_at") if file_ids else []
    for f in files:
        f["url"] = _link(request, str(f["id"]))
    all_files = files
    by_link: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for f in all_files:
        if f.get("linked_type") and f.get("linked_id"):
            by_link.setdefault((str(f["linked_type"]), str(f["linked_id"])), []).append(f)
    for c in complaints:
        c["responses"] = [r for r in responses if str(r["complaint_id"]) == str(c["id"])]
        c["files"] = by_link.get(("complaint", str(c["id"])), [])
        for r in c["responses"]:
            r["files"] = by_link.get(("response", str(r["id"])), [])
    return complaints


def _link(request: Request, file_id: str) -> str:
    expires, signature = private_files.sign(file_id, get_settings())
    return f"/api/implementation-files/{file_id}?expires={expires}&signature={signature}"


async def load(client: httpx.AsyncClient, request: Request, task_id: UUID) -> dict[str, Any]:
    """Everything about the request's implementation, as its parties and the admin see it (files as signed links)."""
    agreement = await _agreement(client, task_id)
    q = f"task_id=eq.{task_id}"
    workflow = (await _rows(client, f"task_workflows?{q}&select=*") or [None])[0]
    milestones = await _rows(client, f"task_milestones?{q}&select=*&order=n.asc")
    payments = await _rows(client, f"task_payments?{q}&select=*&order=submitted_at.asc")
    materials = await _rows(client, f"task_material_records?{q}&select=*&order=created_at.asc")
    progress = await _rows(client, f"task_progress_updates?{q}&select=*&order=created_at.asc")
    reviews = await _rows(client, f"task_review_attempts?{q}&select=*&order=attempt.asc")
    deliveries = await _rows(client, f"task_delivery_records?{q}&select=*&order=created_at.asc")
    complaints = await _rows(client, f"task_complaints?{q}&select=*&order=created_at.asc")
    responses = await _rows(client, f"task_complaint_responses?complaint_id=in.({','.join(str(c['id']) for c in complaints)})&select=*&order=created_at.asc") if complaints else []
    events = await _rows(client, f"task_events?{q}&select=id,actor_role,action,milestone,data,created_at&order=id.asc")
    files = await _rows(client, f"task_files?{q}&select=id,uploader_role,filename,content_type,size_bytes,linked_type,linked_id,created_at&order=created_at.asc")
    summary = await _rpc(client, "impl_summary", {"p_task": str(task_id)})
    for f in files:
        f["url"] = _link(request, str(f["id"]))
    for c in complaints:
        c["responses"] = [r for r in responses if str(r["complaint_id"]) == str(c["id"])]
    return {"agreement": agreement, "workflow": workflow, "milestones": milestones, "payments": payments, "materials": materials,
            "progress": progress, "reviews": reviews, "deliveries": deliveries, "complaints": complaints, "events": events,
            "files": files, "summary": summary}


# ---- the parties ------------------------------------------------------------------------------------------------

@router.get("/tasks/{task_id}/implementation")
async def implementation(task_id: UUID, request: Request, user_id: User) -> dict[str, Any]:
    client: httpx.AsyncClient = request.app.state.auth_http
    role = _role(await _agreement(client, task_id), user_id)
    return {**await load(client, request, task_id), "role": role}


@router.post("/tasks/{task_id}/implementation/actions")
async def act(task_id: UUID, body: ActionBody, request: Request, user_id: User) -> dict[str, Any]:
    client: httpx.AsyncClient = request.app.state.auth_http
    payload = body.payload.model_dump(mode="json", exclude_none=True)
    return await _rpc(client, "impl_act", {"p_task": str(task_id), "p_actor": user_id, "p_role": "party", "p_action": body.action,
                                            "p_payload": payload, "p_key": body.key, "p_revision": body.revision})


@router.post("/tasks/{task_id}/implementation/files", status_code=status.HTTP_201_CREATED)
async def upload(task_id: UUID, request: Request, user_id: User, file: Annotated[UploadFile, File()],
                 purpose: Annotated[str, Form(max_length=40)] = "evidence") -> dict[str, Any]:
    """Evidence for a later action (a receipt, photos, a video, a PDF): checked by content, stored privately and owned
    by its uploader until an action attaches it."""
    client: httpx.AsyncClient = request.app.state.auth_http
    role = await _involved_role(client, task_id, user_id)
    data = await file.read(READ_LIMIT)
    try:
        kind, name = private_files.check(data, file.filename)
    except private_files.FileRejected as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    key = private_files.storage_key(str(task_id), kind)
    try:
        await run_in_threadpool(request.app.state.cdn.put_private, key, data, kind)
    except CdnError as exc:
        raise HTTPException(exc.status_code, exc.message) from exc
    row = {"task_id": str(task_id), "uploaded_by": user_id, "uploader_role": role, "storage_key": key, "filename": name,
           "content_type": kind, "size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    response = await client.post(f"{_base()}/task_files", json=row, headers={**service_headers(get_settings()), "Prefer": "return=representation"})
    if response.status_code >= 400:
        raise _refusal(response)
    saved = response.json()[0]
    return {k: saved[k] for k in ("id", "filename", "content_type", "size_bytes", "created_at")} | {"url": _link(request, str(saved["id"]))}


@router.get("/implementation-files/{file_id}")
async def download(file_id: UUID, expires: int, signature: str, request: Request) -> StreamingResponse:
    """A private file through its signed, expiring link (handed only to the request's parties and the admin)."""
    if not private_files.link_valid(str(file_id), expires, signature, get_settings()):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "This link has expired. Reload the page.")
    client: httpx.AsyncClient = request.app.state.auth_http
    rows = await _rows(client, f"task_files?id=eq.{file_id}&select=storage_key,filename,content_type")
    if not rows:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not found.")
    meta = rows[0]
    try:
        obj = await run_in_threadpool(request.app.state.cdn.get_private, meta["storage_key"])
    except CdnError as exc:
        raise HTTPException(exc.status_code, exc.message) from exc
    body = obj["Body"]
    inline = meta["content_type"].startswith(("image/", "video/"))
    headers = {
        "Content-Length": str(obj["ContentLength"]),
        "Cache-Control": "private, max-age=600",
        "X-Content-Type-Options": "nosniff",
        "Content-Security-Policy": "default-src 'none'; img-src 'self'; media-src 'self'; sandbox",
        "Content-Disposition": f"{'inline' if inline else 'attachment'}; filename*=UTF-8''{quote(meta['filename'])}",
    }
    return StreamingResponse(body.iter_chunks(1 << 20), media_type=meta["content_type"], headers=headers, background=BackgroundTask(body.close))


@router.get("/tasks/{task_id}/complaints")
async def list_task_complaints(task_id: UUID, request: Request, user_id: User) -> dict[str, Any]:
    client: httpx.AsyncClient = request.app.state.auth_http
    await _involved_role(client, task_id, user_id)
    rows = await _rows(client, f"task_complaints?task_id=eq.{task_id}&select=*&order=created_at.desc")
    return {"complaints": await _attach_complaint_thread(client, request, rows)}


@router.post("/tasks/{task_id}/complaints", status_code=status.HTTP_201_CREATED)
async def complain(task_id: UUID, body: ComplaintBody, request: Request, user_id: User) -> dict[str, Any]:
    client: httpx.AsyncClient = request.app.state.auth_http
    await _involved_role(client, task_id, user_id)
    return await _rpc(client, "impl_complain", {"p_task": str(task_id), "p_actor": user_id, "p_category": body.category,
                                                 "p_description": body.description, "p_files": [str(f) for f in body.files], "p_key": body.key})


@router.post("/complaints/{complaint_id}/responses", status_code=status.HTTP_201_CREATED)
async def respond(complaint_id: UUID, body: ResponseBody, request: Request, user_id: User) -> dict[str, Any]:
    client: httpx.AsyncClient = request.app.state.auth_http
    return await _rpc(client, "impl_respond", {"p_complaint": str(complaint_id), "p_actor": user_id, "p_role": "party",
                                                "p_body": body.body.strip(), "p_status": None, "p_files": [str(f) for f in body.files]})


# ---- the admin --------------------------------------------------------------------------------------------------

@router.get("/admin/tasks/{task_id}/implementation", dependencies=[Depends(require_admin)])
async def admin_implementation(task_id: UUID, request: Request) -> dict[str, Any]:
    return {**await load(request.app.state.auth_http, request, task_id), "role": "admin"}


@router.post("/admin/tasks/{task_id}/implementation/actions", dependencies=[Depends(require_admin)])
async def admin_act(task_id: UUID, body: AdminActionBody, request: Request) -> dict[str, Any]:
    return await _rpc(request.app.state.auth_http, "impl_act", {"p_task": str(task_id), "p_actor": None, "p_role": "admin", "p_action": body.action,
                                                                "p_payload": body.payload.model_dump(mode="json", exclude_none=True), "p_key": None, "p_revision": None})


@router.post("/admin/complaints/{complaint_id}/responses", dependencies=[Depends(require_admin)])
async def admin_respond(complaint_id: UUID, body: AdminResponseBody, request: Request) -> dict[str, Any]:
    return await _rpc(request.app.state.auth_http, "impl_respond", {"p_complaint": str(complaint_id), "p_actor": None, "p_role": "admin",
                                                                     "p_body": body.body.strip(), "p_status": body.status, "p_files": []})


@router.get("/admin/complaints", dependencies=[Depends(require_admin)])
async def admin_complaints(request: Request) -> dict[str, Any]:
    """Every complaint (newest activity first), with the request title, responses and attachments."""
    client: httpx.AsyncClient = request.app.state.auth_http
    rows = await _rows(client, "task_complaints?select=*,task:freelance_tasks(title,status)&order=updated_at.desc&limit=200")
    return {"complaints": await _attach_complaint_thread(client, request, rows)}


@router.get("/admin/notifications", dependencies=[Depends(require_admin)])
async def admin_notifications(request: Request) -> dict[str, Any]:
    client: httpx.AsyncClient = request.app.state.auth_http
    rows = await _rows(client, "user_notifications?audience=eq.admin&read_at=is.null&select=id,task_id,kind,data,created_at&order=created_at.desc&limit=50")
    return {"notifications": rows}


@router.post("/admin/notifications/read", dependencies=[Depends(require_admin)], status_code=status.HTTP_204_NO_CONTENT)
async def admin_notifications_read(request: Request) -> None:
    client: httpx.AsyncClient = request.app.state.auth_http
    response = await client.patch(f"{_base()}/user_notifications?audience=eq.admin&read_at=is.null",
                                  json={"read_at": datetime.now(timezone.utc).isoformat()}, headers=service_headers(get_settings()))
    if response.status_code >= 400:
        raise _refusal(response)
