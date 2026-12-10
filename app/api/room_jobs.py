"""Furniture for a room collection from photos and files (requirements.md §8, steps.md phase 7).

- A furnished room photo: read by the vision model (app/services/room_scene.py) into separate pieces with their
  sizes and estimated places, each cut out of the photo. Nothing is generated yet: the job waits for review.
- Furniture photos: one piece per photo (same review).
- Review: the user corrects names, sizes, places, removes or adds pieces, marks identical ones, replaces a cut-out,
  then confirms; the generation tries it will use are checked against the account's quota first.
- Generation: one item per unique piece, each made by the existing single-photo pipeline (POST /api/vendor/generate
  and its task, called inside this app with the user's own credentials: the same quota, cache, modular split,
  carpenter model and checks), at most `concurrency` at a time. Items are stored, so a refresh or a later visit picks
  up where it was (each poll of /advance moves the job on); a failed item is retried alone; cancelling stops the rest.
- Each finished piece is saved as the user's model (a vendor's: an unlisted catalogue model) and placed in the
  collection's room at its estimated place, marked estimated; the user then edits and saves the room as usual.
- A GLB file: checked (readable, sized, its parts) before it is accepted, then placed the same way.

Photos and cut-outs are private: stored in private storage and shown only through short-lived signed links.
"""

from __future__ import annotations

import base64
import hashlib
import io
import logging
import uuid
from typing import Annotated, Any
from uuid import UUID

import httpx
from fastapi import APIRouter, File, Form, Header, HTTPException, Request, UploadFile, status
from fastapi.responses import Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.api.collections import Admin, Plans, Store, User
from app.core.config import get_settings
from app.services import generator_setting, private_files, room_scene, vision
from app.services.cdn import CdnError
from app.services.model_check import check_glb
from app.services.plan.geometry_builder import DEFAULT_THICKNESS, rectangular_room, room_extents
from app.services.platform import is_platform
from app.services.quota import generation_usage

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/collections", tags=["collections"])

MAX_PHOTO = 15 << 20
MAX_GLB = 60 << 20
PHOTO_TYPES = {"image/jpeg", "image/png", "image/webp"}


# ---- files ----

def _key(job_id: str, name: str) -> str:
    return f"private/rooms/{job_id}/{name}"


def _link(job_id: str, name: str) -> str:
    expires, signature = private_files.sign(f"room:{job_id}:{name}", get_settings())
    return f"/api/collections/jobs/{job_id}/files/{name}?expires={expires}&signature={signature}"


def _put(request: Request, job_id: str, name: str, data: bytes, kind: str) -> None:
    try:
        request.app.state.cdn.put_private(_key(job_id, name), data, kind)
    except CdnError as exc:
        raise HTTPException(exc.status_code, exc.message) from exc


def _get(request: Request, job_id: str, name: str) -> bytes:
    try:
        return request.app.state.cdn.get_private(_key(job_id, name))["Body"].read()
    except CdnError as exc:
        raise HTTPException(exc.status_code, exc.message) from exc


def _photo(data: bytes) -> str:
    kind = private_files.sniff(data)
    if kind not in PHOTO_TYPES:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Upload a JPEG, PNG or WebP photo.")
    if len(data) > MAX_PHOTO:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "The photo is larger than 15 MB.")
    return kind


@router.get("/jobs/{job_id}/files/{name}")
async def job_file(job_id: UUID, name: str, expires: int, signature: str, request: Request) -> Response:
    if "/" in name or ".." in name or not private_files.link_valid(f"room:{job_id}:{name}", expires, signature, get_settings()):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "This link has expired. Reload the page.")
    data = await run_in_threadpool(_get, request, str(job_id), name)
    return Response(data, media_type=private_files.sniff(data) or "application/octet-stream", headers={"Cache-Control": "private, max-age=600"})


# ---- the job as the client sees it ----

def _view(job: dict[str, Any], items: list[dict[str, Any]]) -> dict[str, Any]:
    analysis = job.get("analysis") or {}
    scene = analysis.get("scene") or {}
    objects = [{**o, "image_url": _link(job["id"], f"{o['id']}.png")} for o in scene.get("objects") or []]
    done = sum(1 for i in items if i["status"] == "done")
    return {
        "id": job["id"], "collection_id": job.get("collection_id"), "method": job.get("method"), "status": job["status"], "error": job.get("error"),
        "photo_url": _link(job["id"], "photo") if job.get("photo_key") else None,
        "scene": {**scene, "objects": objects},
        "items": [{k: i.get(k) for k in ("id", "object_id", "label", "status", "attempts", "error", "model_id", "object_ids")} | {"glb_url": (i.get("result") or {}).get("glb_url")} for i in items],
        "progress": round(100 * done / len(items)) if items else 0,
        "concurrency": job.get("concurrency", 2),
    }


async def _owned_collection(store, collection_id: UUID, user_id: str, admin: bool = False) -> dict[str, Any]:
    """Furnishing an original collection: admins only (customers change their own copy in the planner)."""
    if not admin:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Collection not found.")
    return await store.get(collection_id)


# ---- 1. analysis ----

@router.post("/{collection_id}/jobs/room-photo", status_code=status.HTTP_201_CREATED)
async def analyse_room_photo(collection_id: UUID, request: Request, user_id: User, admin: Admin, store: Store, photo: Annotated[UploadFile, File()]) -> dict[str, Any]:
    """Read a furnished room photo into its pieces (one vision call); nothing is generated until confirmed."""
    c = await _owned_collection(store, collection_id, user_id, admin)
    data = await photo.read(MAX_PHOTO + 1)
    kind = _photo(data)
    settings = get_settings()
    model = await vision.current_model(settings, request.app.state.auth_http)
    if not vision.configured(settings, model):
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "The vision model is not configured.")
    job = await store.insert_job({"owner_id": user_id, "collection_id": str(collection_id), "status": "analysing", "method": "room_photo", "photo_key": "photo", "concurrency": 2, "error": None, "analysis": None})
    await run_in_threadpool(_put, request, job["id"], "photo", data, kind)
    content = [{"type": "input_text", "text": room_scene.PROMPT + f"\nThe room is a {c.get('room_type', 'living_room').replace('_', ' ')}."},
               {"type": "input_image", "image_url": f"data:{kind};base64,{base64.b64encode(data).decode('ascii')}"}]
    # The same photo, room type, prompt and model → the reading from vision_cache: no second model call.
    db = request.app.state.auth_http
    key = hashlib.sha256(data + f"|{content[0]['text']}|{model}".encode()).hexdigest()
    hit = await vision.cache_get(settings, db, key)
    scene = room_scene.parse(hit.get("text") if hit else None)
    if scene is None or not scene.objects:
        answer = await vision.ask_json(content, room_scene.schema(), "room_scene", settings, vision.client_for(request.app.state, model), model)
        scene = room_scene.parse(answer)
        if scene and scene.objects:  # only a useful reading is kept: a failed one is retried next time
            await vision.cache_put(settings, db, key, "room_scene", model, {"text": answer})
    if scene is None or not scene.objects:
        await store.update_job(UUID(job["id"]), {"status": "failed", "error": "No furniture could be read in this photo."})
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "No furniture could be read in this photo. Try a brighter photo showing the whole room.")
    scene = room_scene.sanitize(scene)
    # Each piece cut out of the photo: its own reference for its own model.
    for o in scene.objects:
        png = await run_in_threadpool(room_scene.cutout, data, o.box)
        await run_in_threadpool(_put, request, job["id"], f"{o.id}.png", png, "image/png")
    job = await store.update_job(UUID(job["id"]), {"status": "review", "analysis": {"scene": scene.model_dump(mode="json")}})
    return _view(job, [])


@router.post("/{collection_id}/jobs/furniture-photos", status_code=status.HTTP_201_CREATED)
async def furniture_photos(collection_id: UUID, request: Request, user_id: User, admin: Admin, store: Store, photos: Annotated[list[UploadFile], File()],
                           names: Annotated[list[str] | None, Form()] = None) -> dict[str, Any]:
    """One piece per photo, laid side by side along the back wall (sizes come from each generation's reading)."""
    c = await _owned_collection(store, collection_id, user_id, admin)
    if not photos or len(photos) > 20:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Add 1 to 20 furniture photos.")
    files = [(await p.read(MAX_PHOTO + 1)) for p in photos]
    kinds = [_photo(f) for f in files]
    job = await store.insert_job({"owner_id": user_id, "collection_id": str(collection_id), "status": "analysing", "method": "furniture_photos", "photo_key": None, "concurrency": 2, "error": None, "analysis": None})
    room = c.get("room") or {}
    objects, x = [], 0.3
    for i, (data, kind) in enumerate(zip(files, kinds)):
        oid = f"piece_{i + 1}"
        name = ((names or [])[i] if names and i < len(names) else "") or f"Piece {i + 1}"
        await run_in_threadpool(_put, request, job["id"], f"{oid}.png", data, kind)
        objects.append({"id": oid, "name_en": name, "name_ar": name, "kind": name, "box": [0.0, 0.0, 1.0, 1.0], "width_m": 1.0, "height_m": 0.8, "depth_m": 0.8,
                        "x_m": x + 0.5, "z_m": 0.6, "placement_confidence": 0.1, "confidence": 1})
        x += 1.2
    scene = room_scene.sanitize(room_scene.RoomScene.model_validate({"width_m": room.get("width") or 4, "depth_m": room.get("depth") or 4, "height_m": room.get("height") or 2.8,
                                                                     "objects": objects, "confidence": 1, "scale_confidence": 0.1, "notes": "Sizes are read from each photo when its model is made."}))
    job = await store.update_job(UUID(job["id"]), {"status": "review", "analysis": {"scene": scene.model_dump(mode="json"), "sizes_from_generation": True}})
    return _view(job, [])


@router.get("/{collection_id}/jobs")
async def collection_jobs(collection_id: UUID, user_id: User, admin: Admin, store: Store) -> dict[str, Any]:
    await _owned_collection(store, collection_id, user_id, admin)
    return {"jobs": await store.jobs_for(collection_id, user_id)}


@router.get("/jobs/{job_id}")
async def get_job(job_id: UUID, user_id: User, store: Store) -> dict[str, Any]:
    job = await store.job(job_id, user_id)
    return _view(job, await store.items(job_id))


# ---- 2. review ----

class ReviewBody(BaseModel):
    """The corrected reading: the room's size and every piece kept (removed ones are left out, added ones included)."""

    width_m: float = Field(gt=0, le=50)
    depth_m: float = Field(gt=0, le=50)
    height_m: float = Field(gt=0, le=10)
    objects: list[dict[str, Any]] = Field(max_length=room_scene.MAX_OBJECTS)


@router.put("/jobs/{job_id}/review")
async def save_review(job_id: UUID, body: ReviewBody, user_id: User, store: Store) -> dict[str, Any]:
    job = await store.job(job_id, user_id)
    if job["status"] != "review":
        raise HTTPException(status.HTTP_409_CONFLICT, "This job is past its review.")
    before = (job.get("analysis") or {}).get("scene") or {}
    try:
        objects = [room_scene.SceneObject.model_validate({k: v for k, v in o.items() if k != "image_url"}) for o in body.objects]
    except Exception as exc:  # noqa: BLE001 - shown to the user
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"A piece is not valid: {str(exc)[:200]}") from exc
    scene = room_scene.sanitize(room_scene.RoomScene.model_validate({**before, "width_m": body.width_m, "depth_m": body.depth_m, "height_m": body.height_m, "objects": [o.model_dump() for o in objects]}))
    job = await store.update_job(job_id, {"analysis": {**(job.get("analysis") or {}), "scene": scene.model_dump(mode="json")}})
    return _view(job, [])


@router.put("/jobs/{job_id}/objects/{object_id}/photo")
async def replace_photo(job_id: UUID, object_id: str, request: Request, user_id: User, store: Store, photo: Annotated[UploadFile, File()]) -> dict[str, Any]:
    """Another reference photo for one piece (also how a piece added by hand gets its photo)."""
    job = await store.job(job_id, user_id)
    if job["status"] != "review" or not object_id.replace("_", "").isalnum() or len(object_id) > 40:
        raise HTTPException(status.HTTP_409_CONFLICT, "This job is past its review.")
    data = await photo.read(MAX_PHOTO + 1)
    await run_in_threadpool(_put, request, str(job_id), f"{object_id}.png", data, _photo(data))
    return {"image_url": _link(str(job_id), f"{object_id}.png")}


async def _tries_left(request: Request, user_id: str) -> tuple[int | None, str]:
    settings = get_settings()
    provider = await generator_setting.current(settings, request.app.state.auth_http)
    if await is_platform(user_id, settings, request.app.state.auth_http):
        return None, provider
    used = await generation_usage(user_id, settings, request.app.state.auth_http)
    return max(0, settings.generation_limit - used.get(provider, 0)), provider


@router.get("/jobs/{job_id}/cost")
async def job_cost(job_id: UUID, request: Request, user_id: User, store: Store) -> dict[str, Any]:
    """What confirming costs: one generation try per unique piece (identical pieces share one)."""
    job = await store.job(job_id, user_id)
    scene = room_scene.RoomScene.model_validate((job.get("analysis") or {}).get("scene"))
    left, provider = await _tries_left(request, user_id)
    return {"tries": len(room_scene.groups(scene)), "left": left, "provider": provider}


@router.post("/jobs/{job_id}/confirm")
async def confirm(job_id: UUID, request: Request, user_id: User, store: Store, plan_store: Plans) -> dict[str, Any]:
    """Queue one item per unique piece (after the quota check) and size the room as reviewed."""
    job = await store.job(job_id, user_id)
    if job["status"] != "review":
        raise HTTPException(status.HTTP_409_CONFLICT, "This job was already confirmed.")
    scene = room_scene.RoomScene.model_validate((job.get("analysis") or {}).get("scene"))
    groups = room_scene.groups(scene)
    if not groups:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Keep at least one piece to generate.")
    left, _ = await _tries_left(request, user_id)
    if left is not None and left < len(groups):
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, f"This needs {len(groups)} generations and {left} are left on this account. Remove some pieces or mark identical ones.")
    c = await store.get(UUID(str(job["collection_id"])))
    # A room photo sets the room's size (an empty room only: furniture already placed keeps its room).
    if job["method"] == "room_photo" and c.get("plan_id"):
        plan = await plan_store.get_plan(str(c["plan_id"]), user_id)
        if not plan.get("items"):
            geometry = rectangular_room(scene.width_m, scene.depth_m, scene.height_m, DEFAULT_THICKNESS, c["name"])
            w, d, h = room_extents(geometry)
            geometry["extents"] = {"width": w, "depth": d, "height": h}
            await plan_store.update_plan(str(c["plan_id"]), user_id, {"geometry": geometry})
            await store.update(UUID(str(c["id"])), {"room": {"width": scene.width_m, "depth": scene.depth_m, "height": scene.height_m}})
    await store.insert_items([
        {"job_id": str(job_id), "object_id": gid, "label": members[0].name_en or members[0].kind, "object_ids": [o.id for o in members],
         "idempotency_key": f"{job_id}:{gid}:0", "status": "queued", "attempts": 0, "task_id": None, "error": None, "model_id": None, "result": None}
        for gid, members in groups.items()
    ])
    job = await store.update_job(job_id, {"status": "generating"})
    return await _advance(request, store, plan_store, job, user_id)


# ---- 3. generation, through the existing pipeline ----

def _internal(request: Request) -> httpx.AsyncClient:
    """This app, called in-process with the caller's own credentials (its quota, its files)."""
    headers = {k: v for k, v in request.headers.items() if k.lower() in ("authorization", "cookie")}
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=request.app), base_url="http://internal", headers=headers, timeout=600)


async def _start(request: Request, store, job: dict[str, Any], item: dict[str, Any], scene: room_scene.RoomScene) -> None:
    claimed = await store.update_item(item["id"], {"status": "generating", "attempts": item["attempts"] + 1}, only_if="queued")
    if not claimed:
        return  # another poll started it
    first = next(o for o in scene.objects if o.id == item["object_id"])
    photo = await run_in_threadpool(_get, request, job["id"], f"{first.id}.png")
    form = {"category": first.category if first.category != "decor" else "furniture", "kind": (first.kind or first.name_en)[:60], "title": (first.name_en or first.kind)[:200],
            "lang": "en", "mode": "meshy", "should_texture": "true",
            "width_m": str(first.width_m), "height_m": str(first.height_m), "depth_m": str(first.depth_m)}
    try:
        async with _internal(request) as client:
            r = await client.post("/api/vendor/generate", data=form, files={"image": (f"{first.id}.png", photo, private_files.sniff(photo) or "image/png")})
    except httpx.HTTPError as exc:
        await store.update_item(item["id"], {"status": "failed", "error": f"The generator could not be reached: {str(exc)[:200]}"})
        return
    body = r.json() if r.content else {}
    if r.status_code >= 400:
        detail = body.get("detail") if isinstance(body, dict) else None
        await store.update_item(item["id"], {"status": "failed", "error": detail if isinstance(detail, str) else f"Generation failed ({r.status_code})."})
        return
    if body.get("glb_url"):
        await _finish(request, store, job, {**item, "status": "generating"}, scene, body)
    else:
        await store.update_item(item["id"], {"task_id": body.get("task_id")})


async def _poll(request: Request, store, job: dict[str, Any], item: dict[str, Any], scene: room_scene.RoomScene) -> None:
    async with _internal(request) as client:
        r = await client.get(f"/api/vendor/tasks/{item['task_id']}")
        body = r.json() if r.content else {}
        if r.status_code == 404:
            await store.update_item(item["id"], {"status": "failed", "error": "The generation was lost (the server restarted). Retry this piece."})
            return
        if r.status_code >= 400:
            return  # a passing error: polled again next time
        if body.get("phase") == "awaiting_approval":
            # The cut-out is the piece alone already: its cleaned image is accepted without asking for every piece.
            await client.post(f"/api/vendor/tasks/{item['task_id']}/cleaning", json={"use": "cleaned"})
            return
    if body.get("status") == "SUCCEEDED" and body.get("glb_url"):
        await _finish(request, store, job, item, scene, body)
    elif body.get("status") in ("FAILED", "CANCELED", "EXPIRED"):
        await store.update_item(item["id"], {"status": "failed", "error": body.get("error") or "Generation failed."})


async def _finish(request: Request, store, job: dict[str, Any], item: dict[str, Any], scene: room_scene.RoomScene, result: dict[str, Any]) -> None:
    """The piece's model saved as the user's own (a vendor's: an unlisted catalogue model, publishable in its
    collections), then every instance of it placed in the collection's room at its estimated place."""
    first = next(o for o in scene.objects if o.id == item["object_id"])
    details = result.get("details") or {}
    analysis = (job.get("analysis") or {})
    # Furniture photos: no room reading gave the size: the generation's own reading does (still an estimate).
    if analysis.get("sizes_from_generation") and details.get("width_m") and details.get("height_m"):
        scene = scene.model_copy(update={"objects": [o.model_copy(update={"width_m": details["width_m"], "height_m": details["height_m"], "depth_m": details.get("depth_m") or o.depth_m}) if o.id in item["object_ids"] else o for o in scene.objects]})
        first = next(o for o in scene.objects if o.id == item["object_id"])
        await store.update_job(UUID(job["id"]), {"analysis": {**analysis, "scene": scene.model_dump(mode="json")}})
    user_id = str(job["owner_id"])
    title = first.name_en or first.kind or "Furniture"
    common = {"title": title[:200], "width_m": first.width_m, "height_m": first.height_m, "depth_m": first.depth_m, "glb_url": result["glb_url"],
              "source_glb_url": result.get("source_glb_url"), "components": result.get("components"), "status": "ready",
              "category": first.category if first.category != "decor" else "furniture"}
    vendor = await store.vendor_status(user_id)
    try:
        if vendor == "approved":
            try:
                row = await store.insert_model("models", {**common, "vendor_id": user_id, "source": "photo", "listed": False})
            except HTTPException:
                row = await store.insert_model("models", {**common, "vendor_id": user_id, "source": "photo"})  # before models_listing.sql
        else:
            row = await store.insert_model("user_models", {**common, "owner_id": user_id})
    except HTTPException as exc:
        await store.update_item(item["id"], {"status": "failed", "error": f"The model was made but could not be saved: {exc.detail}"})
        return
    await store.update_item(item["id"], {"status": "done", "model_id": row["id"], "task_id": None,
                                         "result": {"glb_url": result["glb_url"], "source_glb_url": result.get("source_glb_url"), "validation": (result.get("components") or {}).get("validation")}})
    # Every finished piece of the job placed again together: a lamp whose table just arrived gets linked to it.
    ready = {i["object_id"]: {"model_id": i["model_id"], "glb_url": (i.get("result") or {}).get("glb_url"), "title": i.get("label") or ""}
             for i in await store.items(UUID(job["id"])) if i["status"] == "done" and (i.get("result") or {}).get("glb_url")}
    await _place(request, store, job, scene, {**ready, item["object_id"]: {"model_id": row["id"], "glb_url": result["glb_url"], "title": title, "category": common["category"]}})


async def _place(request: Request, store, job: dict[str, Any], scene: room_scene.RoomScene, models: dict[str, dict[str, Any]]) -> None:
    from app.api.collections import plans as plan_dep

    c = await store.get(UUID(str(job["collection_id"])))
    if not c.get("plan_id"):
        return
    plan_store = plan_dep(request)
    plan = await plan_store.get_plan(str(c["plan_id"]), str(job["owner_id"]))
    new = room_scene.placed_items(scene, models)
    ids = {i["instanceId"] for i in new}
    # Placed again (a retried piece): the old instances go; anything the user placed or moved stays.
    items = [i for i in plan.get("items") or [] if i.get("instanceId") not in ids] + new
    await plan_store.update_plan(str(c["plan_id"]), str(job["owner_id"]), {"items": items})


async def _advance(request: Request, store, plan_store, job: dict[str, Any], user_id: str) -> dict[str, Any]:
    items = await store.items(UUID(job["id"]))
    if job["status"] == "generating":
        scene = room_scene.RoomScene.model_validate((job.get("analysis") or {}).get("scene"))
        for item in [i for i in items if i["status"] == "generating" and i.get("task_id")]:
            await _poll(request, store, job, item, scene)
        items = await store.items(UUID(job["id"]))
        running = sum(1 for i in items if i["status"] == "generating")
        for item in [i for i in items if i["status"] == "queued"][: max(0, int(job.get("concurrency") or 2) - running)]:
            await _start(request, store, job, item, scene)
        items = await store.items(UUID(job["id"]))
        if items and all(i["status"] in ("done", "failed", "cancelled") for i in items):
            job = await store.update_job(UUID(job["id"]), {"status": "done" if any(i["status"] == "done" for i in items) else "failed",
                                                           **({"error": "Some pieces could not be made: retry them."} if any(i["status"] == "failed" for i in items) else {"error": None})})
    return _view(job, items)


@router.post("/jobs/{job_id}/advance")
async def advance(job_id: UUID, request: Request, user_id: User, store: Store, plan_store: Plans) -> dict[str, Any]:
    """Moves the job on (checks running generations, starts queued ones) and returns it: the page calls this every
    few seconds; closing it only pauses the job, opening it again carries on."""
    return await _advance(request, store, plan_store, await store.job(job_id, user_id), user_id)


@router.post("/jobs/{job_id}/items/{item_id}/retry")
async def retry_item(job_id: UUID, item_id: UUID, request: Request, user_id: User, store: Store, plan_store: Plans) -> dict[str, Any]:
    """One failed piece again (the others are untouched)."""
    job = await store.job(job_id, user_id)
    item = next((i for i in await store.items(job_id) if i["id"] == str(item_id)), None)
    if not item or item["status"] not in ("failed", "cancelled"):
        raise HTTPException(status.HTTP_409_CONFLICT, "Only a failed piece can be retried.")
    await store.update_item(str(item_id), {"status": "queued", "error": None, "task_id": None, "idempotency_key": f"{job_id}:{item['object_id']}:{item['attempts']}"})
    if job["status"] in ("done", "failed"):
        job = await store.update_job(job_id, {"status": "generating", "error": None})
    return await _advance(request, store, plan_store, job, user_id)


@router.post("/jobs/{job_id}/cancel")
async def cancel_job(job_id: UUID, user_id: User, store: Store) -> dict[str, Any]:
    """Stops what has not finished; finished pieces stay in the room."""
    job = await store.job(job_id, user_id)
    for item in await store.items(job_id):
        if item["status"] in ("queued", "generating"):
            await store.update_item(item["id"], {"status": "cancelled", "task_id": None})
    job = await store.update_job(job_id, {"status": "cancelled"})
    return _view(job, await store.items(job_id))


# ---- 4. a GLB file ----

def _glb_size(data: bytes) -> tuple[float, float, float] | None:
    import trimesh

    try:
        scene = trimesh.load(io.BytesIO(data), file_type="glb", force="scene")
        ext = scene.bounding_box.extents
        return float(ext[0]), float(ext[1]), float(ext[2])
    except Exception:  # noqa: BLE001 - an unreadable file is reported by the check
        return None


@router.post("/{collection_id}/glb", status_code=status.HTTP_201_CREATED)
async def add_glb(collection_id: UUID, request: Request, user_id: User, admin: Admin, store: Store, plan_store: Plans, file: Annotated[UploadFile, File()],
                  title: Annotated[str, Form(max_length=200)] = "", category: Annotated[str, Form(max_length=40)] = "furniture",
                  width_m: Annotated[float | None, Form(gt=0, le=20)] = None, height_m: Annotated[float | None, Form(gt=0, le=20)] = None,
                  depth_m: Annotated[float | None, Form(gt=0, le=20)] = None,
                  # false: only checked and saved; the room planner open on this room places it (it follows the mouse).
                  place: Annotated[bool, Form()] = True) -> dict[str, Any]:
    """A GLB of one piece: refused when unreadable or empty; its checks (parts, fused or incomplete geometry) are kept
    with it and shown, never hidden. Sized from the file unless sizes are given (then the planner fits it to them)."""
    c = await _owned_collection(store, collection_id, user_id, admin)
    data = await file.read(MAX_GLB + 1)
    if len(data) > MAX_GLB or not data.startswith(b"glTF"):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Upload a .glb file (binary glTF) of at most 60 MB.")
    report = await run_in_threadpool(check_glb, data, "furniture")
    size = await run_in_threadpool(_glb_size, data)
    if size is None or min(size) <= 0:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, " ".join(report.get("errors") or ["The file has no measurable size."]))
    w, h, d = width_m or size[0], height_m or size[1], depth_m or size[2]
    if max(w, h, d) > 20:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "The file is larger than 20 m: give its real size in metres.")
    model_id = uuid.uuid4().hex
    try:
        url = await run_in_threadpool(request.app.state.cdn.upload, f"{user_id}/{model_id}.glb", data, "model/gltf-binary")
    except CdnError as exc:
        raise HTTPException(exc.status_code, exc.message) from exc
    name = title.strip() or (file.filename or "Furniture").rsplit(".", 1)[0]
    common = {"title": name[:200], "width_m": round(w, 3), "height_m": round(h, 3), "depth_m": round(d, 3), "glb_url": url, "status": "ready",
              "category": category if category in ("furniture", "lighting") else "furniture",
              "components": {"validation": report, "modular": report.get("parts", 0) > 1, "uploaded": True}}
    if await store.vendor_status(user_id) == "approved":
        try:
            row = await store.insert_model("models", {**common, "vendor_id": user_id, "source": "upload", "listed": False})
        except HTTPException:
            row = await store.insert_model("models", {**common, "vendor_id": user_id, "source": "upload"})
    else:
        row = await store.insert_model("user_models", {**common, "owner_id": user_id})
    plan = await plan_store.get_plan(str(c["plan_id"]), user_id) if c.get("plan_id") and place else None
    if plan is not None:
        ext = (plan.get("geometry") or {}).get("extents") or {}
        items = plan.get("items") or []
        x = min(float(ext.get("width") or 4) - w / 2, 0.3 + w / 2 + 0.2 * len(items))
        item = {"instanceId": f"glb-{model_id[:12]}", "modelId": row["id"], "title": common["title"], "company": "", "glbUrl": url, "category": common["category"],
                "width_m": common["width_m"], "height_m": common["height_m"], "depth_m": common["depth_m"],
                "x": round(max(w / 2, x), 3), "y": 0, "z": round(d / 2 + 0.1, 3), "rotation_y": 0, "mount": "floor",
                "measurement": "confirmed" if (width_m and height_m and depth_m) else "estimated", "warnings": []}
        await plan_store.update_plan(str(c["plan_id"]), user_id, {"items": items + [item]})
    return {"model": row, "check": report}
