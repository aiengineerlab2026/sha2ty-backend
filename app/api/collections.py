"""Room Collections (أطقم الغرف): furnished rooms of independent furniture models (requirements.md, steps.md).

A collection's room is a floor plan its creator edits in the planner; saving snapshots that plan into an immutable
version (the scene). Anyone may read a published public collection (its published version); everything else is the
owner's. Only admins create, edit, publish and delete collections. Customers (users and vendors) customise a published
collection into one private copy of theirs (room_collection_copies: one floor plan and one room design per user and
collection, made once even under concurrent clicks): the catalogue collection never changes."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response, status

from app.api.admin import token_valid
from app.api.designs import _create, designs, own_file, plan_kind, snapshot, validated
from app.core.config import get_settings
from app.schemas.collection import (
    ROOM_TYPES,
    CreateCollectionBody,
    CustomiseBody,
    PublishBody,
    SaveCollectionVersionBody,
    UpdateCollectionBody,
    inventory,
    scene_errors,
)
from app.services.auth import user_id_from_bearer
from app.services.collection_store import CollectionStore
from app.services.design_store import DesignStore
from app.services.plan.geometry_builder import DEFAULT_THICKNESS, rectangular_room, room_extents
from app.services.plan_store import PlanStore
from app.services.platform import ensure_platform_vendor

router = APIRouter(prefix="/api/collections", tags=["collections"])


async def current_user(request: Request, authorization: Annotated[str | None, Header()] = None) -> str:
    return await user_id_from_bearer(authorization, get_settings(), request.app.state.auth_http)


async def maybe_user(request: Request, authorization: Annotated[str | None, Header()] = None) -> str | None:
    """Signed-in or not: public collections are readable by visitors."""
    if not authorization:
        return None
    return await user_id_from_bearer(authorization, get_settings(), request.app.state.auth_http)


def is_admin(x_admin_token: Annotated[str | None, Header()] = None) -> bool:
    return bool(x_admin_token and token_valid(x_admin_token, get_settings()))


def collections(request: Request) -> CollectionStore:
    return CollectionStore(get_settings(), request.app.state.auth_http)


def plans(request: Request) -> PlanStore:
    return PlanStore(get_settings(), request.app.state.auth_http)


User = Annotated[str, Depends(current_user)]
MaybeUser = Annotated[str | None, Depends(maybe_user)]
Admin = Annotated[bool, Depends(is_admin)]
Store = Annotated[CollectionStore, Depends(collections)]
Plans = Annotated[PlanStore, Depends(plans)]
Designs = Annotated[DesignStore, Depends(designs)]


def _published(c: dict[str, Any]) -> bool:
    return c.get("visibility") == "public" and c.get("status") == "published" and bool(c.get("published_version_id"))


def _readable_version(c: dict[str, Any], user_id: str | None, admin: bool) -> str | None:
    """Which version this reader sees: the owner (and admins) the latest, others the published one; None: no access."""
    if admin or (user_id and str(c["owner_id"]) == user_id):
        return c.get("current_version_id") or c.get("published_version_id")
    if _published(c):
        return c["published_version_id"]
    return None


async def _managed(store: CollectionStore, collection_id: UUID, admin: bool) -> dict[str, Any]:
    """An original collection, for an admin to change. Anyone else: not found (never confirm a draft exists)."""
    if not admin:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Collection not found.")
    return await store.get(collection_id)


@router.get("")
async def public_collections(store: Store, room_type: str | None = None, limit: int = 30, offset: int = 0) -> dict[str, Any]:
    if room_type and room_type not in ROOM_TYPES:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Unknown room type.")
    limit, offset = max(1, min(limit, 100)), max(0, offset)
    rows = await store.public(room_type, limit, offset)
    # The working plan is the creator's: never shown to the public.
    return {"collections": [{k: v for k, v in r.items() if k not in ("plan_id", "current_version_id")} for r in rows], "room_types": ROOM_TYPES}


@router.get("/mine")
async def my_collections(user_id: User, store: Store) -> dict[str, Any]:
    return {"collections": await store.mine(user_id)}


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_collection(body: CreateCollectionBody, user_id: User, admin: Admin, store: Store, plan_store: Plans) -> dict[str, Any]:
    """A new collection with its empty room (a rectangle of the given size, or a converted 2D plan): furniture is added
    in the planner. Admins only (customers get their own copies through Customise room)."""
    if not admin:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only admins add room collections.")
    try:
        geometry = body.geometry if body.geometry is not None else rectangular_room(body.width, body.depth, body.height, DEFAULT_THICKNESS, body.name)
        w, d, h = room_extents(geometry)
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"The room could not be read: {exc}") from exc
    if not (geometry.get("rooms") or geometry.get("walls")) or max(w, d) > 200 or min(w, d) <= 0:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "The plan has no usable room (or is larger than 200 m).")
    geometry["extents"] = {"width": w, "depth": d, "height": h}
    plan = await plan_store.insert_plan({"owner_id": user_id, "name": body.name, "source": "image" if body.geometry is not None else "dimensions", "geometry": geometry, "items": [], "warnings": []})
    vendor = await store.vendor_status(user_id)
    return await store.insert({
        "owner_id": user_id, "vendor_id": user_id if vendor == "approved" else None, "made_by": "admin",
        "name": body.name, "room_type": body.room_type, "description": body.description,
        "room": {"width": round(w, 2), "depth": round(d, 2), "height": round(h, 2)}, "plan_id": plan["id"],
        "visibility": "private", "status": "draft", "version_count": 0, "reference_images": [],
    })


@router.get("/{collection_id}")
async def get_collection(collection_id: UUID, user_id: MaybeUser, admin: Admin, store: Store) -> dict[str, Any]:
    c = await store.get(collection_id)
    version_id = _readable_version(c, user_id, admin)
    if version_id is None and not admin:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Collection not found.")
    version = await store.version(version_id) if version_id else None
    scene = (version or {}).get("scene") or {"items": [], "geometry": {}}
    shown = c if admin else {k: v for k, v in c.items() if k not in ("plan_id", "current_version_id")}
    try:
        copy = await store.copy(user_id, collection_id) if user_id else None
    except HTTPException as exc:  # room_collection_copies.sql not run yet: the page still opens
        if exc.status_code != status.HTTP_503_SERVICE_UNAVAILABLE:
            raise
        copy = None
    my_copy = {"plan_id": copy["plan_id"], "design_id": copy["design_id"]} if copy and copy.get("plan_id") and copy.get("design_id") else None
    return {**shown, "version": version, "inventory": inventory(scene), "can_edit": admin, "my_copy": my_copy}


@router.patch("/{collection_id}")
async def update_collection(collection_id: UUID, body: UpdateCollectionBody, user_id: User, admin: Admin, store: Store) -> dict[str, Any]:
    await _managed(store, collection_id, admin)
    fields = body.model_dump(exclude_none=True)
    # The room's photos (its product page): only the owner's own uploads.
    for url in [*(fields.get("reference_images") or []), *([fields["thumbnail_url"]] if fields.get("thumbnail_url") else [])]:
        own_file(url, user_id, "photo")
    if not fields:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Nothing to change.")
    return await store.update(collection_id, fields)


@router.get("/{collection_id}/versions")
async def collection_versions(collection_id: UUID, user_id: User, admin: Admin, store: Store) -> dict[str, Any]:
    await _managed(store, collection_id, admin)
    return {"versions": await store.versions(collection_id)}


@router.post("/{collection_id}/versions", status_code=status.HTTP_201_CREATED)
async def save_version(collection_id: UUID, body: SaveCollectionVersionBody, user_id: User, admin: Admin, store: Store, plan_store: Plans) -> dict[str, Any]:
    """The working plan as it is now becomes the collection's next version (its scene)."""
    c = await _managed(store, collection_id, admin)
    if body.expected_version is not None and body.expected_version != c["version_count"]:
        raise HTTPException(status.HTTP_409_CONFLICT, "This collection was saved elsewhere meanwhile: reload it before saving.")
    if not c.get("plan_id"):
        raise HTTPException(status.HTTP_409_CONFLICT, "This collection's room was deleted.")
    scene = snapshot(await plan_store.get_plan(str(c["plan_id"]), str(c["owner_id"]))).model_dump(mode="json")
    errors = scene_errors(scene)
    if errors:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, " ".join(errors[:5]))
    version = await store.add_version({"collection_id": str(collection_id), "number": c["version_count"] + 1, "scene": scene, "note": body.note, "created_by": user_id})
    room = (scene.get("geometry") or {}).get("extents") or c.get("room")
    updated = await store.update(collection_id, {"current_version_id": version["id"], "version_count": version["number"], "room": room})
    return {**updated, "version": version, "inventory": inventory(scene)}


async def vendor_for_collection(store: CollectionStore, c: dict[str, Any], user_id: str, request: Request) -> str:
    """Who owns catalogue rows for this room: the collection's vendor, else the signed-in vendor, else Sha2ty."""
    if c.get("vendor_id"):
        return str(c["vendor_id"])
    if await store.vendor_status(user_id) == "approved":
        return user_id
    vendor = await ensure_platform_vendor(get_settings(), request.app.state.auth_http, request.app.state.cdn)
    return str(vendor["id"])


async def _ensure_catalogue(store: CollectionStore, c: dict[str, Any], scene: dict[str, Any], user_id: str, request: Request) -> None:
    """Room pieces that already have a file but no ready catalogue row (generated as a private model, or the row
    later removed) become unlisted ready models with the same ids, so publish can use the scene as saved."""
    items = scene.get("items") or []
    ids = sorted({str(i.get("modelId")) for i in items if i.get("modelId")})
    found = {str(m["id"]): m for m in await store.models(ids)}
    missing = [mid for mid in ids if found.get(mid) is None or found[mid].get("status") != "ready"]
    if not missing:
        return
    private = {str(m["id"]): m for m in await store.user_models(missing)}
    vendor_id = await vendor_for_collection(store, c, user_id, request)
    first = {}
    for i in items:
        mid = str(i.get("modelId") or "")
        if mid and mid not in first:
            first[mid] = i
    for mid in missing:
        i, src = first.get(mid) or {}, private.get(mid) or {}
        glb = i.get("glbUrl") or src.get("glb_url")
        if not glb:
            continue
        category = i.get("category") if i.get("category") in ("furniture", "lighting") else (src.get("category") if src.get("category") in ("furniture", "lighting") else "furniture")
        row = {
            "id": mid, "vendor_id": vendor_id, "title": str(i.get("title") or src.get("title") or "Furniture")[:200],
            "width_m": i.get("width_m") or src.get("width_m"), "height_m": i.get("height_m") or src.get("height_m"),
            "depth_m": i.get("depth_m") or src.get("depth_m"), "glb_url": glb, "source_glb_url": src.get("source_glb_url"),
            "status": "ready", "source": src.get("source") if src.get("source") in ("photo", "upload", "none") else "upload",
            "category": category, "components": src.get("components"),
        }
        try:
            await store.insert_unlisted_model({k: v for k, v in row.items() if v is not None})
        except HTTPException:
            continue


async def _publishable(store: CollectionStore, c: dict[str, Any], scene: dict[str, Any], admin: bool) -> list[str]:
    """A public collection shows only catalogue furniture a vendor may sell together: ready models of this vendor or
    the platform (admins: any ready model, listed or not). Customised pieces stay private."""
    items = scene.get("items") or []
    errors = [f"“{i.get('title') or i.get('instanceId')}” is a customised piece: public collections use catalogue models." for i in items if i.get("designId")]
    ids = sorted({str(i.get("modelId")) for i in items if i.get("modelId")})
    found = {str(m["id"]): m for m in await store.models(ids)}
    for i in items:
        m = found.get(str(i.get("modelId")))
        name = i.get("title") or i.get("instanceId")
        if m is None or m.get("status") != "ready":
            errors.append(f"“{name}” is not a published catalogue model.")
        elif not admin and str(m.get("vendor_id")) != str(c.get("vendor_id")) and not (m.get("vendors") or {}).get("platform"):
            errors.append(f"“{name}” belongs to another vendor.")
    return errors


@router.post("/{collection_id}/publish")
async def publish(collection_id: UUID, body: PublishBody, request: Request, user_id: MaybeUser, admin: Admin, store: Store) -> dict[str, Any]:
    c = await _managed(store, collection_id, admin)
    if body.visibility == "private":
        return await store.update(collection_id, {"visibility": "private", "status": "draft"})
    if not c.get("current_version_id"):
        raise HTTPException(status.HTTP_409_CONFLICT, "Save the room first.")
    scene = (await store.version(c["current_version_id"]))["scene"]
    if not scene.get("items"):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Add furniture before publishing.")
    await _ensure_catalogue(store, c, scene, user_id or str(c["owner_id"]), request)
    if not c.get("vendor_id"):
        c = await store.update(collection_id, {"vendor_id": await vendor_for_collection(store, c, user_id or str(c["owner_id"]), request)})
    errors = await _publishable(store, c, scene, admin)
    if errors:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, " ".join(errors[:5]))
    return await store.update(collection_id, {"visibility": "public", "status": "published", "published_version_id": c["current_version_id"], "made_by": "admin"})


# A claim older than this with no plan or design yet is a request that died half way: the next one takes it over.
STALE_CLAIM = timedelta(seconds=60)


def _stale(row: dict[str, Any]) -> bool:
    try:
        at = datetime.fromisoformat(str(row.get("updated_at")).replace("Z", "+00:00"))
    except ValueError:
        return False
    return datetime.now(timezone.utc) - (at if at.tzinfo else at.replace(tzinfo=timezone.utc)) > STALE_CLAIM


async def _alive(copy: dict[str, Any], user_id: str, plan_store: PlanStore, design_store: DesignStore) -> dict[str, Any]:
    """The copy with any plan or design the customer deleted cleared (so it is made again, the rest kept)."""
    plan_id, design_id = copy.get("plan_id"), copy.get("design_id")
    if plan_id:
        try:
            await plan_store.get_plan(str(plan_id), user_id)
        except HTTPException as exc:
            if exc.status_code != status.HTTP_404_NOT_FOUND:
                raise
            plan_id = design_id = None  # the design shows that plan: both are made again
    if design_id:
        try:
            await design_store.get_design(UUID(str(design_id)), user_id)
        except HTTPException as exc:
            if exc.status_code != status.HTTP_404_NOT_FOUND:
                raise
            design_id = None
    return {**copy, "plan_id": plan_id, "design_id": design_id}


@router.post("/{collection_id}/customise", status_code=status.HTTP_201_CREATED)
async def customise(collection_id: UUID, body: CustomiseBody, response: Response, user_id: User, store: Store, plan_store: Plans, design_store: Designs) -> dict[str, Any]:
    """The customer's one private copy: the room and its furniture as a floor plan of theirs, and a room design (My
    designs, requests, mobile AR) whose first version is that arrangement. Idempotent: the (user, collection) row is
    claimed first under a unique key, so double clicks and concurrent requests get the same copy (200), never a
    second one. An admin's later publish never touches it."""
    c = await store.get(collection_id)
    version_id = _readable_version(c, user_id, False)
    existing = await store.copy(user_id, collection_id)
    if version_id is None and existing is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Collection not found.")
    mine = False
    if existing is None:
        claimed = await store.claim_copy({"user_id": user_id, "source_collection_id": str(collection_id), "source_version_id": version_id})
        mine = claimed is not None
        existing = claimed or await store.copy(user_id, collection_id)
        if existing is None:
            raise HTTPException(status.HTTP_409_CONFLICT, "Your room is being prepared: try again in a moment.")
    copy = await _alive(existing, user_id, plan_store, design_store)
    if copy["plan_id"] and copy["design_id"]:
        response.status_code = status.HTTP_200_OK
        return {"plan_id": copy["plan_id"], "design_id": copy["design_id"], "collection_id": str(collection_id), "version_id": copy.get("source_version_id"), "existing": True}
    if not mine:
        # Another request may still be building it: wait. A claim left half made (a request that died, or a plan the
        # customer deleted) is taken over once it is stale, by its timestamp, so only one request rebuilds it.
        if not _stale(existing) or not await store.take_copy(existing):
            raise HTTPException(status.HTTP_409_CONFLICT, "Your room is being prepared: try again in a moment.")
    if version_id is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Collection not found.")
    scene = (await store.version(version_id))["scene"]
    title = body.title.strip() or c["name"]
    plan_id = copy["plan_id"]
    if not plan_id:
        plan = await plan_store.insert_plan({
            "owner_id": user_id, "name": title, "source": scene.get("source") or "dimensions", "source_image_url": scene.get("source_image_url"),
            "geometry": {**(scene.get("geometry") or {}), "room_set": True}, "items": scene.get("items") or [], "camera": scene.get("camera"), "warnings": scene.get("warnings") or [],
        })
        plan_id = plan["id"]
        await store.update_copy(existing["id"], {"plan_id": plan_id, "design_id": None, "source_version_id": version_id})
    else:
        plan = await plan_store.get_plan(str(plan_id), user_id)
    snap = snapshot(plan)
    data = validated({"schema": "sha2ty.design/1", "kind": plan_kind(snap), "plan": snap.model_dump(mode="json")})
    design = await _create(design_store, user_id, {"kind": data["kind"], "title": title, "plan_id": str(plan_id)}, data, f"From the collection “{c['name']}”")
    await store.update_copy(existing["id"], {"design_id": design["id"]})
    return {"plan_id": plan_id, "design_id": design["id"], "collection_id": str(collection_id), "version_id": version_id, "existing": False}


@router.delete("/{collection_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_collection(collection_id: UUID, user_id: User, admin: Admin, store: Store) -> None:
    await _managed(store, collection_id, admin)
    await store.update(collection_id, {"deleted_at": datetime.now(timezone.utc).isoformat(), "visibility": "private", "status": "draft"})
