"""Customer designs with an immutable version history (supabase/designs.sql, app/schemas/design.py).

Every write is here: the body is validated against the shared design schema, ownership is checked on each query
(service key), file URLs must be the user's own uploads, and the catalogue source of an item design is taken from
the database, never from the client. Saving, restoring and duplicating only ever add versions.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from pydantic import ValidationError

from app.core.config import get_settings
from app.schemas.design import (
    DesignData,
    DuplicateBody,
    FromModelBody, FromUserModelBody,
    FromPlanBody,
    ItemDesign,
    ItemEdits,
    PartDocument,
    PlanSnapshot,
    RenameBody,
    RestoreBody,
    SaveVersionBody,
    SourceModel,
    plan_kind,
)
from app.services.auth import user_id_from_bearer
from app.services.cdn import file_prefixes
from app.services.design_store import DesignStore
from app.services.plan_store import PlanStore
from app.services.price_guide import price_guide
from app.services.shopper_choices import shopper_choice_errors

router = APIRouter(prefix="/api/designs", tags=["designs"])


async def current_user(request: Request, authorization: Annotated[str | None, Header()] = None) -> str:
    return await user_id_from_bearer(authorization, get_settings(), request.app.state.auth_http)


def designs(request: Request) -> DesignStore:
    return DesignStore(get_settings(), request.app.state.auth_http)


def plans(request: Request) -> PlanStore:
    return PlanStore(get_settings(), request.app.state.auth_http)


User = Annotated[str, Depends(current_user)]
Designs = Annotated[DesignStore, Depends(designs)]
Plans = Annotated[PlanStore, Depends(plans)]


# ---- file URLs ----


def _public_prefixes(user_id: str) -> tuple[str, ...]:
    r2, supabase = file_prefixes(get_settings())
    return (f"{r2}{user_id}/", f"{supabase}cads/{user_id}/")


def own_file(url: str | None, user_id: str, what: str) -> str | None:
    """A GLB or thumbnail a version points at: only the user's own uploads (cads/<user id>/…)."""
    if url is None:
        return None
    if not url.startswith(_public_prefixes(user_id)) or ".." in url:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"The {what} must be a file you uploaded.")
    return url


def check_files(edits: ItemEdits, user_id: str) -> None:
    """The customer's replacement 3D file must be their own upload."""
    own_file(edits.base_glb_url, user_id, "model file")
    check_textures(edits)


# The site's built-in wood textures (frontend public/woods), e.g. /woods/mdf.jpg.
BUILT_IN_TEXTURE = re.compile(r"/woods/[a-z0-9_-]+\.(?:jpg|png|webp)")


def check_textures(edits: ItemEdits) -> None:
    """Texture images: any file in the platform's storage (the user's uploads or a vendor's texture library), or one
    of the site's built-in wood textures. Browser-only blob: URLs would not survive a reload, so they are refused."""
    prefixes = file_prefixes(get_settings())
    for part, edit in edits.material_edits.items():
        for url in (edit.mapUrl, edit.normalUrl, edit.roughnessUrl):
            if url is None or BUILT_IN_TEXTURE.fullmatch(url):
                continue
            if not url.startswith(prefixes) or ".." in url:
                raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"The texture of part {part!r} must be uploaded first.")


def validated(data: dict[str, Any]) -> dict[str, Any]:
    try:
        return DesignData.model_validate(data).dump()
    except ValidationError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, exc.errors(include_url=False, include_context=False)) from exc


def snapshot(plan: dict[str, Any]) -> PlanSnapshot:
    return PlanSnapshot(
        plan_id=plan["id"], name=plan.get("name") or "", source=plan.get("source") or "dimensions",
        source_image_url=plan.get("source_image_url"), geometry=plan.get("geometry") or {},
        items=plan.get("items") or [], camera=plan.get("camera"), warnings=plan.get("warnings") or [],
    )


def _num(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def with_scale(item: dict[str, Any]) -> dict[str, Any]:
    """`scale` from the saved size and the catalogue size (never the client's numbers)."""
    item.pop("scale", None)
    dims, src = item.get("dimensions"), item.get("source") or {}
    base = (src.get("width_m"), src.get("height_m"), src.get("depth_m"))
    if dims and all(base):
        item["scale"] = [round(dims[k] / b, 6) for k, b in zip(("width", "height", "depth"), base)]
    return item


async def _create(store: DesignStore, user_id: str, row: dict[str, Any], data: dict[str, Any], note: str, client_token: UUID | None = None, **version: Any) -> dict[str, Any]:
    if client_token:
        existing = await store.by_token(user_id, client_token)
        if existing:  # the same first save, sent again
            return await _full(store, existing)
        row = {**row, "client_token": str(client_token)}
    design = await store.insert_design({"owner_id": user_id, **row})
    try:
        current = await store.add_version(design["id"], user_id, data, note=note, **{"glb_url": None, "thumbnail_url": None, **version})
    except HTTPException:
        await store.remove_design_row(design["id"], user_id)
        raise
    return {**design, "current_version_id": current["id"], "version_count": current["number"], "current": current}


async def _full(store: DesignStore, design: dict[str, Any]) -> dict[str, Any]:
    current = await store.version(design["id"], version_id=design["current_version_id"]) if design.get("current_version_id") else None
    return {**design, "current": current}


# ---- reads ----


@router.get("")
async def list_designs(
    user_id: User, store: Designs, kind: Literal["item", "room", "apartment"] | None = None, plan_id: UUID | None = None,
    limit: int = 30, offset: int = 0,
) -> dict[str, Any]:
    limit, offset = max(1, min(limit, 100)), max(0, offset)
    return {"designs": unique_per_model(await store.list_designs(user_id, kind, plan_id, limit, offset)), "limit": limit, "offset": offset}


def unique_per_model(designs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One design per source model (catalogue or the customer's own): newest first. Leftovers from before uniqueness
    are hidden. ponytail: per page; a DB unique index once old duplicates are merged."""
    seen: set[str] = set()
    out = []
    for d in designs:
        src = (((d.get("current") or {}).get("data") or {}).get("item") or {}).get("source") or {}
        key = str(d.get("source_model_id") or src.get("model_id") or "")
        if key and key in seen:
            continue
        if key:
            seen.add(key)
        out.append(d)
    return out


@router.get("/library")
async def customised_models(user_id: User, store: Designs, limit: int = 50, offset: int = 0) -> dict[str, Any]:
    """The planner's "My customised models": the user's item designs with their latest version."""
    limit, offset = max(1, min(limit, 100)), max(0, offset)
    return {"models": unique_per_model(await store.library(user_id, limit, offset)), "limit": limit, "offset": offset}


# Before /{design_id}: a literal path, not a design id.
@router.get("/price-guide")
async def price_guide_for(model_id: UUID, user_id: User, store: Designs, width: float | None = None, height: float | None = None, depth: float | None = None) -> dict[str, Any]:
    """A per-piece price range for a customised model from vendors' bids on earlier requests for the same listing
    (app/services/price_guide.py), or no range when there are too few. Customers may not read other requests' bids,
    so only these aggregates leave the server."""
    del user_id  # signed-in customers only
    tasks = await store._call(
        "GET", f"freelance_tasks?select=id,spec&spec->design->source->>model_id=eq.{model_id}&order=created_at.desc&limit=200", "load earlier requests",
    )
    requests = [{"id": t["id"], "quantity": (t.get("spec") or {}).get("quantity") or 1, "dimensions": ((t.get("spec") or {}).get("design") or {}).get("dimensions")} for t in tasks]
    bids: list[dict[str, Any]] = []
    if requests:
        ids = ",".join(r["id"] for r in requests)
        try:
            bids = await store._call("GET", f"task_bids?select=task_id,price,price_basis,quantity,status&task_id=in.({ids})", "load earlier bids")
        except HTTPException:  # before bid_terms.sql: no basis / quantity columns
            bids = await store._call("GET", f"task_bids?select=task_id,price,status&task_id=in.({ids})", "load earlier bids")
    size = {"width": width, "height": height, "depth": depth} if width and height and depth else None
    return price_guide(requests, bids, size)


@router.get("/{design_id}")
async def get_design(design_id: UUID, user_id: User, store: Designs) -> dict[str, Any]:
    return await _full(store, await store.get_design(design_id, user_id))


@router.get("/{design_id}/versions")
async def list_versions(design_id: UUID, user_id: User, store: Designs) -> dict[str, Any]:
    await store.get_design(design_id, user_id)
    return {"versions": await store.versions(design_id)}


@router.get("/{design_id}/versions/{number}")
async def get_version(design_id: UUID, number: int, user_id: User, store: Designs) -> dict[str, Any]:
    await store.get_design(design_id, user_id)
    return await store.version(design_id, number)


def check_choices(item: dict[str, Any], components: Any) -> None:
    """Only what the vendor lets customers add or swap (app/services/shopper_choices.py)."""
    errors = shopper_choice_errors(item, components if isinstance(components, dict) else None)
    if errors:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, " ".join(errors[:3]))


async def source_components(store: DesignStore, source: dict[str, Any], user_id: str) -> Any:
    """The listing's part document now (what its vendor offers), for a design of a catalogue model; None for the
    customer's own model (no vendor's rules apply)."""
    if source.get("source_type") == "user" or not source.get("model_id"):
        return None
    try:
        return (await store.catalog_model(UUID(str(source["model_id"])), user_id)).get("components")
    except HTTPException as exc:
        if exc.status_code == status.HTTP_404_NOT_FOUND:  # the listing was withdrawn: the design keeps what it had
            return None
        raise


# ---- creating ----


@router.post("/from-model", status_code=status.HTTP_201_CREATED)
async def from_model(body: FromModelBody, user_id: User, store: Designs) -> dict[str, Any]:
    """Customise a catalogue model: the design references the listing; the vendor's model is never changed."""
    model = await store.catalog_model(body.model_id, user_id)
    w, h, d = (_num(model.get(k)) for k in ("width_m", "height_m", "depth_m"))
    platform = bool((model.get("vendors") or {}).get("platform"))
    item = ItemDesign(
        source=SourceModel(
            model_id=model["id"], title=model.get("title") or "", vendor_id=model.get("vendor_id"),
            source_type="platform" if platform else "vendor",
            glb_url=model["glb_url"], source_glb_url=model.get("source_glb_url"), width_m=w, height_m=h, depth_m=d,
        ),
        dimensions={"width": w, "height": h, "depth": d} if w and h and d else None,
        components=PartDocument.model_validate(model["components"]) if isinstance(model.get("components"), dict) else None,
    )
    fields = item.model_dump(mode="json", exclude_none=True)
    if body.item is not None:  # the first save carries the customer's edits: v1 is what they saved
        check_files(body.item, user_id)
        check_choices(body.item.model_dump(mode="json", exclude_none=True), model.get("components"))
        fields = {**fields, **body.item.model_dump(mode="json", exclude_none=True), "source": fields["source"]}
    data = validated({"schema": "sha2ty.design/1", "kind": "item", "item": with_scale(fields)})
    # One design per model: customising it again opens the design the customer already has (their edits, if sent,
    # are saved there as a new version) instead of starting a second one.
    existing = await store.by_model(user_id, body.model_id)
    if existing:
        if body.item is not None:
            current = await store.version(existing["id"], version_id=existing["current_version_id"])
            # The design keeps the source it started from.
            data = validated({**data, "item": {**data["item"], "source": current["data"]["item"]["source"]}})
            if data != validated({**current["data"], "item": with_scale(dict(current["data"]["item"]))}):
                await store.add_version(
                    str(existing["id"]), user_id, data, glb_url=own_file(body.glb_url, user_id, "model file"),
                    thumbnail_url=own_file(body.thumbnail_url, user_id, "thumbnail"), note=body.note or "Saved", client_token=body.client_token,
                )
            if existing.get("draft") and not body.draft:  # saved for real now: no longer a draft
                await store.update_design(UUID(str(existing["id"])), user_id, {"draft": False})
            existing = await store.get_design(UUID(str(existing["id"])), user_id)
        return await _full(store, existing)
    return await _create(
        store, user_id,
        {"kind": "item", "title": body.title.strip() or model.get("title") or "", "source_model_id": str(body.model_id),
         **({"draft": True} if body.draft else {}),
         "thumbnail_url": own_file(body.thumbnail_url, user_id, "thumbnail") or model.get("thumbnail_url") or model.get("source_image_url")},
        data, body.note or ("Saved" if body.item is not None else "Started from the catalogue"),
        client_token=body.client_token,
        glb_url=own_file(body.glb_url, user_id, "model file"), thumbnail_url=own_file(body.thumbnail_url, user_id, "thumbnail"),
    )


@router.post("/from-user-model", status_code=status.HTTP_201_CREATED)
async def from_user_model(body: FromUserModelBody, user_id: User, store: Designs) -> dict[str, Any]:
    """Customise the user's own model (user_models) like a catalogue one: sizes, parts and materials, then request
    it from vendors (open to all: the model is the customer's, no vendor owns it). The private model is never changed."""
    model = await store.user_model(body.user_model_id, user_id)
    w, h, d = (_num(model.get(k)) for k in ("width_m", "height_m", "depth_m"))
    item = ItemDesign(
        source=SourceModel(
            model_id=model["id"], title=model.get("title") or "", vendor_id=None, source_type="user",
            glb_url=model["glb_url"], source_glb_url=model.get("source_glb_url"), width_m=w, height_m=h, depth_m=d,
        ),
        dimensions={"width": w, "height": h, "depth": d} if w and h and d else None,
        components=PartDocument.model_validate(model["components"]) if isinstance(model.get("components"), dict) else None,
    )
    data = validated({"schema": "sha2ty.design/1", "kind": "item", "item": with_scale(item.model_dump(mode="json", exclude_none=True))})
    existing = await store.by_user_model(user_id, body.user_model_id)
    if existing:
        return await _full(store, existing)
    return await _create(
        store, user_id,
        # source_model_id stays empty: it references catalogue listings, and this model is not one.
        {"kind": "item", "title": body.title.strip() or model.get("title") or "", "thumbnail_url": model.get("thumbnail_url") or model.get("source_image_url")},
        data, "Started from my model",
    )


@router.post("/from-plan", status_code=status.HTTP_201_CREATED)
async def from_plan(body: FromPlanBody, user_id: User, store: Designs, plan_store: Plans) -> dict[str, Any]:
    """A room or apartment design from one of the user's saved plans (its first version is the plan as saved)."""
    plan = await plan_store.get_plan(str(body.plan_id), user_id)
    snap = snapshot(plan)
    kind = body.kind or plan_kind(snap)
    data = validated({"schema": "sha2ty.design/1", "kind": kind, "plan": snap.model_dump(mode="json")})
    return await _create(
        store, user_id, {"kind": kind, "title": body.title.strip() or plan.get("name") or "", "plan_id": str(body.plan_id)},
        data, "Saved from the planner",
    )


# ---- versions ----


@router.post("/{design_id}/versions", status_code=status.HTTP_201_CREATED)
async def save_version(design_id: UUID, body: SaveVersionBody, user_id: User, store: Designs, plan_store: Plans) -> dict[str, Any]:
    design = await store.get_design(design_id, user_id)
    if body.expected_version is not None and body.expected_version != design["version_count"]:
        raise HTTPException(status.HTTP_409_CONFLICT, "This design was saved elsewhere meanwhile: reopen it to see the latest version.")
    previous = (await store.version(design_id, version_id=design["current_version_id"]))["data"]
    if design["kind"] == "item":
        if body.item is None:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Send the item's edits.")
        check_files(body.item, user_id)
        # The catalogue source stays as it was when the design started.
        item = {**body.item.model_dump(mode="json", exclude_none=True), "source": previous["item"]["source"]}
        check_choices(item, await source_components(store, previous["item"]["source"], user_id))
        data = validated({"schema": "sha2ty.design/1", "kind": "item", "item": with_scale(item)})
    else:
        if not design.get("plan_id"):
            raise HTTPException(status.HTTP_409_CONFLICT, "This design's plan was deleted; restore a version to keep working on it.")
        snap = snapshot(await plan_store.get_plan(str(design["plan_id"]), user_id))
        data = validated({"schema": "sha2ty.design/1", "kind": design["kind"], "plan": snap.model_dump(mode="json")})
    before = {**previous, "item": with_scale(dict(previous["item"]))} if design["kind"] == "item" else previous
    if data == validated(before):
        # Nothing changed: no new version (the editor says so). The current one is returned as it is.
        current = await store.version(design_id, version_id=design["current_version_id"])
        return {**{k: v for k, v in current.items() if k != "data"}, "unchanged": True}
    saved = await store.add_version(
        str(design_id), user_id, data, glb_url=own_file(body.glb_url, user_id, "model file"),
        thumbnail_url=own_file(body.thumbnail_url, user_id, "thumbnail"), note=body.note, client_token=body.client_token,
    )
    if design["kind"] == "item":
        # Its requests follow the saved model (vendors see the latest), then older versions go.
        followed = await store.follow_requests(design, {**saved, "data": data})
        await store.prune_versions(str(design_id), saved["id"])  # a customised model keeps one version: the latest
        # The editor then captures the model views again for those requests (their pictures showed the old model).
        return {**saved, "requests": followed}
    return saved


@router.post("/{design_id}/restore", status_code=status.HTTP_201_CREATED)
async def restore_version(design_id: UUID, body: RestoreBody, user_id: User, store: Designs, plan_store: Plans) -> dict[str, Any]:
    """An earlier version becomes the newest one (history is kept). Room and apartment designs also put it back
    into the planner's working plan, so the planner opens what was restored."""
    design = await store.get_design(design_id, user_id)
    old = await store.version(design_id, body.number)
    data = validated(old["data"])
    if design["kind"] != "item":
        plan = data["plan"]
        fields = {k: plan.get(k) for k in ("name", "source", "source_image_url", "geometry", "items", "camera", "warnings")}
        try:
            if not design.get("plan_id"):
                raise HTTPException(status.HTTP_404_NOT_FOUND)
            await plan_store.update_plan(str(design["plan_id"]), user_id, fields)
        except HTTPException as exc:
            if exc.status_code != status.HTTP_404_NOT_FOUND:
                raise
            created = await plan_store.insert_plan({"owner_id": user_id, **fields})  # the working plan was deleted
            await store.update_design(design_id, user_id, {"plan_id": created["id"]})
            data["plan"]["plan_id"] = created["id"]
    return await store.add_version(
        str(design_id), user_id, data, glb_url=old.get("glb_url"), thumbnail_url=old.get("thumbnail_url"),
        note=f"Restored version {body.number}", restored_from=old["id"], client_token=body.client_token,
    )


@router.post("/{design_id}/duplicate", status_code=status.HTTP_201_CREATED)
async def duplicate_design(design_id: UUID, body: DuplicateBody, user_id: User, store: Designs, plan_store: Plans) -> dict[str, Any]:
    """A new design whose first version is a copy of this one's (current or chosen) version. Room and apartment
    copies get their own working plan, so editing one never changes the other."""
    design = await store.get_design(design_id, user_id)
    if design["kind"] == "item":
        raise HTTPException(status.HTTP_409_CONFLICT, "You already have this model in My models. Open it instead of making a copy.")
    old = await store.version(design_id, body.number) if body.number else await store.version(design_id, version_id=design["current_version_id"])
    data = validated(old["data"])
    row: dict[str, Any] = {"kind": design["kind"], "title": body.title.strip() or f"{design['title']} (copy)"[:200],
                           "source_model_id": design.get("source_model_id"), "thumbnail_url": old.get("thumbnail_url") or design.get("thumbnail_url")}
    if design["kind"] != "item":
        plan = data["plan"]
        created = await plan_store.insert_plan({"owner_id": user_id, **{k: plan.get(k) for k in ("name", "source", "source_image_url", "geometry", "items", "camera", "warnings")}})
        row["plan_id"] = created["id"]
        data["plan"]["plan_id"] = created["id"]
    return await _create(store, user_id, row, data, f"Copied from {design['title'] or 'a design'} v{old['number']}",
                         glb_url=old.get("glb_url"), thumbnail_url=old.get("thumbnail_url"))


# ---- design row ----


@router.patch("/{design_id}")
async def rename_design(design_id: UUID, body: RenameBody, user_id: User, store: Designs) -> dict[str, Any]:
    # A name given by the customer: the design is no longer a draft.
    return await store.update_design(design_id, user_id, {"title": body.title.strip(), "draft": False})


@router.delete("/{design_id}")
async def delete_design(design_id: UUID, user_id: User, store: Designs) -> dict[str, str]:
    """Soft delete: the design leaves the library; its versions stay for anything that references them."""
    await store.update_design(design_id, user_id, {"deleted_at": datetime.now(timezone.utc).isoformat()})
    return {"status": "deleted"}
