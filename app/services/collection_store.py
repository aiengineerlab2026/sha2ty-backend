"""room_collections / room_collection_versions in Supabase (supabase/room_collections.sql), with the service key. The
API decides who may read or write; every write here names its owner."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import UUID

import logging

import httpx
from fastapi import HTTPException, status

from app.core.config import Settings
from app.services.auth import service_headers

FIELDS = ("id,owner_id,vendor_id,made_by,visibility,status,room_type,name,description,reference_images,thumbnail_url,room,"
          "plan_id,source_collection_id,current_version_id,published_version_id,version_count,created_at,updated_at")


logger = logging.getLogger(__name__)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class CollectionStore:
    def __init__(self, settings: Settings, client: httpx.AsyncClient):
        self.client = client
        self.settings = settings
        self.base = f"{settings.supabase_url.rstrip('/')}/rest/v1"

    async def _call(self, method: str, path: str, what: str, **kwargs: Any) -> Any:
        headers = {**service_headers(self.settings), "Prefer": "return=representation"}
        try:
            response = await self.client.request(method, f"{self.base}/{path}", headers=headers, **kwargs)
        except httpx.HTTPError as exc:
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"Could not {what}.") from exc
        text = response.text
        if "room_collection_copies" in text and ("does not exist" in text or "schema cache" in text or "PGRST205" in text):
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Room copies are not set up yet: run backend/supabase/room_collection_copies.sql.")
        if "room_collection" in text and ("does not exist" in text or "schema cache" in text or "PGRST205" in text):
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Room collections are not set up yet: run backend/supabase/room_collections.sql.")
        # A column the database does not have yet: the newer migration was not run.
        if response.status_code == 400 and ("PGRST204" in text or "Could not find the" in text) and "room_generation" in path:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Furniture from photos is not set up yet: run backend/supabase/room_generation.sql in Supabase.")
        if response.status_code == 409 or "23505" in text:
            raise HTTPException(status.HTTP_409_CONFLICT, "Someone saved this collection meanwhile: reload it and save again.")
        if response.status_code >= 400:
            logger.warning("Supabase refused to %s (%s): %s", what, response.status_code, text[:400])
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"Could not {what}.")
        return response.json() if response.content else None

    async def public(self, room_type: str | None, limit: int, offset: int) -> list[dict[str, Any]]:
        query = f"room_collections?visibility=eq.public&status=eq.published&deleted_at=is.null&select={FIELDS}&order=updated_at.desc&limit={limit}&offset={offset}"
        if room_type:
            query += f"&room_type=eq.{room_type}"
        return await self._call("GET", query, "list the collections")

    async def mine(self, owner: str) -> list[dict[str, Any]]:
        return await self._call("GET", f"room_collections?owner_id=eq.{owner}&deleted_at=is.null&select={FIELDS}&order=updated_at.desc&limit=200", "list your collections")

    async def get(self, collection_id: UUID) -> dict[str, Any]:
        rows = await self._call("GET", f"room_collections?id=eq.{collection_id}&deleted_at=is.null&select={FIELDS}", "load the collection")
        if not rows:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Collection not found.")
        return rows[0]

    async def version(self, version_id: str) -> dict[str, Any]:
        rows = await self._call("GET", f"room_collection_versions?id=eq.{version_id}&select=*", "load the version")
        if not rows:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Version not found.")
        return rows[0]

    async def versions(self, collection_id: UUID) -> list[dict[str, Any]]:
        return await self._call("GET", f"room_collection_versions?collection_id=eq.{collection_id}&select=id,number,note,created_at&order=number.desc", "list versions")

    async def insert(self, row: dict[str, Any]) -> dict[str, Any]:
        return (await self._call("POST", "room_collections", "create the collection", json=row))[0]

    async def update(self, collection_id: UUID, fields: dict[str, Any]) -> dict[str, Any]:
        rows = await self._call("PATCH", f"room_collections?id=eq.{collection_id}&deleted_at=is.null", "update the collection", json=fields)
        if not rows:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Collection not found.")
        return rows[0]

    async def add_version(self, row: dict[str, Any]) -> dict[str, Any]:
        """Numbered by the caller; the (collection, number) unique key refuses a second save of the same number."""
        return (await self._call("POST", "room_collection_versions", "save the version", json=row))[0]

    async def vendor_status(self, user_id: str) -> str | None:
        rows = await self._call("GET", f"vendors?id=eq.{user_id}&select=status", "check your vendor account")
        return (rows[0].get("status") or "approved") if rows else None

    async def models(self, ids: list[str]) -> list[dict[str, Any]]:
        if not ids:
            return []
        return await self._call("GET", f"models?id=in.({','.join(ids)})&select=id,vendor_id,status,glb_url,vendors(platform)", "check the furniture")

    async def user_models(self, ids: list[str]) -> list[dict[str, Any]]:
        if not ids:
            return []
        return await self._call(
            "GET",
            f"user_models?id=in.({','.join(ids)})&select=id,title,status,glb_url,source_glb_url,width_m,height_m,depth_m,category,source,components",
            "check private furniture",
        )

    async def insert_unlisted_model(self, row: dict[str, Any]) -> dict[str, Any]:
        """A collection piece: ready in the catalogue but not a shop listing (publishable with the room)."""
        try:
            return await self.insert_model("models", {**row, "listed": False})
        except HTTPException:
            return await self.insert_model("models", {k: v for k, v in row.items() if k != "listed"})

    # ---- customers' copies (supabase/room_collection_copies.sql): one per user and collection ----

    async def copy(self, user_id: str, collection_id: UUID) -> dict[str, Any] | None:
        rows = await self._call("GET", f"room_collection_copies?user_id=eq.{user_id}&source_collection_id=eq.{collection_id}&select=*", "load your room")
        return rows[0] if rows else None

    async def copy_for_plan(self, user_id: str, plan_id: str) -> dict[str, Any] | None:
        rows = await self._call("GET", f"room_collection_copies?user_id=eq.{user_id}&plan_id=eq.{plan_id}&select=*", "load your room")
        return rows[0] if rows else None

    async def claim_copy(self, row: dict[str, Any]) -> dict[str, Any] | None:
        """Insert the (user, collection) row; None when it already exists (the unique key decides, never a race)."""
        headers = {**service_headers(self.settings), "Prefer": "return=representation,resolution=ignore-duplicates"}
        try:
            response = await self.client.post(f"{self.base}/room_collection_copies?on_conflict=user_id,source_collection_id", headers=headers, json=row)
        except httpx.HTTPError as exc:
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, "Could not prepare your room.") from exc
        if "room_collection_copies" in response.text and ("does not exist" in response.text or "PGRST205" in response.text):
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Room copies are not set up yet: run backend/supabase/room_collection_copies.sql.")
        if response.status_code == 409 or "23505" in response.text:
            return None
        if response.status_code >= 400:
            logger.warning("Supabase refused to claim a room copy (%s): %s", response.status_code, response.text[:400])
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, "Could not prepare your room.")
        rows = response.json() if response.content else []
        return rows[0] if rows else None

    async def take_copy(self, row: dict[str, Any]) -> bool:
        """Take over a stale claim: only if nobody touched it since it was read (its updated_at), so one request wins."""
        stamp = str(row.get("updated_at")).replace("+", "%2B")
        rows = await self._call("PATCH", f"room_collection_copies?id=eq.{row['id']}&updated_at=eq.{stamp}", "prepare your room", json={"updated_at": _now()})
        return bool(rows)

    async def update_copy(self, copy_id: str, fields: dict[str, Any]) -> dict[str, Any]:
        rows = await self._call("PATCH", f"room_collection_copies?id=eq.{copy_id}", "save your room", json={**fields, "updated_at": _now()})
        return rows[0] if rows else {}

    # ---- room generation jobs (supabase/room_generation.sql) ----

    async def insert_job(self, row: dict[str, Any]) -> dict[str, Any]:
        return (await self._call("POST", "room_generation_jobs", "start the room analysis", json=row))[0]

    async def job(self, job_id: UUID, owner: str) -> dict[str, Any]:
        rows = await self._call("GET", f"room_generation_jobs?id=eq.{job_id}&owner_id=eq.{owner}&select=*", "load the job")
        if not rows:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found.")
        return rows[0]

    async def jobs_for(self, collection_id: UUID, owner: str) -> list[dict[str, Any]]:
        return await self._call("GET", f"room_generation_jobs?collection_id=eq.{collection_id}&owner_id=eq.{owner}&select=id,method,status,created_at,updated_at&order=created_at.desc&limit=20", "list the jobs")

    async def update_job(self, job_id: UUID, fields: dict[str, Any]) -> dict[str, Any]:
        rows = await self._call("PATCH", f"room_generation_jobs?id=eq.{job_id}", "update the job", json={**fields, "updated_at": _now()})
        return rows[0] if rows else {}

    async def items(self, job_id: UUID) -> list[dict[str, Any]]:
        return await self._call("GET", f"room_generation_items?job_id=eq.{job_id}&select=*&order=created_at.asc", "load the items")

    async def insert_items(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [(await self._call("POST", "room_generation_items", "queue the furniture", json=row))[0] for row in rows]

    async def update_item(self, item_id: str, fields: dict[str, Any], only_if: str | None = None) -> dict[str, Any] | None:
        """`only_if`: a status the item must still have (claims it once: two polls never start it twice)."""
        cond = f"&status=eq.{only_if}" if only_if else ""
        rows = await self._call("PATCH", f"room_generation_items?id=eq.{item_id}{cond}", "update the item", json={**fields, "updated_at": _now()})
        return rows[0] if rows else None

    async def insert_model(self, table: str, row: dict[str, Any]) -> dict[str, Any]:
        return (await self._call("POST", table, "save the generated model", json=row))[0]
