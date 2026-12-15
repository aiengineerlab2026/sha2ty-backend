from __future__ import annotations

from typing import Any
from urllib.parse import quote

import httpx
from fastapi import HTTPException, status

from app.core.config import Settings
from app.services.auth import service_headers

# A listing with a picture: the vendor's main image, the 3D model's render, the photo or a variant.
PICTURED = "or=(main_image_url.not.is.null,thumbnail_url.not.is.null,source_image_url.not.is.null,model_variants.not.is.null)"


class PlanStore:
    def __init__(self, settings: Settings, client: httpx.AsyncClient):
        self.settings = settings
        self.client = client
        self.base = f"{settings.supabase_url.rstrip('/')}/rest/v1"

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        headers = service_headers(self.settings)
        headers["Prefer"] = "return=representation"
        if extra:
            headers.update(extra)
        return headers

    async def catalog(self, query: str = "", vendor_id: str | None = None, limit: int = 40, offset: int = 0, model_id: str | None = None, require_3d: bool = True) -> dict[str, Any]:
        params = [
            # animation / parts: the movable parts and the part ids they name (the planner plays them), not the whole document.
            "select=id,title,description,production_days,price,price_unit,category,furniture_type,lighting_type,listed,shape,length2_m,width_m,height_m,depth_m,glb_url,states,source_image_url,main_image_url,thumbnail_url,vendor_id,status,animation:components->animation,parts:components->components,ar:components->ar,vendors!inner(id,name,logo_url,location),model_variants(image_url,sort_order)",
            "status=eq.ready",
            "vendors.status=eq.approved",  # only approved vendors sell (embedded filter + inner join)
            "order=title.asc",
            f"limit={limit}",
            f"offset={offset}",
        ]
        if require_3d:  # the plan builder places 3D models; the shop also lists photo-only ones
            params.append("glb_url=not.is.null")
        if vendor_id:
            params.append(f"vendor_id=eq.{vendor_id}")
        if model_id:
            params.append(f"id=eq.{model_id}")
            # One model (the editor customising it): its part list too, with each part's variants.
            params[0] += ",components"
        else:
            # Listings their vendor hid (drafts, tests) stay out of the shop; one asked for by id still opens (old links,
            # designs made from it). In the query, not after it: hidden rows must not use up the page's limit.
            params.append("listed=not.is.false")
            params.append(PICTURED)  # nor do models without any picture
        if query:
            params.append(f"title=ilike.{quote('%' + query + '%')}")
        response = await self.client.get(f"{self.base}/models?{'&'.join(params)}", headers=self._headers())
        # A newer migration (pricing / categories / shape) not applied yet: drop only the columns the
        # database says are missing and serve the rest (prices stay when only `shape` is missing).
        optional = ["production_days", "price", "price_unit", "category", "furniture_type", "lighting_type", "listed", "shape", "length2_m", "main_image_url", "thumbnail_url", "states"]
        while response.status_code == 400:
            if "vendors.status=eq.approved" in params and "status" in response.text:
                params.remove("vendors.status=eq.approved")  # approval migration not applied yet
                response = await self.client.get(f"{self.base}/models?{'&'.join(params)}", headers=self._headers())
                continue
            missing = [c for c in optional if f"models.{c}" in response.text or f"'{c}'" in response.text]
            if not missing:
                break
            for c in missing:
                params[0] = params[0].replace(f"{c},", "")
                optional.remove(c)
            for c in missing:
                params = [p.replace(f"{c}.not.is.null,", "") if p.startswith("or=") else p for p in params]
            if "listed" in missing and "listed=not.is.false" in params:
                params.remove("listed=not.is.false")  # before models_listing.sql: nothing is hidden
            response = await self.client.get(f"{self.base}/models?{'&'.join(params)}", headers=self._headers())
        if response.status_code >= 400:
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, "Could not load the furniture catalog.")
        rows = response.json()
        groups: dict[str, dict[str, Any]] = {}
        for row in rows:
            vendor = row.get("vendors") or {}
            company_id = vendor.get("id") or row.get("vendor_id") or "unknown"
            groups.setdefault(
                company_id,
                {"id": company_id, "name": vendor.get("name") or "Unknown studio", "logo_url": vendor.get("logo_url"), "location": vendor.get("location") or "", "models": []},
            )
            variants = sorted(row.get("model_variants") or [], key=lambda item: item.get("sort_order") or 0)
            groups[company_id]["models"].append(
                {
                    "id": row["id"],
                    "title": row["title"],
                    "description": row.get("description") or "",
                    "price": _num(row.get("price")),
                    "price_unit": row.get("price_unit") or "item",
                    "category": row.get("category") or "furniture",
                    "furniture_type": row.get("furniture_type"),
                    "lighting_type": row.get("lighting_type"),
                    "shape": row.get("shape") or "straight",
                    "length2_m": _num(row.get("length2_m")),
                    "variants": [v["image_url"] for v in variants if v.get("image_url")],
                    "width_m": _num(row.get("width_m")),
                    "height_m": _num(row.get("height_m")),
                    "depth_m": _num(row.get("depth_m")),
                    "glb_url": row.get("glb_url"),
                    # The lighter copy for mobile AR (services/geometry_quality.py), when one is being made; the app
                    # falls back to glb_url when it is not there.
                    "ar_glb_url": (row.get("ar") or {}).get("url"),
                    # The open state of a wardrobe with two (supabase/model_states.sql); the row is the closed one.
                    "open_glb_url": ((row.get("states") or {}).get("open") or {}).get("glb_url"),
                    "thumbnail": row.get("main_image_url") or row.get("thumbnail_url") or (variants[0]["image_url"] if variants else None) or row.get("source_image_url"),  # the vendor's pick, else the saved 3D model
                    "render_url": row.get("thumbnail_url"),  # the 3D model's own render (no room around it), when saved
                    "company_id": company_id,
                    "company": groups[company_id]["name"],
                    "company_logo": groups[company_id]["logo_url"],
                    "company_location": groups[company_id]["location"],
                    "production_days": row.get("production_days"),
                    **({"components": row.get("components")} if model_id else {}),
                    # Models of several parts: the planner finds and plays their movable ones by these part ids.
                    **({"animation": row.get("animation"), "parts": row["parts"]} if len(row.get("parts") or []) > 1 else {}),
                }
            )
        return {"companies": list(groups.values()), "count": len(rows)}

    async def insert_plan(self, body: dict[str, Any]) -> dict[str, Any]:
        response = await self.client.post(f"{self.base}/floor_plans", headers=self._headers(), json=body)
        if response.status_code >= 400:
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, response.text[:300] or "Could not save the plan.")
        data = response.json()
        return data[0] if isinstance(data, list) else data

    async def get_plan(self, plan_id: str, owner_id: str) -> dict[str, Any]:
        response = await self.client.get(
            f"{self.base}/floor_plans?id=eq.{plan_id}&owner_id=eq.{owner_id}&select=*",
            headers=self._headers(),
        )
        rows = response.json() if response.status_code < 400 else []
        if not rows:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Plan not found.")
        return rows[0]

    async def list_plans(self, owner_id: str) -> list[dict[str, Any]]:
        response = await self.client.get(
            f"{self.base}/floor_plans?owner_id=eq.{owner_id}&select=id,name,updated_at,source&order=updated_at.desc",
            headers=self._headers(),
        )
        if response.status_code >= 400:
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, "Could not list plans.")
        return response.json()

    async def update_plan(self, plan_id: str, owner_id: str, body: dict[str, Any]) -> dict[str, Any]:
        response = await self.client.patch(
            f"{self.base}/floor_plans?id=eq.{plan_id}&owner_id=eq.{owner_id}",
            headers=self._headers(),
            json=body,
        )
        if response.status_code >= 400:
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, "Could not update the plan.")
        rows = response.json()
        if not rows:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Plan not found.")
        return rows[0] if isinstance(rows, list) else rows

    async def delete_plan(self, plan_id: str, owner_id: str) -> None:
        response = await self.client.delete(
            f"{self.base}/floor_plans?id=eq.{plan_id}&owner_id=eq.{owner_id}",
            headers=self._headers(),
        )
        if response.status_code >= 400:
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, "Could not delete the plan.")


def _num(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
