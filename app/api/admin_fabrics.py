"""Admin portal: catalogue upholstery fabrics owned by the Sha2ty vendor. Admins are not Supabase users,
so these routes write with the service key. Customers see them first in the fabric picker."""

from __future__ import annotations

import uuid
from typing import Annotated, Any
from urllib.parse import urlparse
from uuid import UUID

import httpx
from fastapi.concurrency import run_in_threadpool
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status

from app.api.admin import require_admin
from app.api.admin_woods import IMAGE_TYPES, MAX_IMAGE
from app.core.config import get_settings
from app.services.auth import service_headers
from app.services.cdn import CdnError
from app.services.platform import ensure_platform_vendor

router = APIRouter(prefix="/api/admin/fabrics", tags=["admin"], dependencies=[Depends(require_admin)])

COLUMNS = "id,name,texture_url,tile_m,price_per_m,description,product_url,created_at"
COLUMNS_LEGACY = "id,name,texture_url,tile_m,price_per_m,description,created_at"
Text = Annotated[str, Form()]


async def _postgrest(request: Request, method: str, path: str, json: dict[str, Any] | None = None) -> httpx.Response:
    client: httpx.AsyncClient = request.app.state.auth_http
    headers = {**service_headers(get_settings()), "Prefer": "return=representation"}
    return await client.request(method, f"{_rest()}/{path}", headers=headers, **({} if json is None else {"json": json}))


def _without_product_url(row: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if k != "product_url"}


async def _image(file: UploadFile | None, vendor_id: str, request: Request) -> str | None:
    if file is None or not file.filename:
        return None
    ext = IMAGE_TYPES.get(file.content_type or "")
    if not ext:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Use a JPG, PNG or WebP image.")
    data = await file.read(MAX_IMAGE + 1)
    if len(data) > MAX_IMAGE:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "The image is larger than 15 MB.")
    try:
        return await run_in_threadpool(request.app.state.cdn.upload, f"{vendor_id}/fabrics/{uuid.uuid4()}.{ext}", data, file.content_type)
    except CdnError as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "Could not store the image.") from exc


def _rest() -> str:
    return f"{get_settings().supabase_url.rstrip('/')}/rest/v1"


async def _platform(request: Request) -> dict[str, Any]:
    return await ensure_platform_vendor(get_settings(), request.app.state.auth_http, request.app.state.cdn)


def _price(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Enter a price per metre.") from None
    if not 0 <= value <= 1e9:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Price per metre is out of range.")
    return value


def _link(raw: str) -> str:
    url = raw.strip()
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Enter a product link (http or https).")
    if len(url) > 500:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "The product link is too long.")
    return url


def _tile(raw: str) -> float:
    try:
        cm = float(raw)
    except ValueError:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Pattern repeat must be a number of cm.") from None
    if not 1 <= cm <= 500:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Pattern repeat is between 1 and 500 cm.")
    return cm / 100


def _fields(name: str, price: str, link: str, tile_cm: str) -> dict[str, Any]:
    url = _link(link)
    return {
        "name": name.strip()[:120] or "Fabric",
        "price_per_m": _price(price),
        "description": url,
        "product_url": url,
        "tile_m": _tile(tile_cm or "30"),
        "kind": "fabric",
    }


@router.get("")
async def list_fabrics(request: Request) -> dict[str, Any]:
    vendor = await _platform(request)
    query = f"fabrics?vendor_id=eq.{vendor['id']}&kind=eq.fabric&select={COLUMNS}&order=created_at.desc"
    rows = await _postgrest(request, "GET", query)
    if rows.status_code >= 400:
        rows = await _postgrest(request, "GET", query.replace(COLUMNS, COLUMNS_LEGACY))
    if rows.status_code >= 400:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Run supabase/fabrics.sql first.")
    return {"fabrics": rows.json()}


@router.post("")
async def create_fabric(
    request: Request, name: Text, price: Text, link: Text, image: Annotated[UploadFile, File()], tile_cm: Text = "30",
) -> dict[str, Any]:
    vendor = await _platform(request)
    row = _fields(name, price, link, tile_cm)
    texture = await _image(image, vendor["id"], request)
    if not texture:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Add a fabric photo.")
    row.update(vendor_id=vendor["id"], texture_url=texture)
    response = await _postgrest(request, "POST", f"fabrics?select={COLUMNS}", row)
    if response.status_code >= 400:
        response = await _postgrest(request, "POST", f"fabrics?select={COLUMNS_LEGACY}", _without_product_url(row))
    if response.status_code >= 400:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "Could not save the fabric.")
    return {"fabric": response.json()[0]}


@router.patch("/{fabric_id}")
async def update_fabric(
    fabric_id: UUID, request: Request, name: Text, price: Text, link: Text,
    tile_cm: Text = "30", image: Annotated[UploadFile | None, File()] = None,
) -> dict[str, Any]:
    vendor = await _platform(request)
    row = _fields(name, price, link, tile_cm)
    if texture := await _image(image, vendor["id"], request):
        row["texture_url"] = texture
    path = f"fabrics?id=eq.{fabric_id}&vendor_id=eq.{vendor['id']}&kind=eq.fabric&select={COLUMNS}"
    response = await _postgrest(request, "PATCH", path, row)
    if response.status_code >= 400:
        response = await _postgrest(request, "PATCH", path.replace(COLUMNS, COLUMNS_LEGACY), _without_product_url(row))
    if response.status_code >= 400:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "Could not save the fabric.")
    if not response.json():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Fabric not found.")
    return {"fabric": response.json()[0]}


@router.delete("/{fabric_id}")
async def delete_fabric(fabric_id: UUID, request: Request) -> dict[str, Any]:
    vendor = await _platform(request)
    response = await request.app.state.auth_http.delete(
        f"{_rest()}/fabrics?id=eq.{fabric_id}&vendor_id=eq.{vendor['id']}&kind=eq.fabric",
        headers={**service_headers(get_settings()), "Prefer": "return=representation"},
    )
    if response.status_code >= 400:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "Could not delete the fabric.")
    if not response.json():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Fabric not found.")
    return {"deleted": str(fabric_id)}
