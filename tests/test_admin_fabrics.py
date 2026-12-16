"""Admin catalogue fabrics: admin-only, written to the Sha2ty vendor's fabric rows only."""

import json

import httpx
from fastapi.testclient import TestClient

from app.api import admin_fabrics
from app.api.admin import issue_token
from app.core.config import get_settings
from app.main import app

PLATFORM = "99999999-9999-9999-9999-999999999999"
FABRIC = "22222222-2222-2222-2222-222222222222"


class FakeDb:
    def __init__(self):
        self.calls: list[tuple[str, str, dict]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        self.calls.append((request.method, str(request.url), body))
        if request.method == "GET":
            return httpx.Response(200, json=[{"id": FABRIC, "name": "Linen", "price_per_m": 250}])
        return httpx.Response(200, json=[{"id": FABRIC, **body}])


class FakeCdn:
    def upload(self, key, data, content_type=None):
        return f"https://cdn.test/{key}"


def client(db: FakeDb, monkeypatch) -> TestClient:
    async def platform(_request):
        return {"id": PLATFORM}

    monkeypatch.setattr(admin_fabrics, "_platform", platform)
    test = TestClient(app)
    app.state.auth_http = httpx.AsyncClient(transport=httpx.MockTransport(db))
    app.state.cdn = FakeCdn()
    return test


def test_fabrics_are_admin_only():
    test = TestClient(app)
    assert test.get("/api/admin/fabrics").status_code == 401
    assert test.post("/api/admin/fabrics", data={"name": "x", "price": "10", "link": "https://shop.example/linen"}).status_code == 401


def test_admin_lists_edits_and_adds_fabrics_on_the_platform_vendor(monkeypatch):
    db = FakeDb()
    test = client(db, monkeypatch)
    admin = {"X-Admin-Token": issue_token(get_settings())[0]}

    listed = test.get("/api/admin/fabrics", headers=admin).json()["fabrics"]
    assert listed[0]["name"] == "Linen"

    form = {"name": "Grey linen", "price": "180", "link": "https://shop.example/grey-linen"}
    saved = test.patch(f"/api/admin/fabrics/{FABRIC}", headers=admin, data=form)
    assert saved.status_code == 200, saved.text
    method, url, body = db.calls[-1]
    assert method == "PATCH" and f"vendor_id=eq.{PLATFORM}" in url and "kind=eq.fabric" in url
    assert body["price_per_m"] == 180 and body["product_url"] == form["link"] and body["description"] == form["link"]

    added = test.post("/api/admin/fabrics", headers=admin, data=form, files={"image": ("linen.jpg", b"jpg", "image/jpeg")})
    assert added.status_code == 200, added.text
    _, _, body = db.calls[-1]
    assert body["vendor_id"] == PLATFORM and body["kind"] == "fabric" and body["texture_url"].startswith(f"https://cdn.test/{PLATFORM}/fabrics/")

    assert test.post("/api/admin/fabrics", headers=admin, data={**form, "link": "not-a-url"}, files={"image": ("linen.jpg", b"jpg", "image/jpeg")}).status_code == 422
    assert test.post("/api/admin/fabrics", headers=admin, data={**form, "price": "nope"}, files={"image": ("linen.jpg", b"jpg", "image/jpeg")}).status_code == 422
    assert test.post("/api/admin/fabrics", headers=admin, data=form, files={"image": ("x.gif", b"gif", "image/gif")}).status_code == 422
