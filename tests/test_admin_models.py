"""The admin's list of every model with its owner: vendors', Sha2ty's and customers' private ones."""

import httpx
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.api import admin
from app.core.config import Settings
from app.main import app
from app.api.admin import issue_token

SB = "https://sb.example"


def test_admin_sees_every_model_and_its_owner(monkeypatch):
    settings = Settings(supabase_url=SB, supabase_service_role_key=SecretStr("srv"), admin_password=SecretStr("pw"), admin_session_secret=SecretStr("s" * 32))
    monkeypatch.setattr(admin, "get_settings", lambda: settings)

    def db(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/models"):
            return httpx.Response(200, json=[
                {"id": "m1", "title": "Oslo sofa", "main_image_url": "main.webp", "status": "ready", "vendor_id": "v1", "created_at": "2026-11-02", "vendors": {"name": "Oslo Studio", "email": "o@studio.example", "platform": False, "status": "approved"}},
                {"id": "m2", "title": "Sha2ty bed", "status": "ready", "vendor_id": "p1", "created_at": "2026-11-01", "vendors": {"name": "Sha2ty", "email": "", "platform": True, "status": "approved"}},
            ])
        if path.endswith("/user_models"):
            return httpx.Response(200, json=[{"id": "u1", "title": "Grandma's chair", "status": "ready", "owner_id": "c1", "created_at": "2026-11-03", "glb_url": "x.glb"}])
        if path.endswith("/auth/v1/admin/users"):
            return httpx.Response(200, json={"users": [{"id": "c1", "email": "sara@example.com", "user_metadata": {"full_name": "Sara A"}}]})
        return httpx.Response(404)

    with TestClient(app) as client:
        app.state.auth_http = httpx.AsyncClient(transport=httpx.MockTransport(db))
        assert client.get("/api/admin/models").status_code == 401
        rows = client.get("/api/admin/models", headers={"X-Admin-Token": issue_token(settings)[0]}).json()["models"]
    assert [(r["title"], r["kind"], r["owner"]["name"]) for r in rows] == [("Grandma's chair", "customer", "Sara A"), ("Oslo sofa", "vendor", "Oslo Studio"), ("Sha2ty bed", "platform", "Sha2ty")]
    assert rows[1]["thumbnail_url"] == "main.webp"
    assert rows[0]["owner"]["email"] == "sara@example.com" and "owner_id" not in rows[0]


def test_admin_edits_and_deletes_any_listing(monkeypatch):
    settings = Settings(supabase_url=SB, supabase_service_role_key=SecretStr("srv"), admin_password=SecretStr("pw"), admin_session_secret=SecretStr("s" * 32))
    monkeypatch.setattr(admin, "get_settings", lambda: settings)
    used, free = "00000000-0000-0000-0000-000000000001", "00000000-0000-0000-0000-000000000002"
    sent = []

    def db(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/floor_plans"):
            return httpx.Response(200, json=[{"id": "room"}] if used in request.url.params["items"] else [])
        sent.append((request.method, request.url.params["id"], request.content))
        return httpx.Response(200, json=[{"id": "m"}])

    with TestClient(app) as client:
        app.state.auth_http = httpx.AsyncClient(transport=httpx.MockTransport(db))
        assert client.patch(f"/api/admin/models/{free}", json={"listed": False}).status_code == 401
        assert client.delete(f"/api/admin/models/{free}").status_code == 401
        as_admin = {"X-Admin-Token": issue_token(settings)[0]}
        assert client.patch(f"/api/admin/models/{free}", headers=as_admin, json={"width_m": 190}).status_code == 422  # centimetres
        assert client.patch(f"/api/admin/models/{free}", headers=as_admin, json={"main_image_url": "https://elsewhere.test/x.png"}).status_code == 422
        assert client.patch(f"/api/admin/models/{free}", headers=as_admin, json={"vendor_id": "x"}).status_code == 422  # not editable
        assert client.delete(f"/api/admin/models/{used}", headers=as_admin).status_code == 409
        assert not sent
        assert client.patch(f"/api/admin/models/{free}", headers=as_admin, json={"listed": False, "price": None}).status_code == 200
        assert sent[-1][0] == "PATCH" and b'"listed":false' in sent[-1][2].replace(b" ", b"")
        assert client.delete(f"/api/admin/models/{free}", headers=as_admin).status_code == 204
        assert client.delete(f"/api/admin/models/{used}?force=true", headers=as_admin).status_code == 204
        assert [s[0] for s in sent] == ["PATCH", "DELETE", "DELETE"]
