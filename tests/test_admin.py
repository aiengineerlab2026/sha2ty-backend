import json

import httpx
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.api import admin
from app.core.config import Settings
from app.main import app


def settings() -> Settings:
    return Settings(admin_session_secret="test-secret", admin_session_hours=1)


def test_tokens_are_signed_and_expire():
    s = settings()
    token, expires = admin.issue_token(s, now=1000)
    assert admin.token_valid(token, s, now=1000)
    assert not admin.token_valid(token, s, now=expires + 1)  # expired
    assert not admin.token_valid(f"{expires + 9999}.{token.split('.')[1]}", s, now=1000)  # extended by hand
    assert not admin.token_valid(token, Settings(admin_session_secret="other"), now=1000)  # other secret
    assert not admin.token_valid("garbage", s)


def test_login_and_protected_routes(monkeypatch):
    monkeypatch.setattr(admin, "get_settings", settings)
    client = TestClient(app)
    assert client.post("/api/admin/login", json={"username": "admin@admin.com", "password": "nope"}).status_code == 401
    ok = client.post("/api/admin/login", json={"username": "Admin@Admin.com", "password": "admin"})
    assert ok.status_code == 200 and ok.json()["token"]
    assert client.get("/api/admin/vendors").status_code == 401  # no token
    assert client.post("/api/admin/vendors/not-a-uuid/status", json={"status": "approved"}, headers={"X-Admin-Token": ok.json()["token"]}).status_code == 422


def test_vendor_signup_needs_company_and_location():
    client = TestClient(app)
    body = {"email": "a@b.co", "password": "abcdefg1", "kind": "vendor", "name": "", "location": ""}
    assert client.post("/api/vendor/register", json=body).status_code == 422


def test_admin_adds_a_vendor_with_optional_payment(monkeypatch):
    s = Settings(supabase_url="https://sb.test", supabase_service_role_key=SecretStr("srv"), admin_session_secret="s" * 32, admin_password=SecretStr("admin"))
    monkeypatch.setattr(admin, "get_settings", lambda: s)
    posted: list[object] = []

    def db(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/admin/users"):
            return httpx.Response(200, json={"id": "11111111-1111-1111-1111-111111111111"})
        if path.endswith("/vendors") and request.method == "POST":
            posted.append(json.loads(request.content))
            return httpx.Response(201, json=[posted[-1]])
        if path.endswith("/vendor_payment_methods"):
            posted.append(json.loads(request.content))
            return httpx.Response(201, json=[])
        return httpx.Response(404, json={"message": path})

    with TestClient(app) as client:
        app.state.auth_http = httpx.AsyncClient(transport=httpx.MockTransport(db))
        token = {"X-Admin-Token": admin.issue_token(s)[0]}
        assert client.post("/api/admin/vendors", json={"name": "Oak", "location": "Cairo", "work_type": "spaceships"}, headers=token).status_code == 422
        made = client.post("/api/admin/vendors", json={"name": "Oak Studio", "location": "Cairo", "description": "Dining sets", "work_type": "dining_room", "instapay": "01012345678"}, headers=token)
        assert made.status_code == 201, made.text
        assert made.json()["vendor"]["name"] == "Oak Studio" and made.json()["vendor"]["work_types"] == ["dining_room"]
        assert posted[0]["bio"] == "Dining sets" and posted[0]["status"] == "approved"
        assert posted[1]["kind"] == "instapay" and posted[1]["instapay_mobile"] == "01012345678"
