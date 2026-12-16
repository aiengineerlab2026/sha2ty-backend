"""The implementation routes end to end: the real FastAPI app, the real migration in Postgres, and a small
PostgREST stand-in that runs the backend's REST / RPC calls there as the service role (as Supabase would).
Skipped without a test Postgres (see test_implementation_db)."""

from __future__ import annotations

import json
import re
import uuid

import httpx
import pytest
from fastapi import Request
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.api import admin as admin_api
from app.api import designs as designs_api
from app.api import implementation as impl_api
from app.api import marketplace
from app.core.config import Settings
from app.main import app
from app.services import private_files
from tests.test_implementation_db import _connect, bid, dbname, method, run, task, user  # noqa: F401 - dbname is a fixture

psycopg = pytest.importorskip("psycopg")
from psycopg.types.json import Jsonb  # noqa: E402

SB = "https://sb.test"
JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 200
PDF = b"%PDF-1.7\n1 0 obj << /Type /Catalog >> endobj\n%%EOF"


class PostgrestShim:
    """Enough of PostgREST for these routes: table reads with eq / in / is filters, order and limit, inserts, updates,
    deletes, and RPC calls, all as the service role; database errors come back as PostgREST reports them."""

    def __init__(self, dbname: str):
        self.conn = _connect(dbname)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/rest/v1/")
        params = list(request.url.params.multi_items())
        try:
            with self.conn.transaction():
                self.conn.execute("set local role service_role")
                if path.startswith("rpc/"):
                    args = json.loads(request.content or b"{}")
                    names = ", ".join(f"{k} => %s" for k in args)
                    values = [Jsonb(v) if isinstance(v, (dict, list)) else v for v in args.values()]
                    row = self.conn.execute(f"select to_jsonb(public.{path[4:]}({names}))", values).fetchone()
                    return httpx.Response(200, json=row[0])
                where, values, order, limit, select = self._filters(params)
                table = f"public.{path}"
                if request.method == "GET":
                    extra = ", 'task', (select to_jsonb(x) from (select title from public.freelance_tasks f where f.id = t.task_id) x)" if "task:freelance_tasks" in select else ""
                    sql = f"select to_jsonb(t) || jsonb_build_object('_'::text, null{extra}) from {table} t{where}{order}{limit}"
                    rows = [{k: v for k, v in r[0].items() if k != "_"} for r in self.conn.execute(sql, values).fetchall()]
                    return httpx.Response(200, json=rows)
                if request.method == "POST":
                    body = json.loads(request.content)
                    cols = ", ".join(body)
                    rows = self.conn.execute(f"insert into {table} ({cols}) values ({', '.join(['%s'] * len(body))}) returning to_jsonb({path}.*)",
                                             [Jsonb(v) if isinstance(v, (dict, list)) else v for v in body.values()]).fetchall()
                    return httpx.Response(201, json=[r[0] for r in rows])
                if request.method == "PATCH":
                    body = json.loads(request.content)
                    sets = ", ".join(f"{k} = %s" for k in body)
                    rows = self.conn.execute(f"update {table} t set {sets}{where} returning to_jsonb(t)", [*body.values(), *values]).fetchall()
                    return httpx.Response(200, json=[r[0] for r in rows])
                if request.method == "DELETE":
                    rows = self.conn.execute(f"delete from {table} t{where} returning to_jsonb(t)", values).fetchall()
                    return httpx.Response(200, json=[r[0] for r in rows])
        except psycopg.Error as exc:
            code = exc.sqlstate or ""
            return httpx.Response(403 if code == "42501" else 400, json={"code": code, "message": exc.diag.message_primary or str(exc)})
        return httpx.Response(404)

    @staticmethod
    def _filters(params):
        clauses, values, order, limit, select = [], [], "", "", "*"
        for k, v in params:
            if k == "select":
                select = v
            elif k == "order":
                col, _, way = v.partition(".")
                order = f" order by {col} {'desc' if way.startswith('desc') else 'asc'}"
            elif k == "limit":
                limit = f" limit {int(v)}"
            elif v.startswith("eq."):
                clauses.append(f"t.{k}::text = %s")
                values.append(v[3:])
            elif v.startswith("in.("):
                clauses.append(f"t.{k}::text = any(%s)")
                values.append(v[4:-1].split(","))
            elif v == "is.null":
                clauses.append(f"t.{k} is null")
        return (" where " + " and ".join(clauses) if clauses else ""), values, order, limit, select


class FakeCdn:
    def __init__(self):
        self.private: dict[str, tuple[bytes, str]] = {}

    def put_private(self, key, data, content_type):
        assert key.startswith("private/")
        self.private[key] = (data, content_type)

    def get_private(self, key):
        data, kind = self.private[key]
        return {"Body": _Body(data), "ContentLength": len(data), "ContentType": kind}

    def get(self, key):  # the public route must never be asked for a private key
        raise AssertionError(f"public read of {key}")


class _Body:
    def __init__(self, data):
        self.data = data

    def iter_chunks(self, _size):
        yield self.data

    def close(self):
        pass


@pytest.fixture
def env(dbname, monkeypatch):  # noqa: F811
    settings = Settings(supabase_url=SB, supabase_service_role_key=SecretStr("srv"), admin_session_secret=SecretStr("admin-secret"))
    for module in (designs_api, marketplace, impl_api, admin_api):
        monkeypatch.setattr(module, "get_settings", lambda: settings)
    shim = PostgrestShim(dbname)
    http = httpx.AsyncClient(transport=httpx.MockTransport(shim))
    cdn = FakeCdn()

    def who(request: Request) -> str:
        return request.headers["x-test-user"]

    app.dependency_overrides[designs_api.current_user] = who
    with TestClient(app) as client:
        app.state.auth_http = http
        app.state.cdn = cdn
        db = _connect(dbname)
        customer, vendor, stranger = user(db), user(db, vendor=True), user(db, vendor=True)
        method(db, vendor)
        t = task(db, customer)
        b = bid(db, vendor, t)
        run(db, customer, "select public.accept_task_bid(%s)", (b,))
        token, _ = admin_api.issue_token(settings)
        yield {"client": client, "db": db, "cdn": cdn, "task": t, "customer": customer, "vendor": vendor, "stranger": stranger,
               "admin": {"x-admin-token": token}, "settings": settings}
        db.close()
    app.dependency_overrides.clear()
    shim.conn.close()


def as_(who):
    return {"x-test-user": who}


def upload(env, who, data=JPEG, name="receipt.jpg"):
    return env["client"].post(f"/api/tasks/{env['task']}/implementation/files", headers=as_(who), files={"file": (name, data, "image/jpeg")})


def test_a_payment_through_the_api(env):
    c, client, t = env["customer"], env["client"], env["task"]
    detail = client.get(f"/api/tasks/{t}/implementation", headers=as_(c))
    assert detail.status_code == 200 and detail.json()["role"] == "customer"
    assert detail.json()["summary"]["customer_next"] == "pay_initial"
    method_id = detail.json()["agreement"]["payment_instructions"][0]["id"]
    receipt = upload(env, c)
    assert receipt.status_code == 201, receipt.text
    body = {"action": "pay_initial", "key": "pay-once-1", "payload": {"amount": 6000, "method_id": method_id, "reference": "TX-9", "files": [receipt.json()["id"]]}}
    first = client.post(f"/api/tasks/{t}/implementation/actions", headers=as_(c), json=body)
    again = client.post(f"/api/tasks/{t}/implementation/actions", headers=as_(c), json=body)
    assert first.status_code == 200 and again.json() == first.json()
    payments = client.get(f"/api/tasks/{t}/implementation", headers=as_(env["vendor"])).json()["payments"]
    assert len(payments) == 1 and payments[0]["status"] == "submitted"
    ok = client.post(f"/api/tasks/{t}/implementation/actions", headers=as_(env["vendor"]), json={"action": "confirm_payment", "payload": {"payment_id": payments[0]["id"]}})
    assert ok.status_code == 200 and ok.json()["summary"]["initial_status"] == "confirmed"


def test_private_files_only_through_signed_links(env):
    c, client, t = env["customer"], env["client"], env["task"]
    up = upload(env, c, name="../../etc/‮password.jpg")
    assert up.status_code == 201
    assert up.json()["filename"] == "password.jpg"  # no folders, no bidi override
    url = up.json()["url"]
    got = client.get(url)
    assert got.status_code == 200 and got.content == JPEG
    assert got.headers["x-content-type-options"] == "nosniff" and "sandbox" in got.headers["content-security-policy"]
    assert "private" in got.headers["cache-control"]
    file_id = up.json()["id"]
    assert client.get(re.sub(r"signature=\w+", "signature=" + "0" * 64, url)).status_code == 403
    expires, sig = private_files.sign(file_id, env["settings"], now=0)  # long expired
    assert client.get(f"/api/implementation-files/{file_id}?expires={expires}&signature={sig}").status_code == 403
    key = next(iter(env["cdn"].private))
    assert client.get(f"/api/files/{key}").status_code == 404  # never through the public route
    # Strangers see nothing, not even the links.
    assert client.get(f"/api/tasks/{t}/implementation", headers=as_(env["stranger"])).status_code == 403
    assert upload(env, env["stranger"]).status_code == 403


def test_uploads_are_checked_by_content(env):
    c = env["customer"]
    assert upload(env, c, data=b"MZ\x90\x00 not a picture", name="photo.jpg").status_code == 422
    assert upload(env, c, data=b"", name="empty.jpg").status_code == 422
    assert upload(env, c, data=PDF.replace(b"<< /Type", b"<< /JavaScript (app.alert(1)) /Type"), name="invoice.pdf").status_code == 422
    pdf = upload(env, c, data=PDF, name="invoice.pdf")
    assert pdf.status_code == 201 and pdf.json()["content_type"] == "application/pdf"
    assert "attachment" in env["client"].get(pdf.json()["url"]).headers["content-disposition"]
    assert env["client"].post("/api/files", headers=as_(c), files={"file": ("x.jpg", JPEG, "image/jpeg")}, data={"folder": "private/x"}).status_code == 422


def test_refusals_say_what_went_wrong(env):
    c, v, client, t = env["customer"], env["vendor"], env["client"], env["task"]
    post = lambda who, body: client.post(f"/api/tasks/{t}/implementation/actions", headers=as_(who), json=body)  # noqa: E731
    assert post(c, {"action": "materials_ready"}).status_code == 403
    assert post(env["stranger"], {"action": "materials_ready"}).status_code == 403
    assert post(c, {"action": "pay_initial", "payload": {"amount": 1, "method_id": str(uuid.uuid4()), "reference": "x"}}).status_code == 422
    assert post(c, {"action": "pay_initial", "payload": {"password": "1234"}}).status_code == 422  # no such field, ever
    assert post(v, {"action": "pause"}).status_code == 422  # not a party action
    assert post(v, {"action": "start_execution"}).status_code == 409  # not yet
    rev = client.get(f"/api/tasks/{t}/implementation", headers=as_(v)).json()["summary"]["revision"]
    stale = post(v, {"action": "material_update", "revision": rev + 5, "payload": {"note": "x", "files": [upload(env, v).json()["id"]]}})
    assert stale.status_code == 409 and "Reload" in stale.json()["detail"]


def test_complaints_and_the_admin(env):
    c, v, client, t, admin = env["customer"], env["vendor"], env["client"], env["task"], env["admin"]
    opened = client.post(f"/api/tasks/{t}/complaints", headers=as_(c), json={"category": "delay", "description": "Nothing has started in two weeks.",
                                                                            "files": [upload(env, c).json()["id"]]})
    assert opened.status_code == 201
    complaint = opened.json()["complaint"]
    assert client.post(f"/api/tasks/{t}/complaints", headers=as_(env["stranger"]), json={"category": "other", "description": "I am not part of this."}).status_code == 403
    # The admin console needs its session.
    assert client.get("/api/admin/complaints").status_code == 401
    listed = client.get("/api/admin/complaints", headers=admin).json()["complaints"]
    assert any(x["id"] == complaint and x["task"]["title"] == "Walnut bed" for x in listed)
    assert any(n["kind"] == "complaint_opened" for n in client.get("/api/admin/notifications", headers=admin).json()["notifications"])
    assert client.post("/api/admin/notifications/read", headers=admin).status_code == 204
    full = client.get(f"/api/admin/tasks/{t}/implementation", headers=admin).json()
    assert full["complaints"][0]["category"] == "delay"
    assert any(f["linked_type"] == "complaint" for f in full["files"])
    # Pausing holds the parties until the admin resumes.
    assert client.post(f"/api/admin/tasks/{t}/implementation/actions", headers=admin, json={"action": "pause", "payload": {"note": "Reviewing the complaint"}}).status_code == 200
    blocked = client.post(f"/api/tasks/{t}/implementation/actions", headers=as_(v), json={"action": "materials_ready"})
    assert blocked.status_code == 409 and "paused" in blocked.json()["detail"]
    assert client.post(f"/api/complaints/{complaint}/responses", headers=as_(v), json={"body": "Wood supplier was late; starting Monday."}).status_code == 201
    assert client.post(f"/api/admin/complaints/{complaint}/responses", headers=admin, json={"body": "Resolved: work starts Monday.", "status": "resolved"}).status_code == 200
    assert client.post(f"/api/admin/tasks/{t}/implementation/actions", headers=admin, json={"action": "resume", "payload": {"note": "Complaint resolved"}}).status_code == 200
    assert client.post(f"/api/tasks/{t}/implementation/actions", headers=as_(v), json={"action": "materials_ready"}).status_code == 200


def test_complain_on_a_request_before_hire(env):
    c, v, client, admin = env["customer"], env["vendor"], env["client"], env["admin"]
    t = task(env["db"], c)
    bid(env["db"], v, t)
    opened = client.post(f"/api/tasks/{t}/complaints", headers=as_(c), json={"category": "other", "description": "Asked to pay outside Sha2ty."})
    assert opened.status_code == 201
    listed = client.get("/api/admin/complaints", headers=admin).json()["complaints"]
    assert any(x["id"] == opened.json()["complaint"] and x["description"].startswith("Asked to pay") for x in listed)
    mine = client.get(f"/api/tasks/{t}/complaints", headers=as_(c))
    assert mine.status_code == 200 and any(x["id"] == opened.json()["complaint"] for x in mine.json()["complaints"])
    assert client.post(f"/api/tasks/{t}/implementation/files", headers=as_(c), files={"file": ("shot.jpg", JPEG, "image/jpeg")}).status_code == 201


def test_accepted_requests_cannot_be_deleted(env):
    client, t = env["client"], env["task"]
    gone = client.delete(f"/api/tasks/{t}", headers=as_(env["customer"]))
    assert gone.status_code == 409
    assert client.delete(f"/api/admin/tasks/{t}", headers=env["admin"]).status_code == 409
    assert env["db"].execute("select count(*) from public.freelance_tasks where id = %s", (t,)).fetchone()[0] == 1
