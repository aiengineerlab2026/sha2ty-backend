"""Room photo → reviewed pieces → one generation per unique piece (the existing pipeline, stubbed at its HTTP edge) →
models saved and placed in the collection's room; a failed piece retried alone."""

from __future__ import annotations

import io
import json

import httpx
import pytest
from PIL import Image

import app.api.room_jobs as jobs
from app.services import vision
from tests.test_collections import _admin, _as, env  # noqa: F401 - the fixture
from tests.test_designs import ALICE
from tests.test_room_scene import READING


class FakeCdn:
    def __init__(self):
        self.private: dict[str, bytes] = {}

    def put_private(self, key, data, kind):
        self.private[key] = data

    def get_private(self, key):
        return {"Body": io.BytesIO(self.private[key]), "ContentLength": len(self.private[key])}

    def upload(self, key, data, kind=None):
        return f"https://cdn.test/{key}"


def _jpeg() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (320, 200), (200, 190, 180)).save(buf, "JPEG")
    return buf.getvalue()


@pytest.fixture
def room(env, monkeypatch):  # noqa: F811
    fake, client = env
    from app.main import app

    cdn = FakeCdn()
    app.state.cdn = cdn
    from pydantic import SecretStr

    import app.api.collections as col
    from app.core.config import Settings
    from tests.test_designs import SB

    settings = Settings(supabase_url=SB, supabase_service_role_key=SecretStr("srv"))
    app.state.auth_http = httpx.AsyncClient(transport=httpx.MockTransport(fake))
    monkeypatch.setattr(jobs, "get_settings", lambda: settings)
    monkeypatch.setattr(col, "get_settings", lambda: settings)
    import app.services.private_files  # noqa: F401 - signs with the same settings

    async def model(*_):
        return "gpt-test"

    async def ask(content, schema, name, *_):
        assert name == "room_scene" and content[1]["image_url"].startswith("data:image/jpeg;base64,")
        return json.dumps(READING)

    monkeypatch.setattr(vision, "current_model", model)
    monkeypatch.setattr(vision, "configured", lambda *_: True)
    monkeypatch.setattr(vision, "client_for", lambda *_: None)
    monkeypatch.setattr(vision, "ask_json", ask)

    async def provider(*_):
        return "meshy"

    async def usage(*_):
        return {"meshy": 1}

    async def platform(*_):
        return False

    PLATFORM = str(__import__("uuid").UUID(int=99))
    fake.tables["vendors"].append({"id": PLATFORM, "status": "approved", "platform": True})

    async def sha2ty(*_):
        return {"id": PLATFORM, "platform": True}

    monkeypatch.setattr(jobs.generator_setting, "current", provider)
    monkeypatch.setattr(jobs, "generation_usage", usage)
    monkeypatch.setattr(jobs, "is_platform", platform)
    monkeypatch.setattr("app.api.collections.ensure_platform_vendor", sha2ty)
    # The single-photo pipeline at its HTTP edge: the sofa takes a task, the pouf is ready at once, the side table fails.
    calls = {"generate": [], "polls": 0}

    def generator(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/vendor/generate":
            kind = next(line for line in request.content.decode("latin-1").split("\r\n") if line and not line.startswith(("--", "Content")) and line in ("L-shaped sofa", "pouf", "side table", "table lamp"))
            calls["generate"].append(kind)
            if kind == "L-shaped sofa":
                return httpx.Response(200, json={"task_id": "t-sofa", "provider": "meshy", "status": "PENDING"})
            if kind == "side table" and calls["generate"].count("side table") == 1:
                return httpx.Response(422, json={"detail": "The photo could not be read."})
            return httpx.Response(200, json={"task_id": kind, "provider": "meshy", "status": "SUCCEEDED", "glb_url": f"https://cdn.test/{kind}.glb", "components": {"validation": {"ok": True}}})
        if request.url.path == "/api/vendor/tasks/t-sofa":
            calls["polls"] += 1
            return httpx.Response(200, json={"task_id": "t-sofa", "status": "SUCCEEDED", "progress": 100, "glb_url": "https://cdn.test/sofa.glb"})
        return httpx.Response(404, json={"detail": "?"})

    monkeypatch.setattr(jobs, "_internal", lambda request: httpx.AsyncClient(transport=httpx.MockTransport(generator), base_url="http://internal"))
    yield fake, client, cdn, calls


def test_a_room_photo_becomes_reviewed_generated_and_placed_furniture(room):
    fake, client, cdn, calls = room
    c = client.post("/api/collections", json={"name": "Living room", "room_type": "living_room"}, headers=_admin(ALICE)).json()
    made = client.post(f"/api/collections/{c['id']}/jobs/room-photo", files={"photo": ("room.jpg", _jpeg(), "image/jpeg")}, headers=_admin(ALICE))
    assert made.status_code == 201, made.text
    job = made.json()
    assert job["status"] == "review" and not calls["generate"]  # nothing generated before the review
    objects = {o["id"]: o for o in job["scene"]["objects"]}
    assert set(objects) == {"sofa", "pouf", "pouf_2", "side", "lamp"}
    assert objects["sofa"]["image_url"].startswith(f"/api/collections/jobs/{job['id']}/files/sofa.png?expires=")
    assert any(k.endswith("/sofa.png") for k in cdn.private)  # cut-outs are private
    # The photo is served only through its signed link.
    assert client.get(objects["sofa"]["image_url"]).status_code == 200
    assert client.get(objects["sofa"]["image_url"].replace("signature=", "signature=x")).status_code == 403
    # Review: the room is 5 m wide, the sofa is 2.6 m; four unique pieces cost four tries.
    review = {"width_m": 5, "depth_m": 4.5, "height_m": 2.7, "objects": [{**o, "width_m": 2.6} if o["id"] == "sofa" else o for o in job["scene"]["objects"]]}
    assert client.put(f"/api/collections/jobs/{job['id']}/review", json=review, headers=_as(ALICE)).status_code == 200
    cost = client.get(f"/api/collections/jobs/{job['id']}/cost", headers=_as(ALICE)).json()
    assert cost["tries"] == 4  # the two poufs are one model
    out = client.post(f"/api/collections/jobs/{job['id']}/confirm", headers=_as(ALICE)).json()
    assert len(out["items"]) == 4
    while out["status"] == "generating":
        out = client.post(f"/api/collections/jobs/{job['id']}/advance", headers=_as(ALICE)).json()
    by = {i["object_id"]: i for i in out["items"]}
    assert by["side"]["status"] == "failed" and by["sofa"]["status"] == "done" and by["pouf"]["status"] == "done"
    plan = next(p for p in fake.tables["floor_plans"] if p["id"] == c["plan_id"])
    placed = {i["instanceId"]: i for i in plan["items"]}
    assert set(placed) == {"room-sofa", "room-pouf", "room-pouf_2", "room-lamp"}
    assert "support_id" not in placed["room-lamp"]  # its table failed: never linked to a piece that is not there
    assert placed["room-pouf"]["modelId"] == placed["room-pouf_2"]["modelId"]
    assert placed["room-sofa"]["width_m"] == 2.6 and placed["room-sofa"]["measurement"] == "estimated"
    assert plan["geometry"]["extents"]["width"] == 5  # the room as reviewed
    assert len([m for m in fake.tables["models"] if m.get("source") == "photo" and m.get("listed") is False]) == 3
    # The failed side table alone is retried: nothing else is generated again.
    before = list(calls["generate"])
    retried = client.post(f"/api/collections/jobs/{job['id']}/items/{by['side']['id']}/retry", headers=_as(ALICE)).json()
    assert calls["generate"][len(before):] == ["side table"]
    assert {i["object_id"]: i["status"] for i in retried["items"]}["side"] == "done"
    after = {i["instanceId"]: i for i in next(p for p in fake.tables["floor_plans"] if p["id"] == c["plan_id"])["items"]}
    assert "room-side" in after and after["room-lamp"]["support_id"] == "room-side"  # now on its table
    assert after["room-sofa"]["modelId"] == placed["room-sofa"]["modelId"]  # finished pieces are not made again
    # The room saves as a collection version (its scene passes the checks).
    assert client.post(f"/api/collections/{c['id']}/versions", json={}, headers=_admin(ALICE)).status_code == 201


def test_someone_else_cannot_see_or_drive_a_job(room):
    fake, client, cdn, calls = room
    from tests.test_designs import BOB

    c = client.post("/api/collections", json={"name": "Salon", "room_type": "salon"}, headers=_admin(ALICE)).json()
    job = client.post(f"/api/collections/{c['id']}/jobs/room-photo", files={"photo": ("room.jpg", _jpeg(), "image/jpeg")}, headers=_admin(ALICE)).json()
    assert client.get(f"/api/collections/jobs/{job['id']}", headers=_as(BOB)).status_code == 404
    assert client.post(f"/api/collections/jobs/{job['id']}/confirm", headers=_as(BOB)).status_code == 404
    assert client.post(f"/api/collections/{c['id']}/jobs/room-photo", files={"photo": ("room.jpg", _jpeg(), "image/jpeg")}, headers=_as(BOB)).status_code == 404


def test_more_pieces_than_tries_left_is_refused_before_generating(room, monkeypatch):
    fake, client, cdn, calls = room

    async def usage(*_):
        return {"meshy": 10**6}

    monkeypatch.setattr(jobs, "generation_usage", usage)
    c = client.post("/api/collections", json={"name": "Bedroom", "room_type": "bedroom"}, headers=_admin(ALICE)).json()
    job = client.post(f"/api/collections/{c['id']}/jobs/room-photo", files={"photo": ("room.jpg", _jpeg(), "image/jpeg")}, headers=_admin(ALICE)).json()
    r = client.post(f"/api/collections/jobs/{job['id']}/confirm", headers=_as(ALICE))
    assert r.status_code == 429 and not calls["generate"]


def test_the_same_room_photo_is_read_once(room, monkeypatch):
    fake, client, _, _ = room
    asked = []

    async def ask(*_):
        asked.append(1)
        return json.dumps(READING)

    monkeypatch.setattr(vision, "ask_json", ask)
    c = client.post("/api/collections", json={"name": "Cairo", "room_type": "living_room"}, headers=_admin(ALICE)).json()
    for _ in range(2):
        made = client.post(f"/api/collections/{c['id']}/jobs/room-photo", files={"photo": ("room.jpg", _jpeg(), "image/jpeg")}, headers=_admin(ALICE))
        assert made.status_code == 201, made.text
    assert len(asked) == 1 and len(fake.tables["vision_cache"]) == 1
