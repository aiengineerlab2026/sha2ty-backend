"""Room Collections API: only admins manage originals; customers get one private copy each (idempotent, race-safe)."""

from __future__ import annotations

import json
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import httpx
import pytest
from fastapi import Request
from fastapi.testclient import TestClient
from pydantic import SecretStr

import app.api.collections as col
import app.api.designs as api
from app.core.config import Settings
from app.main import app
from app.schemas.collection import inventory, scene_errors
from app.services.collection_store import CollectionStore
from app.services.design_store import DesignStore
from app.services.plan_store import PlanStore
from tests.test_designs import ALICE, BOB, FILES, MODEL, SB, VENDOR, FakeSupabase


class CopiesSupabase(FakeSupabase):
    """The fake with room_collection_copies' unique (user_id, source_collection_id) key, as PostgREST applies it to an
    insert with on_conflict + resolution=ignore-duplicates (nothing returned for a duplicate)."""

    lock = threading.Lock()  # the database's unique index is atomic: so is this check-and-insert

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/room_collection_copies"):
            with self.lock:
                return self._claim(request)
        return super().__call__(request)

    def _claim(self, request: httpx.Request) -> httpx.Response:
        assert "ignore-duplicates" in request.headers.get("prefer", "")
        row = json.loads(request.content)
        if any(r["user_id"] == row["user_id"] and r["source_collection_id"] == row["source_collection_id"] for r in self.tables["room_collection_copies"]):
            return httpx.Response(201, json=[])
        row = {"id": str(uuid.uuid4()), "plan_id": None, "design_id": None, "created_at": _now(), "updated_at": _now(), **row}
        self.tables["room_collection_copies"].append(row)
        return httpx.Response(201, json=[row])


@pytest.fixture
def env(monkeypatch):
    fake = CopiesSupabase()
    fake.tables.update({"room_collections": [], "room_collection_versions": [], "vendors": [{"id": VENDOR, "status": "approved"}],
                        "room_generation_jobs": [], "room_generation_items": [], "user_models": [], "room_collection_copies": [], "vision_cache": []})
    settings = Settings(supabase_url=SB, supabase_service_role_key=SecretStr("srv"))
    http = httpx.AsyncClient(transport=httpx.MockTransport(fake))
    monkeypatch.setattr(api, "get_settings", lambda: settings)
    monkeypatch.setattr(col, "get_settings", lambda: settings)
    app.dependency_overrides[col.collections] = lambda: CollectionStore(settings, http)
    app.dependency_overrides[col.plans] = lambda: PlanStore(settings, http)
    app.dependency_overrides[api.designs] = lambda: DesignStore(settings, http)
    app.dependency_overrides[api.plans] = lambda: PlanStore(settings, http)

    def user(request: Request) -> str:
        return request.headers.get("x-test-user", ALICE)

    def maybe(request: Request) -> str | None:
        return request.headers.get("x-test-user")

    app.dependency_overrides[col.current_user] = user
    app.dependency_overrides[api.current_user] = user
    app.dependency_overrides[col.maybe_user] = maybe
    def admin(request: Request) -> bool:
        return request.headers.get("x-test-admin") == "1"

    app.dependency_overrides[col.is_admin] = admin
    yield fake, TestClient(app)
    app.dependency_overrides.clear()


def _as(user):
    return {"x-test-user": user}


def _admin(user):
    """Signed in as `user` with the admin session too (only admins add room collections)."""
    return {**_as(user), "x-test-admin": "1"}


def _item(iid, x=1.0, z=1.0, **extra):
    return {"instanceId": iid, "modelId": MODEL, "title": "Oslo bed", "glbUrl": f"{FILES}/{VENDOR}/bed.glb", "width_m": 1.8, "height_m": 1.1, "depth_m": 2.1,
            "x": x, "y": 0, "z": z, "rotation_y": 90, "mount": "floor", "warnings": [], **extra}


def _furnish(fake, collection, items):
    plan = next(p for p in fake.tables["floor_plans"] if p["id"] == collection["plan_id"])
    plan["items"] = items


def _published(fake, client, items=None, name="Oslo bedroom"):
    """An admin's collection, saved and published (the admin session acts as the platform vendor)."""
    c = client.post("/api/collections", json={"name": name, "room_type": "bedroom", "width": 4.5, "depth": 4}, headers=_admin(VENDOR)).json()
    _furnish(fake, c, items or [_item("bed"), _item("pouf-1", 2.5, 3), _item("pouf-2", 3.2, 3)])
    assert client.post(f"/api/collections/{c['id']}/versions", json={"expected_version": 0}, headers=_admin(VENDOR)).status_code == 201
    assert client.post(f"/api/collections/{c['id']}/publish", json={}, headers=_admin(VENDOR)).status_code == 200
    return c


def _now():
    return datetime.now(timezone.utc).isoformat()


def test_an_admin_builds_saves_and_publishes_a_collection_customers_see_and_copy(env):
    fake, client = env
    made = client.post("/api/collections", json={"name": "Oslo bedroom", "room_type": "bedroom", "width": 4.5, "depth": 4}, headers=_admin(VENDOR))
    assert made.status_code == 201, made.text
    c = made.json()
    assert c["made_by"] == "admin" and c["visibility"] == "private" and c["plan_id"]
    # Nobody else sees a draft.
    assert client.get(f"/api/collections/{c['id']}", headers=_as(BOB)).status_code == 404
    assert client.get(f"/api/collections/{c['id']}").status_code == 404
    _furnish(fake, c, [_item("bed"), _item("pouf-1", 2.5, 3), _item("pouf-2", 3.2, 3)])
    # Without the admin session even its creator cannot save, publish or change it.
    assert client.post(f"/api/collections/{c['id']}/versions", json={"expected_version": 0}, headers=_as(VENDOR)).status_code == 404
    saved = client.post(f"/api/collections/{c['id']}/versions", json={"expected_version": 0}, headers=_admin(VENDOR))
    assert saved.status_code == 201, saved.text
    assert saved.json()["version_count"] == 1
    # A save based on an older version is refused, not overwritten.
    assert client.post(f"/api/collections/{c['id']}/versions", json={"expected_version": 0}, headers=_admin(VENDOR)).status_code == 409
    assert client.post(f"/api/collections/{c['id']}/publish", json={}, headers=_as(VENDOR)).status_code == 404
    assert client.post(f"/api/collections/{c['id']}/publish", json={}, headers=_as(BOB)).status_code == 404
    pub = client.post(f"/api/collections/{c['id']}/publish", json={}, headers=_admin(VENDOR))
    assert pub.status_code == 200, pub.text
    assert pub.json()["status"] == "published" and pub.json()["made_by"] == "admin"
    # Visitors read the published version, never the working plan.
    seen = client.get(f"/api/collections/{c['id']}").json()
    assert seen["version"]["number"] == 1 and "plan_id" not in seen and not seen["can_edit"] and seen["my_copy"] is None
    assert len(seen["version"]["scene"]["items"]) == 3
    assert [c2["id"] for c2 in client.get("/api/collections?room_type=bedroom").json()["collections"]] == [c["id"]]
    assert client.get(f"/api/collections/{c['id']}", headers=_admin(BOB)).json()["can_edit"]
    # A customer's copy: their own plan (a room set) and room design with the same arrangement; the collection is unchanged.
    copy = client.post(f"/api/collections/{c['id']}/customise", json={}, headers=_as(ALICE))
    assert copy.status_code == 201, copy.text
    plan = next(p for p in fake.tables["floor_plans"] if p["id"] == copy.json()["plan_id"])
    assert plan["owner_id"] == ALICE and [i["instanceId"] for i in plan["items"]] == ["bed", "pouf-1", "pouf-2"]
    assert plan["geometry"]["room_set"] is True
    design = next(d for d in fake.tables["designs"] if d["id"] == copy.json()["design_id"])
    assert design["owner_id"] == ALICE and design["kind"] == "room" and design["plan_id"] == plan["id"]
    assert len(fake.tables["room_collection_versions"]) == 1
    assert client.get(f"/api/collections/{c['id']}", headers=_as(ALICE)).json()["my_copy"] == {"plan_id": plan["id"], "design_id": design["id"]}


def test_publish_promotes_generated_pieces_missing_from_the_catalogue(env):
    """A room generated from photos keeps the piece ids even if the catalogue row was never written (or was
    later removed): publish writes unlisted ready models and accepts the room."""
    fake, client = env
    chair, table = str(uuid.UUID(int=41)), str(uuid.UUID(int=42))
    c = client.post("/api/collections", json={"name": "Dining", "room_type": "dining_room", "width": 4, "depth": 4}, headers=_admin(VENDOR)).json()
    _furnish(fake, c, [
        _item("chair-1", modelId=chair, title="modern_dining_chair"),
        _item("table", x=2.0, modelId=table, title="modern_dining_table"),
        _item("chair-2", x=2.5, modelId=chair, title="modern_dining_chair"),
    ])
    assert client.post(f"/api/collections/{c['id']}/versions", json={"expected_version": 0}, headers=_admin(VENDOR)).status_code == 201
    pub = client.post(f"/api/collections/{c['id']}/publish", json={}, headers=_admin(VENDOR))
    assert pub.status_code == 200, pub.text
    by_id = {m["id"]: m for m in fake.tables["models"]}
    assert by_id[chair]["status"] == "ready" and by_id[chair]["listed"] is False and by_id[chair]["vendor_id"] == VENDOR
    assert by_id[table]["title"] == "modern_dining_table" and by_id[table]["listed"] is False


def test_customers_and_vendors_cannot_manage_collections(env):
    fake, client = env
    c = _published(fake, client)
    for who in (ALICE, BOB, VENDOR):
        assert client.patch(f"/api/collections/{c['id']}", json={"name": "Hacked"}, headers=_as(who)).status_code == 404
        assert client.post(f"/api/collections/{c['id']}/publish", json={"visibility": "private"}, headers=_as(who)).status_code == 404
        assert client.delete(f"/api/collections/{c['id']}", headers=_as(who)).status_code == 404
        assert client.get(f"/api/collections/{c['id']}/versions", headers=_as(who)).status_code == 404
        assert client.post(f"/api/collections/{c['id']}/glb", files={"file": ("a.glb", b"glTF", "model/gltf-binary")}, headers=_as(who)).status_code == 404
    assert fake.tables["room_collections"][0]["name"] == "Oslo bedroom" and fake.tables["room_collections"][0]["status"] == "published"
    assert client.patch(f"/api/collections/{c['id']}", json={"name": "Oslo bedroom II"}, headers=_admin(BOB)).status_code == 200


def test_customise_twice_returns_the_same_copy(env):
    fake, client = env
    c = _published(fake, client)
    first = client.post(f"/api/collections/{c['id']}/customise", json={}, headers=_as(ALICE))
    again = client.post(f"/api/collections/{c['id']}/customise", json={}, headers=_as(ALICE))
    assert first.status_code == 201 and again.status_code == 200
    assert again.json()["plan_id"] == first.json()["plan_id"] and again.json()["design_id"] == first.json()["design_id"] and again.json()["existing"]
    assert len(fake.tables["floor_plans"]) == 2 and len(fake.tables["designs"]) == 1  # the admin's working plan + one copy
    # Another customer gets a copy of their own.
    bob = client.post(f"/api/collections/{c['id']}/customise", json={}, headers=_as(BOB)).json()
    assert bob["plan_id"] != first.json()["plan_id"] and len(fake.tables["room_collection_copies"]) == 2


def test_concurrent_customise_makes_one_copy(env):
    fake, client = env
    c = _published(fake, client)
    with ThreadPoolExecutor(6) as pool:
        replies = list(pool.map(lambda _: client.post(f"/api/collections/{c['id']}/customise", json={}, headers=_as(ALICE)), range(6)))
    made = [r for r in replies if r.status_code == 201]
    assert len(made) == 1, [r.status_code for r in replies]
    assert all(r.status_code in (200, 201, 409) for r in replies)
    assert {r.json()["plan_id"] for r in replies if r.status_code in (200, 201)} == {made[0].json()["plan_id"]}
    assert len([p for p in fake.tables["floor_plans"] if p["owner_id"] == ALICE]) == 1
    assert len(fake.tables["designs"]) == 1 and len(fake.tables["room_collection_copies"]) == 1


def test_a_half_made_copy_is_finished_not_duplicated(env):
    fake, client = env
    c = _published(fake, client)
    # A request that died after claiming: no plan, no design, long ago. It is taken over and finished.
    fake.tables["room_collection_copies"].append({"id": "k1", "user_id": ALICE, "source_collection_id": c["id"], "source_version_id": None,
                                                 "plan_id": None, "design_id": None, "created_at": "x", "updated_at": "2026-01-01T00:00:00+00:00"})
    done = client.post(f"/api/collections/{c['id']}/customise", json={}, headers=_as(ALICE))
    assert done.status_code == 201, done.text
    row = fake.tables["room_collection_copies"][0]
    assert len(fake.tables["room_collection_copies"]) == 1 and row["plan_id"] == done.json()["plan_id"] and row["design_id"] == done.json()["design_id"]
    # A claim made a moment ago is another request still at work: waited for (409), never built a second time.
    row.update(plan_id=None, design_id=None, updated_at=_now())
    assert client.post(f"/api/collections/{c['id']}/customise", json={}, headers=_as(ALICE)).status_code == 409


def test_a_customers_saves_and_a_new_publish_never_touch_each_other(env):
    fake, client = env
    c = _published(fake, client)
    copy = client.post(f"/api/collections/{c['id']}/customise", json={}, headers=_as(ALICE)).json()
    plan = next(p for p in fake.tables["floor_plans"] if p["id"] == copy["plan_id"])
    plan["items"] = [_item("bed", x=2.0, materialEdits={"headboard": {"color": "#aa0000"}})]
    saved = client.post(f"/api/designs/{copy['design_id']}/versions", json={}, headers=_as(ALICE))
    assert saved.status_code == 201, saved.text
    data = fake.tables["design_versions"][-1]["data"]
    assert data["plan"]["items"][0]["materialEdits"] == {"headboard": {"color": "#aa0000"}}
    # The admin publishes a new arrangement: the customer's copy keeps theirs.
    _furnish(fake, c, [_item("bed", x=0.5)])
    client.post(f"/api/collections/{c['id']}/versions", json={}, headers=_admin(VENDOR))
    client.post(f"/api/collections/{c['id']}/publish", json={}, headers=_admin(VENDOR))
    assert plan["items"][0]["x"] == 2.0
    again = client.post(f"/api/collections/{c['id']}/customise", json={}, headers=_as(ALICE)).json()
    assert again["plan_id"] == copy["plan_id"]
    # And the original's scenes never got the customer's edits.
    assert all("materialEdits" not in i for v in fake.tables["room_collection_versions"] for i in v["scene"]["items"])


def test_a_deleted_copy_is_made_again(env):
    fake, client = env
    c = _published(fake, client)
    copy = client.post(f"/api/collections/{c['id']}/customise", json={}, headers=_as(ALICE)).json()
    fake.tables["floor_plans"] = [p for p in fake.tables["floor_plans"] if p["id"] != copy["plan_id"]]
    fake.tables["room_collection_copies"][0]["updated_at"] = "2026-01-01T00:00:00+00:00"
    again = client.post(f"/api/collections/{c['id']}/customise", json={}, headers=_as(ALICE))
    assert again.status_code == 201 and again.json()["plan_id"] != copy["plan_id"]
    assert len(fake.tables["room_collection_copies"]) == 1


def test_a_room_saved_from_an_older_version_is_refused(env):
    fake, client = env
    c = _published(fake, client, [_item("sofa")], "Salon")
    copy = client.post(f"/api/collections/{c['id']}/customise", json={}, headers=_as(ALICE)).json()
    plan = next(p for p in fake.tables["floor_plans"] if p["id"] == copy["plan_id"])
    plan["items"] = [_item("sofa", x=2.0)]  # moved on the web and saved: version 2
    assert client.post(f"/api/designs/{copy['design_id']}/versions", json={"expected_version": 1}, headers=_as(ALICE)).status_code == 201
    plan["items"] = [_item("sofa", x=3.0)]  # the phone, still on version 1, saves its AR layout
    assert client.post(f"/api/designs/{copy['design_id']}/versions", json={"expected_version": 1}, headers=_as(ALICE)).status_code == 409


def test_a_broken_scene_is_refused():
    good = {"items": [_item("a"), _item("lamp", support_id="a")]}
    assert scene_errors(good) == []
    bad = {"items": [_item("a"), _item("a"), _item("b", x=float("inf")), _item("c", width_m=0), _item("d", support_id="ghost"), _item("e", mount="roof")]}
    errors = " ".join(scene_errors(bad))
    for expected in ("twice", "position", "size", "not in the room", "mount"):
        assert expected in errors


def test_identical_pieces_are_counted_together():
    scene = {"items": [_item(f"chair-{i}") for i in range(6)] + [_item("table", width_m=2.0)]}
    rows = inventory(scene)
    assert sorted(r["quantity"] for r in rows) == [1, 6]
    assert next(r for r in rows if r["quantity"] == 6)["instances"] == [f"chair-{i}" for i in range(6)]


def test_a_collection_from_a_converted_2d_plan_and_its_own_photos(env):
    fake, client = env
    from tests.test_designs import FILES

    geometry = {"rooms": [{"id": "r1", "name": "Salon", "polygon": [[0, 0], [6, 0], [6, 5], [0, 5]], "width": 6, "depth": 5, "height": 2.9}],
                "walls": [{"id": "w1", "start": [0, 0], "end": [6, 0], "height": 2.9, "thickness": 0.12, "length": 6}], "height": 2.9}
    c = client.post("/api/collections", json={"name": "Salon", "room_type": "salon", "geometry": geometry}, headers=_admin(ALICE))
    assert c.status_code == 201, c.text
    c = c.json()
    plan = next(p for p in fake.tables["floor_plans"] if p["id"] == c["plan_id"])
    assert plan["source"] == "image" and plan["geometry"]["rooms"][0]["name"] == "Salon"
    assert c["room"]["width"] == 6 and c["room"]["depth"] == 5
    mine = f"{FILES}/{ALICE}/collections/a.jpg"
    assert client.patch(f"/api/collections/{c['id']}", json={"reference_images": [mine], "thumbnail_url": mine}, headers=_admin(ALICE)).status_code == 200
    # Someone else's file is refused as a photo of this room.
    assert client.patch(f"/api/collections/{c['id']}", json={"reference_images": [f"{FILES}/{BOB}/x.jpg"]}, headers=_admin(ALICE)).status_code == 422


def test_only_admins_add_room_collections(env):
    fake, client = env
    assert client.post("/api/collections", json={"name": "Mine"}, headers=_as(ALICE)).status_code == 403
    assert client.post("/api/collections", json={"name": "Mine"}, headers=_admin(ALICE)).status_code == 201
