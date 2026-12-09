"""Room Collections API: who may read, edit and publish, versions from the working plan, customising a copy."""

from __future__ import annotations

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


@pytest.fixture
def env(monkeypatch):
    fake = FakeSupabase()
    fake.tables.update({"room_collections": [], "room_collection_versions": [], "vendors": [{"id": VENDOR, "status": "approved"}],
                        "room_generation_jobs": [], "room_generation_items": [], "user_models": []})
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


def test_a_vendor_builds_saves_and_publishes_a_collection_customers_see_and_copy(env):
    fake, client = env
    made = client.post("/api/collections", json={"name": "Oslo bedroom", "room_type": "bedroom", "width": 4.5, "depth": 4}, headers=_admin(VENDOR))
    assert made.status_code == 201, made.text
    c = made.json()
    assert c["made_by"] == "vendor" and c["visibility"] == "private" and c["plan_id"]
    # Nobody else sees a draft.
    assert client.get(f"/api/collections/{c['id']}", headers=_as(BOB)).status_code == 404
    assert client.get(f"/api/collections/{c['id']}").status_code == 404
    _furnish(fake, c, [_item("bed"), _item("pouf-1", 2.5, 3), _item("pouf-2", 3.2, 3)])
    saved = client.post(f"/api/collections/{c['id']}/versions", json={"expected_version": 0}, headers=_as(VENDOR))
    assert saved.status_code == 201, saved.text
    assert saved.json()["version_count"] == 1
    # A save based on an older version is refused, not overwritten.
    assert client.post(f"/api/collections/{c['id']}/versions", json={"expected_version": 0}, headers=_as(VENDOR)).status_code == 409
    # Only approved vendors (or admins) publish.
    assert client.post(f"/api/collections/{c['id']}/publish", json={}, headers=_as(BOB)).status_code == 404
    pub = client.post(f"/api/collections/{c['id']}/publish", json={}, headers=_as(VENDOR))
    assert pub.status_code == 200, pub.text
    assert pub.json()["status"] == "published"
    # Visitors read the published version, never the working plan.
    seen = client.get(f"/api/collections/{c['id']}").json()
    assert seen["version"]["number"] == 1 and "plan_id" not in seen and not seen["can_edit"]
    assert len(seen["version"]["scene"]["items"]) == 3
    assert [c2["id"] for c2 in client.get("/api/collections?room_type=bedroom").json()["collections"]] == [c["id"]]
    # A customer's copy: their own plan and room design with the same arrangement; the collection is unchanged.
    copy = client.post(f"/api/collections/{c['id']}/customise", json={}, headers=_as(ALICE))
    assert copy.status_code == 201, copy.text
    plan = next(p for p in fake.tables["floor_plans"] if p["id"] == copy.json()["plan_id"])
    assert plan["owner_id"] == ALICE and [i["instanceId"] for i in plan["items"]] == ["bed", "pouf-1", "pouf-2"]
    design = next(d for d in fake.tables["designs"] if d["id"] == copy.json()["design_id"])
    assert design["owner_id"] == ALICE and design["kind"] == "room" and design["plan_id"] == plan["id"]
    assert len(fake.tables["room_collection_versions"]) == 1


def test_a_customer_keeps_a_private_collection_and_cannot_publish_it(env):
    fake, client = env
    c = client.post("/api/collections", json={"name": "My salon", "room_type": "salon"}, headers=_admin(ALICE)).json()
    assert c["made_by"] == "customer"
    _furnish(fake, c, [_item("sofa")])
    client.post(f"/api/collections/{c['id']}/versions", json={}, headers=_as(ALICE))
    assert client.post(f"/api/collections/{c['id']}/publish", json={}, headers=_as(ALICE)).status_code == 403
    assert client.get(f"/api/collections/{c['id']}", headers=_as(ALICE)).json()["can_edit"]
    assert client.get(f"/api/collections/{c['id']}", headers=_as(BOB)).status_code == 404
    assert client.patch(f"/api/collections/{c['id']}", json={"name": "Hacked"}, headers=_as(BOB)).status_code == 404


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


def test_a_room_saved_from_an_older_version_is_refused(env):
    fake, client = env
    c = client.post("/api/collections", json={"name": "Salon", "room_type": "salon"}, headers=_admin(VENDOR)).json()
    _furnish(fake, c, [_item("sofa")])
    client.post(f"/api/collections/{c['id']}/versions", json={}, headers=_as(VENDOR))
    client.post(f"/api/collections/{c['id']}/publish", json={}, headers=_as(VENDOR))
    copy = client.post(f"/api/collections/{c['id']}/customise", json={}, headers=_as(ALICE)).json()
    plan = next(p for p in fake.tables["floor_plans"] if p["id"] == copy["plan_id"])
    plan["items"] = [_item("sofa", x=2.0)]  # moved on the web and saved: version 2
    assert client.post(f"/api/designs/{copy['design_id']}/versions", json={"expected_version": 1}, headers=_as(ALICE)).status_code == 201
    plan["items"] = [_item("sofa", x=3.0)]  # the phone, still on version 1, saves its AR layout
    assert client.post(f"/api/designs/{copy['design_id']}/versions", json={"expected_version": 1}, headers=_as(ALICE)).status_code == 409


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
    assert client.patch(f"/api/collections/{c['id']}", json={"reference_images": [mine], "thumbnail_url": mine}, headers=_as(ALICE)).status_code == 200
    # Someone else's file is refused as a photo of this room.
    assert client.patch(f"/api/collections/{c['id']}", json={"reference_images": [f"{FILES}/{BOB}/x.jpg"]}, headers=_as(ALICE)).status_code == 422


def test_only_admins_add_room_collections(env):
    fake, client = env
    assert client.post("/api/collections", json={"name": "Mine"}, headers=_as(ALICE)).status_code == 403
    assert client.post("/api/collections", json={"name": "Mine"}, headers=_admin(ALICE)).status_code == 201
