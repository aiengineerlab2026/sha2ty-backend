"""Components drawn in place on the model reach the carpenter's PDF: request API validation, storage on the request,
retrieval for the report and embedding on the component pages, with no generic diagram in their place."""

from __future__ import annotations

import io
import json
import math
import re
from pathlib import Path

import httpx
import pytest
from PIL import Image

from app.api import marketplace, reports
from app.services import work_order as wo
from tests.test_designs import ALICE, FILES
from tests.test_marketplace import Fake, _bed
from tests.test_marketplace import env as market_env  # noqa: F401  (the routes, the in-memory database)

CAPTURE = json.loads((Path(__file__).parent / "fixtures" / "work_order" / "grey_wardrobe_context.json").read_text())
FOLDER = f"{FILES}/{ALICE}/tasks/7cc14255/views"


def _png(w: int, h: int, colour: tuple[int, int, int]) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (w, h), colour).save(out, "PNG")
    return out.getvalue()


def _views() -> tuple[dict, dict[str, bytes]]:
    """What the editor uploads (frontend makeRequestViews): the request views JSON and the stored files."""
    files: dict[str, bytes] = {}
    views = []
    for v in CAPTURE["views"]:
        url = f"{FOLDER}/{v['key']}.png"
        files[url] = _png(v["width"] // 8, v["height"] // 8, (200, 200, 200))
        views.append({**v, "url": url})
    components = []
    for i, c in enumerate(CAPTURE["components"]):
        url = f"{FOLDER}/{c['ref']}.png"
        files[url] = _png(c["width"] // 8, c["height"] // 8, (227, 106 + i, 18))  # each its own picture (identical ones are stored once)
        components.append({**c, "url": url})
    appearance = f"{FOLDER}/appearance.png"
    files[appearance] = _png(64, 64, (180, 170, 160))
    body = {"version": CAPTURE["version"], "closed_url": views[0]["url"], "open_url": views[1]["url"], "overall": CAPTURE["overall"],
            "work_order": {"complexity": CAPTURE["complexity"], "views": views, "appearance_url": appearance, "schedule": CAPTURE["schedule"],
                           "specs": CAPTURE["specs"], "components": components}}
    return body, files


class Storage(Fake):
    """The database plus the platform's file storage (public, read without the service key) and the auth admin API."""

    def __init__(self):
        super().__init__()
        self.files: dict[str, bytes] = {}
        self.reads: dict[str, int] = {}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.startswith(FILES):
            self.reads[url] = self.reads.get(url, 0) + 1
            return httpx.Response(200, content=self.files[url]) if url in self.files else httpx.Response(404)
        if request.url.path.startswith("/auth/v1/"):
            return httpx.Response(200, json={"user_metadata": {}})
        return super().__call__(request)


@pytest.fixture
def env(market_env, monkeypatch):  # noqa: F811
    fake, client = market_env
    storage = Storage()
    storage.tables = fake.tables
    reports_http = httpx.AsyncClient(transport=httpx.MockTransport(storage))
    client.app.state.auth_http = reports_http
    monkeypatch.setattr(reports, "get_settings", marketplace.get_settings)
    monkeypatch.setattr(reports, "token_valid", lambda token, settings: token == "admin")

    async def same_picture(render, settings, http):
        return render, False

    monkeypatch.setattr(reports.report_photos, "appearance", same_picture)
    return storage, client


def _request_with_views(client, views: dict) -> dict:
    bed = _bed(client)
    response = client.post(f"/api/designs/{bed['id']}/request", json={"views": views})
    assert response.status_code == 201, response.text
    return response.json()


def _image_count(pdf: bytes) -> int:
    return len(re.findall(rb"/Subtype /Image", pdf))


def test_component_drawings_survive_validation_storage_retrieval_and_the_pdf(env, monkeypatch):
    storage, client = env
    views, files = _views()
    storage.files.update(files)
    task = _request_with_views(client, views)

    stored = storage.tables["freelance_tasks"][0]["spec"]["design"]["views"]["work_order"]["components"]
    assert [c["ref"] for c in stored] == [c["ref"] for c in CAPTURE["components"]], "every component kept on the request"
    first = stored[0]
    assert first["url"].endswith("/P1.png") and (first["width"], first["height"]) == (1200, 640)
    assert {d["label"] for d in first["dims"]} == {"height", "depth"} and first["detail"] == {"label": "thickness", "value": 18.0, "unit": "mm"}

    drawn: list[str] = []
    real = wo.draw_context_pages
    monkeypatch.setattr(wo, "draw_piece_pages", lambda *a, **k: pytest.fail("a generic diagram replaced a component drawing"))

    def spy(c, sh, shots, images, *rest, **kw):
        drawn.extend(s["ref"] for s in shots if images.get(s["url"]))
        return real(c, sh, shots, images, *rest, **kw)

    monkeypatch.setattr(wo, "draw_context_pages", spy)
    response = client.get(f"/api/tasks/{task['id']}/report?lang=ar", headers={"x-admin-token": "admin"})
    assert response.status_code == 200, response.text
    pdf = response.content
    assert drawn == [c["ref"] for c in CAPTURE["components"]], "each component's own picture, matched by its reference"
    assert all(storage.reads.get(f"{FOLDER}/{c['ref']}.png") for c in CAPTURE["components"]), "every component picture read"
    assert len(re.findall(rb"/Type /Page\b[^s]", pdf)) == 2 + math.ceil(len(CAPTURE["components"]) / 4), "assembly page, the schedule page, then about four drawings a page"
    assert b"/MediaBox [ 0 0 841.8898 595.2756 ]" in pdf
    assert _image_count(pdf) >= len(CAPTURE["components"]) + len(CAPTURE["views"]), "the component pictures are embedded"


def test_a_component_picture_outside_the_platform_storage_is_refused(env):
    storage, client = env
    views, files = _views()
    storage.files.update(files)
    task = _request_with_views(client, views)
    views["work_order"]["components"][3]["url"] = "https://evil.example/P4.png"
    assert client.put(f"/api/tasks/{task['id']}/views", json=views).status_code == 422
    bed = _bed(client)
    assert client.post(f"/api/designs/{bed['id']}/request", json={"views": views}).status_code == 422


def test_a_missing_component_picture_is_read_again_then_fails_instead_of_a_generic_diagram(env):
    storage, client = env
    views, files = _views()
    storage.files.update(files)
    task = _request_with_views(client, views)
    lost = f"{FOLDER}/P7.png"
    del storage.files[lost]
    response = client.get(f"/api/tasks/{task['id']}/report", headers={"x-admin-token": "admin"})
    assert response.status_code == 502 and storage.reads[lost] == 2, "read twice, then no PDF"


def test_a_current_capture_without_its_component_drawings_asks_for_new_ones(env):
    storage, client = env
    views, files = _views()
    storage.files.update(files)
    views["work_order"]["components"] = [c for c in views["work_order"]["components"] if c["ref"] != "P5"]
    task = _request_with_views(client, views)
    response = client.get(f"/api/tasks/{task['id']}/report", headers={"x-admin-token": "admin"})
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "component_drawings_missing" and response.json()["detail"]["refs"] == ["P5"]
    views["work_order"]["components"] = []
    task = _request_with_views(client, views)
    response = client.get(f"/api/tasks/{task['id']}/report", headers={"x-admin-token": "admin"})
    assert response.status_code == 409 and len(response.json()["detail"]["refs"]) == len(CAPTURE["components"])


def test_the_browser_capture_sent_with_the_download_is_used(env):
    storage, client = env
    views, files = _views()
    storage.files.update(files)
    stale = {**views, "work_order": {**views["work_order"], "components": []}}
    task = _request_with_views(client, stale)
    response = client.post(f"/api/tasks/{task['id']}/report?lang=en", json={"views": views}, headers={"x-admin-token": "admin"})
    assert response.status_code == 200, response.text
    assert len(re.findall(rb"/Type /Page\b[^s]", response.content)) == 6  # assembly, schedule, four of drawings
