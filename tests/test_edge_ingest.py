"""Edge protocol tested through ASGI only; no real RK/5090 device access."""

import hashlib
import importlib
import json
import sys
from io import BytesIO
from urllib import error

import pytest
from fastapi.testclient import TestClient
from PIL import Image


@pytest.fixture
def edge(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'edge.db'}")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("PERSON_DETECTOR", "whole_frame")
    monkeypatch.setenv("VLM_PROVIDER", "none")
    monkeypatch.setenv("REID_ENABLED", "false")
    monkeypatch.delenv("SIGHTINDEX_T04_PILOT_DIR", raising=False)
    monkeypatch.delenv("APP_BASIC_AUTH_USERNAME", raising=False)
    monkeypatch.delenv("APP_BASIC_AUTH_PASSWORD", raising=False)
    monkeypatch.setenv("SIGHTINDEX_EDGE_WRITE_TOKEN", "synthetic-secret")
    profile = {
        "device_id": "synthetic-rk",
        "camera_id": "camera-a",
        "enabled": True,
        "hardware": "rk3588",
        "backend": "rknn",
        "model_version": "synthetic-model-v1",
        "model_sha256": "a" * 64,
        "preprocessing_version": "rgb-native-v1",
        "input_size": [224, 224],
        "embedding_dim": 3,
        "validation_status": "pending_device_validation",
    }
    config = tmp_path / "devices.json"
    config.write_text(json.dumps([profile]))
    monkeypatch.setenv("SIGHTINDEX_EDGE_DEVICE_CONFIG", str(config))
    for name in list(sys.modules):
        if name == "main" or name.startswith("app."):
            sys.modules.pop(name)
    main = importlib.import_module("main")
    with TestClient(main.create_app()) as client:
        yield client, tmp_path, profile


def payload(**updates):
    return {
        "space_id": "test-space",
        "device_id": "synthetic-rk",
        "event_id": "boot-a:track-1:frame-9",
        "camera_id": "camera-a",
        "captured_at": "2026-11-01T09:00:00+08:00",
        "object_type": "person",
        "model_version": "synthetic-model-v1",
        "preprocessing_version": "rgb-native-v1",
        "vector": [1, 0, 0],
        **updates,
    }


def auth():
    return {"Authorization": "Bearer synthetic-secret"}


def jpeg():
    with BytesIO() as buffer:
        Image.new("RGB", (32, 64), "blue").save(buffer, "JPEG")
        return buffer.getvalue()


def test_default_closed_and_authentication(edge, monkeypatch):
    client, _, _ = edge
    assert client.post("/api/edge/events", json=payload()).status_code == 401
    for malformed in ("synthetic-secret", "Basic synthetic-secret", "Bearer  synthetic-secret"):
        assert (
            client.post(
                "/api/edge/events",
                json=payload(),
                headers={
                    "Authorization": malformed,
                },
            ).status_code
            == 401
        )
    monkeypatch.delenv("SIGHTINDEX_EDGE_WRITE_TOKEN")
    assert client.post("/api/edge/events", json=payload()).status_code == 503
    assert client.get("/api/edge/profiles").status_code == 503


def test_repeat_late_missing_evidence_and_version_contract(edge):
    client, _, _ = edge
    first = client.post("/api/edge/events", json=payload(), headers=auth())
    assert first.status_code == 200, first.text
    assert set(first.json()["missing_evidence"]) == {"crop", "frame", "video"}
    repeat = client.post("/api/edge/events", json=payload(), headers=auth())
    assert repeat.json()["id"] == first.json()["id"]
    changed = client.post("/api/edge/events", json=payload(vector=[0, 1, 0]), headers=auth())
    assert changed.status_code == 409
    mismatch = client.post(
        "/api/edge/events", json=payload(model_version="foreign"), headers=auth()
    )
    assert mismatch.status_code == 409
    late = client.post(
        "/api/edge/events",
        json=payload(event_id="older-event", captured_at="2026-01-01T09:00:00+08:00"),
        headers=auth(),
    )
    assert late.status_code == 200
    assert late.json()["captured_at"].startswith("2026-01-01T01:00:00")
    assert late.json()["received_at"] > late.json()["captured_at"]
    invalid = client.post("/api/edge/events", json=payload(vector=[0, 0, 0]), headers=auth())
    assert invalid.status_code == 422


def test_evidence_hash_repeat_and_private_authenticated_read(edge):
    client, tmp_path, _ = edge
    result = client.post("/api/edge/events", json=payload(), headers=auth()).json()
    url = f"/api/edge/events/{result['id']}/evidence/crop"
    body = jpeg()
    headers = {
        **auth(),
        "Content-Type": "image/jpeg",
        "X-Content-SHA256": hashlib.sha256(body).hexdigest(),
    }
    response = client.put(url, content=body, headers=headers)
    assert response.status_code == 200, response.text
    assert client.put(url, content=body, headers=headers).status_code == 200
    assert client.get(url).status_code == 401
    assert client.get(url, headers=auth()).content == body
    assert list((tmp_path / "data").rglob("*.jpg")) == []
    assert len(list((tmp_path / "data-edge-private").rglob("*.jpg"))) == 1
    bad = client.put(url, content=body, headers={**headers, "X-Content-SHA256": "0" * 64})
    assert bad.status_code == 422
    other = body + b"changed"
    conflict = client.put(
        url,
        content=other,
        headers={**headers, "X-Content-SHA256": hashlib.sha256(other).hexdigest()},
    )
    assert conflict.status_code == 409


def test_evidence_refuses_linked_private_storage(edge):
    client, tmp_path, _ = edge
    event = client.post("/api/edge/events", json=payload(), headers=auth()).json()
    url = f"/api/edge/events/{event['id']}/evidence/frame"
    linked = tmp_path / "unrelated"
    linked.mkdir()
    root = tmp_path / "data-edge-private"
    root.mkdir(exist_ok=True)
    (root / "edge").symlink_to(linked, target_is_directory=True)
    body = jpeg()
    headers = {
        **auth(),
        "Content-Type": "image/jpeg",
        "X-Content-SHA256": hashlib.sha256(body).hexdigest(),
    }
    assert client.put(url, content=body, headers=headers).status_code == 503
    assert not list(linked.iterdir())
    assert client.get(url, headers=auth()).status_code == 404


def test_search_exact_space_time_and_model_identity(edge):
    client, tmp_path, profile = edge
    for data in (
        payload(),
        payload(space_id="other-space"),
        payload(event_id="vehicle", object_type="vehicle"),
    ):
        assert client.post("/api/edge/events", json=data, headers=auth()).status_code == 200
    query = {
        key: value
        for key, value in payload().items()
        if key
        in {
            "space_id",
            "model_version",
            "preprocessing_version",
            "vector",
            "object_type",
        }
    }
    found = client.post("/api/edge/search", json=query, headers=auth())
    assert len(found.json()["items"]) == 1
    assert found.json()["items"][0]["score"] == pytest.approx(1)
    assert (
        client.post(
            "/api/edge/search",
            json={**query, "start_time": "2026-11-01T10:00:00+08:00"},
            headers=auth(),
        ).json()["items"]
        == []
    )
    assert (
        client.post(
            "/api/edge/search", json={**query, "preprocessing_version": "wrong"}, headers=auth()
        ).json()["items"]
        == []
    )
    profile["model_sha256"] = "b" * 64
    (tmp_path / "devices.json").write_text(json.dumps([profile]))
    client.post("/api/edge/events", json=payload(event_id="changed-checkpoint"), headers=auth())
    assert client.post("/api/edge/search", json=query, headers=auth()).status_code == 409


def test_spool_restart_lost_reply_and_retry_completes_once(edge):
    from sqlalchemy import select

    from app.db.session import SessionLocal
    from app.models.edge import EdgeEvent
    from app.services.edge_spool import EdgeUploadSpool

    client, tmp_path, _ = edge
    crop = tmp_path / "crop.jpg"
    crop.write_bytes(jpeg())
    spool = EdgeUploadSpool(tmp_path / "spool")
    spool.enqueue(payload(), {"crop": crop})
    crop.unlink()  # Upload depends on the durable copied evidence, not the caller's temporary file.
    spool = EdgeUploadSpool(tmp_path / "spool")
    calls = []
    lose_reply = True

    def transport(url, method, data, headers):
        nonlocal lose_reply
        path = url.removeprefix("http://synthetic")
        response = client.request(method, path, content=data, headers=headers)
        calls.append((method, path))
        if response.status_code >= 400:
            raise error.HTTPError(url, response.status_code, response.text, None, None)
        if lose_reply and method == "POST":
            lose_reply = False
            raise OSError("synthetic connection dropped after server commit")
        return response.json()

    assert (
        spool.drain("http://synthetic", auth()["Authorization"], now=100, transport=transport)[
            "retry"
        ]
        == 1
    )
    assert len(spool.status()) == 1
    assert (
        spool.drain("http://synthetic", auth()["Authorization"], now=101, transport=transport)[
            "uploaded"
        ]
        == 0
    )
    assert (
        spool.drain("http://synthetic", auth()["Authorization"], now=103, transport=transport)[
            "uploaded"
        ]
        == 1
    )
    assert spool.status() == []
    with SessionLocal() as db:
        rows = list(db.scalars(select(EdgeEvent)))
        assert len(rows) == 1
        assert "crop" in rows[0].evidence
    assert len([method for method, _ in calls if method == "POST"]) == 2


def test_spool_permanent_rejection_is_preserved_for_operator_retry(edge):
    from app.services.edge_spool import EdgeUploadSpool

    _, tmp_path, _ = edge
    spool = EdgeUploadSpool(tmp_path / "blocked")
    key = spool.enqueue(payload())

    def reject(*args):
        raise error.HTTPError("http://synthetic", 409, "model mismatch", None, None)

    assert spool.drain("http://synthetic", "Bearer x", now=100, transport=reject)["blocked"] == 1
    assert spool.status()[0]["status"] == "blocked"
    spool.retry_blocked(key)
    assert spool.status()[0]["status"] == "pending"
