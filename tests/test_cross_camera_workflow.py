"""End-to-end contracts for scoped retrieval, selection and reversible links."""

import io
import uuid
from datetime import datetime, timedelta

from fastapi.testclient import TestClient
from PIL import Image as Pixels
from test_reid import load_app


def seed_crops(db, count_per_camera):
    from app.models.media import Image, PersonCrop

    cameras, crops = [], []
    for count in count_per_camera:
        cid = uuid.uuid4()
        cameras.append(cid)
        batch = []
        for i in range(count):
            stamp = datetime(2026, 1, 20, 9) + timedelta(minutes=i)
            image = Image(
                image_url="/data/f.jpg",
                source_type="stream_frame",
                camera_id=cid,
                captured_at=stamp,
            )
            db.add(image)
            db.flush()
            crop = PersonCrop(
                image_id=image.id, crop_url="/data/c.jpg", bbox={}, camera_id=cid, captured_at=stamp
            )
            db.add(crop)
            db.flush()
            batch.append(crop.id)
        crops.append(batch)
    db.commit()
    return cameras, crops


def test_scoped_recall_searches_each_camera_before_ranking(monkeypatch, tmp_path):
    main = load_app(monkeypatch, tmp_path, "camera-edition")
    from app.config.settings import get_settings
    from app.db.session import SessionLocal
    from app.models.media import PersonCrop
    from app.models.vectors import VLEmbedding
    from app.schemas.media import SearchFilters
    from app.services.reid_index import REID_OBJECT_TYPE, ReidIndexService
    from app.services.reid_scope import search_camera_gallery
    from app.services.vector_index import VectorSearchHit

    with TestClient(main.create_app()), SessionLocal() as db:
        cameras, ids = seed_crops(db, [1, 6, 2])
        service = ReidIndexService(db, get_settings())
        source = db.get(PersonCrop, ids[0][0])
        for group in ids:
            db.add_all(
                [
                    VLEmbedding(
                        object_type=REID_OBJECT_TYPE,
                        object_id=key,
                        embedding_dim=service.settings.reid_embedding_dim,
                        embedding_model=service.fingerprint,
                    )
                    for key in group
                ]
            )
        db.commit()
        monkeypatch.setattr(service, "crop_vectors", lambda sources: [[1, 0]])
        searched = []

        def search(kind, vector, limit, keys):
            searched.append(set(keys))
            return [
                VectorSearchHit(object_id=k, score=0.91 if k in ids[1] else 0.73)
                for k in keys[:limit]
            ]

        monkeypatch.setattr(service.index, "search_vector_for_objects", search)
        matches = search_camera_gallery(
            service, [source], 2, SearchFilters(), exclude_camera=cameras[0]
        )
        assert len(matches) == 2 and {m.crop_id for m in matches} & set(ids[2])
        assert set(ids[1]) in searched and set(ids[2]) in searched
        searched.clear()
        after = datetime(2026, 1, 20, 9, 1)
        matches = search_camera_gallery(
            service, [source], 2, SearchFilters(camera_id=cameras[2], start_time=after)
        )
        assert searched == [{ids[2][1]}] and matches[0].crop_id == ids[2][1]


def test_manual_timeline_and_withdrawal_are_reversible(monkeypatch, tmp_path):
    main = load_app(monkeypatch, tmp_path, "review-timeline")
    from app.db.session import SessionLocal

    with TestClient(main.create_app()) as client, SessionLocal() as db:
        _, ids = seed_crops(db, [1, 1, 1])
        a, b, c = (str(row[0]) for row in ids)

        def review(left, right, state):
            response = client.put(
                f"/api/reid/crops/{left}/association",
                json={"candidate_crop_id": right, "state": state},
            )
            assert response.status_code == 200, response.text

        def points():
            return {
                item["crop_id"]
                for item in client.get(f"/api/reid/crops/{a}/timeline").json()["items"]
            }

        review(a, b, "confirmed")
        review(b, c, "pending")
        assert points() == {a, b}
        review(b, c, "confirmed")
        assert points() == {a, b, c}
        review(b, a, "withdrawn")
        assert points() == {a}
        history = client.get(
            f"/api/reid/crops/{a}/association-history", params={"candidate_crop_id": b}
        ).json()
        assert [r["state"] for r in history] == ["withdrawn", "confirmed"]
        assert all(r["model_version"] for r in history)


def test_photo_selection_uses_the_pixels_of_the_chosen_box(tmp_path, monkeypatch):
    main = load_app(monkeypatch, tmp_path, "region")
    import pytest
    from fastapi import HTTPException
    from starlette.datastructures import UploadFile

    from app.config.settings import get_settings
    from app.services.frame_processing import Detection, FrameProcessingService
    from app.services.query_regions import save_query_region

    photo = Pixels.new("RGB", (100, 80), "white")
    photo.paste("orange", (40, 20, 60, 70))
    buf = io.BytesIO()
    photo.save(buf, "PNG")
    data = buf.getvalue()
    monkeypatch.setattr(
        FrameProcessingService,
        "detect_image_path",
        lambda *args: [
            Detection({"x": 0, "y": 3, "width": 10, "height": 20}, 0.8),
            Detection({"x": 40, "y": 20, "width": 20, "height": 50}, 0.95),
        ],
    )
    with TestClient(main.create_app()) as client:
        result = client.post(
            "/api/reid/query-regions", files={"file": ("group.png", data, "image/png")}
        )
        assert result.json() == {
            "width": 100,
            "height": 80,
            "boxes": [[0, 3, 10, 20], [40, 20, 20, 50]],
        }
    dest = tmp_path / "one.png"
    save_query_region(UploadFile(io.BytesIO(data)), get_settings(), "[40,20,20,50]", dest)
    with Pixels.open(dest) as saved:
        assert saved.size == (20, 50) and saved.getpixel((0, 0)) == (255, 165, 0)
    with pytest.raises(HTTPException) as exc:
        save_query_region(UploadFile(io.BytesIO(data)), get_settings(), "[-1,2,9,9]", dest)
    assert exc.value.status_code == 422


def test_association_survives_original_sample_deletion(monkeypatch, tmp_path):
    main = load_app(monkeypatch, tmp_path, "stable-review")
    from app.db.session import SessionLocal
    from app.models.media import PersonCrop, SingleCameraTrack, TrackMember

    with TestClient(main.create_app()) as client, SessionLocal() as db:
        cameras, ids = seed_crops(db, [1, 2])
        query, old, best = ids[0][0], *ids[1]
        now = datetime(2026, 1, 20, 9)
        track_id = uuid.uuid4()
        db.add(
            SingleCameraTrack(
                id=track_id,
                camera_id=cameras[1],
                session_id=uuid.uuid4(),
                first_seen=now,
                last_seen=now + timedelta(minutes=1),
                first_crop_id=old,
                best_crop_id=best,
            )
        )
        db.flush()
        for index, key in enumerate([old, best]):
            db.add(
                TrackMember(
                    track_id=track_id, crop_id=key, received_at=now + timedelta(minutes=index)
                )
            )
        db.commit()
        url = f"/api/reid/crops/{query}"
        res = client.put(
            url + "/association",
            json={
                "candidate_crop_id": str(old),
                "state": "confirmed",
                "evidence": {"body_score": 0.79},
            },
        )
        assert res.status_code == 200, res.text
        assert "total;dur=" in res.headers["Server-Timing"]
        db.delete(db.get(PersonCrop, old))
        db.commit()
        data = client.get(url + "/timeline").json()
        assert {v["crop_id"] for v in data["items"]} == {str(query), str(best)}
        assert data["direct_reviews"][0]["appearance_key"] == f"t/{track_id}"
        history = client.get(
            url + "/association-history", params={"candidate_crop_id": str(best)}
        ).json()
        assert history[0]["candidate_crop_id"] == str(old)
        assert history[0]["evidence"] == {"body_score": 0.79}
        res = client.put(
            url + "/association", json={"candidate_crop_id": str(best), "state": "withdrawn"}
        )
        assert res.status_code == 200 and len(client.get(url + "/timeline").json()["items"]) == 1


def test_chat_find_person_uses_same_configured_reid_without_clip(monkeypatch, tmp_path):
    main = load_app(monkeypatch, tmp_path, "chat-reid")
    from app.config.settings import get_settings
    from app.db.session import SessionLocal
    from app.models.media import PersonCrop
    from app.schemas.reid import ReidSearchResponse
    from app.services.chat import ChatService

    monkeypatch.delenv("SIGHTINDEX_T04_PILOT_DIR", raising=False)
    settings = get_settings().model_copy(update={"reid_enabled": True})
    calls = []

    def find(db, active_settings, crop_id, top_k, filters):
        calls.append((crop_id, top_k))
        return ReidSearchResponse(items=[], model=active_settings.reid_model, min_score=0.5)

    monkeypatch.setattr("app.api.reid.find_crop_appearances", find)
    with TestClient(main.create_app()), SessionLocal() as db:
        _, groups = seed_crops(db, [1, 1])
        a, b = (group[0] for group in groups)
        context = {"last_image_id": str(db.get(PersonCrop, a).image_id)}
        chat = ChatService(db, settings)
        result = chat.handle("找这个人", context=context)
        assert result.data["model"] == settings.reid_model and calls == [(a, 10)]
        result = chat.handle("找这个人", context={**context, "selected_crop_id": str(b)})
        assert "不属于" in result.answer and len(calls) == 1
