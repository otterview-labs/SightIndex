"""Local synthetic end-to-end regressions; no device, downloads, or model server."""

import importlib
import sys
from datetime import datetime

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image as Pixels
from sqlalchemy import select


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'mobileclip.db'}")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("PERSON_DETECTOR", "whole_frame")
    monkeypatch.setenv("REID_ENABLED", "false")
    monkeypatch.setenv("MILVUS_ENABLED", "false")
    monkeypatch.setenv("VLM_PROVIDER", "none")
    monkeypatch.setenv("VISUAL_EMBEDDING_PROVIDER", "none")
    root = tmp_path / "t04"
    (root / "models").mkdir(parents=True)
    (root / "models" / "clip-fx16.pt").write_bytes(b"synthetic-weights-v1")
    monkeypatch.setenv("SIGHTINDEX_T04_PILOT_DIR", str(root))
    for name in list(sys.modules):
        if name == "main" or name.startswith("app."):
            sys.modules.pop(name)
    main = importlib.import_module("main")
    main.init_db()
    from app.config.settings import get_settings
    from app.db.session import SessionLocal
    from app.services.t04_retrieval import T04Models

    vector = np.zeros(512, dtype=np.float32)
    vector[0] = 1
    monkeypatch.setattr(T04Models, "embed", lambda *args: vector.copy())
    from app.services.vector_index_queue import attribute_queue, vector_index_queue

    try:
        yield main, SessionLocal, get_settings(), root
    finally:
        vector_index_queue.stop()
        attribute_queue.stop()


def test_pilot_index_uses_only_known_names_and_regular_files(tmp_path):
    from app.services.t04_retrieval import PilotUnavailable, index_path

    for kind, target in (
        ("mobileclip", "image"),
        ("mobileclip", "person_crop"),
        ("face", "person_crop"),
        ("reid", "person_crop"),
        ("reid-native", "person_crop"),
    ):
        assert index_path(tmp_path, kind, target) == tmp_path / "pilot" / f"{kind}-{target}.npz"
    for kind, target in (("unknown", "image"), ("reid", "image"), ("mobileclip", "other")):
        with pytest.raises(ValueError):
            index_path(tmp_path, kind, target)
    index = index_path(tmp_path, "mobileclip", "image")
    index.parent.mkdir()
    index.symlink_to(tmp_path / "unrelated")
    with pytest.raises(PilotUnavailable):
        index_path(tmp_path, "mobileclip", "image")


def seed(runtime, count=2):
    from app.models.media import Image

    _, sessions, settings, _ = runtime
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    ids = []
    with sessions() as db:
        for index in range(count):
            path = settings.data_dir / f"frame{index}.png"
            Pixels.new("RGB", (128, 256), "blue").save(path)
            image = Image(image_url=f"/data/{path.name}", captured_at=datetime(2026, 12, 2, 9))
            db.add(image)
            db.flush()
            ids.append(image.id)
        db.commit()
    return ids


def test_queue_to_generic_image_search_excludes_self_and_filters(runtime):
    from app.models.vectors import VectorIndexJob, VLEmbedding
    from app.schemas.media import ImageSearchRequest
    from app.services.search import VisualSearchService
    from app.services.vector_index_queue import VectorIndexQueue

    _, sessions, settings, _ = runtime
    ids = seed(runtime)
    queue = VectorIndexQueue()
    with sessions() as db:
        assert queue.enqueue_many_in_session(
            db, [("mobileclip_image", key) for key in ids], settings
        )
        db.commit()
    for _ in ids:
        jobs = queue._claim_jobs(settings)
        assert len(jobs) == 1
        queue._run_mobileclip_jobs(jobs, settings)
    with sessions() as db:
        assert list(db.scalars(select(VectorIndexJob))) == []
        vectors = list(db.scalars(select(VLEmbedding)))
        assert len(vectors) == 2
        assert all(row.object_type.startswith("mobileclip_image@") for row in vectors)
        result = VisualSearchService(db, settings).search_by_image(
            ImageSearchRequest(
                image_id=ids[0],
                target="image",
            )
        )
        assert [item.image_id for item in result.items] == [ids[1]]
        assert result.items[0].score == pytest.approx(1.0)
        result = VisualSearchService(db, settings).search_by_image(
            ImageSearchRequest(
                image_id=ids[0],
                target="image",
                filters={"start_time": "2026-12-03T00:00:00"},
            )
        )
        assert result.items == []


def test_versioned_incremental_vectors_and_legacy_npz_are_isolated(runtime):
    from app.schemas.media import ImageSearchRequest
    from app.services.mobileclip_index import model_signature, read_vectors, record_vector
    from app.services.t04_retrieval import INDEX_VERSION, index_path, search_pilot

    _, sessions, settings, root = runtime
    ids = seed(runtime)
    vector = np.eye(1, 512, dtype=np.float32)[0]
    with sessions() as db:
        record_vector(db, "mobileclip_image", ids[1], (model_signature(root), vector.tolist()))
        db.commit()
        assert len(read_vectors(db, root, "image")) == 1
        (root / "models" / "clip-fx16.pt").write_bytes(b"different-checkpoint")
        assert read_vectors(db, root, "image") == []
        record_vector(db, "mobileclip_image", ids[1], (model_signature(root), vector.tolist()))
        db.commit()
        from app.models.vectors import VLEmbedding

        assert len(list(db.scalars(select(VLEmbedding)))) == 2
        path = index_path(root, "mobileclip", "image")
        path.parent.mkdir()
        np.savez(
            path, version=INDEX_VERSION, ids=[str(key) for key in ids], vectors=[vector, vector]
        )
        items, _, _ = search_pilot(
            db,
            settings,
            root,
            ImageSearchRequest(
                image_id=ids[0],
                target="image",
            ),
            "mobileclip",
        )
        assert [item.image_id for item in items] == [ids[1]]
        assert path.is_file()


def test_mixed_detections_create_vehicle_observation_without_person_identity(runtime):
    from app.models.media import Image, PersonCrop
    from app.models.vehicle_observations import VehicleObservation
    from app.services.frame_processing import Detection, FrameProcessingService

    _, sessions, settings, _ = runtime
    key = seed(runtime, 1)[0]
    with sessions() as db:
        service = FrameProcessingService(db, settings)
        detections = [Detection({"x": 5, "y": 5, "width": 80, "height": 80}, 0.9, "car")]
        assert service.process_image(db.get(Image, key), detections) == []
        assert list(db.scalars(select(PersonCrop))) == []
        vehicle = db.scalar(select(VehicleObservation))
        assert vehicle.label == "car"
        assert vehicle.attributes["domestic_ocr_available"] is False
        assert (settings.data_dir / vehicle.crop_url.removeprefix("/data/")).is_file()
        service.process_image(db.get(Image, key), detections)
        assert len(list(db.scalars(select(VehicleObservation)))) == 1


def test_verified_color_mapping_and_low_confidence_abstention(runtime):
    from app.services.t04_attributes import classify, clothing_attributes

    class Models:
        def run(self, kind, crop, size):
            if kind == "clothes-upper":
                scores = np.zeros(11)
                scores[1] = 1
            else:
                scores = np.ones(10) / 10
            return (scores,)

    crop = Pixels.new("RGB", (100, 200))
    result = clothing_attributes(Models(), crop)
    assert result["clothing"]["upper_color"] == "blue"
    assert result["clothing"]["upper_color_confidence"] == 1
    assert result["clothing"]["lower_color"] == "unknown"
    assert classify(Models(), crop, ("clothes-upper",))["clothes-upper"]["source"].startswith("t04")
    assert (
        clothing_attributes(Models(), Pixels.new("RGB", (10, 10)))["status"]
        == "roi_too_small_or_incomplete"
    )


def test_automatic_image_tool_selection_and_multicrop_choice(runtime):
    from app.models.media import PersonCrop
    from app.services.chat import ChatService

    _, sessions, settings, _ = runtime
    key = seed(runtime, 1)[0]
    with sessions() as db:
        for _ in range(2):
            db.add(PersonCrop(image_id=key, crop_url="/data/frame0.png", bbox={"label": "person"}))
        db.commit()
        service = ChatService(db, settings)
        result = service.handle("找这个人", context={"last_image_id": str(key)})
        assert result.tool_name == "visual_image_search"
        assert len(result.data["crop_choices"]) == 2
        context = {"last_image_id": str(key)}
        from app.services.chat_tools import ChatToolContext, FocusAIFrameTool

        tool_context = ChatToolContext(
            db, settings, service.search, service.structured_search, service.statistics, context
        )
        assert FocusAIFrameTool().can_handle("这张图里有什么", tool_context)


def test_generic_api_reports_missing_encoder_and_vehicle_capability(runtime, monkeypatch):
    main, _, _, _ = runtime
    key = seed(runtime, 1)[0]
    monkeypatch.delenv("SIGHTINDEX_T04_PILOT_DIR")
    with TestClient(main.create_app()) as client:
        response = client.post(
            "/api/search/by-image", json={"image_id": str(key), "target": "image"}
        )
        assert response.status_code == 200
        assert response.headers["X-Search-Available"] == "false"
        assert response.json() == {"items": []}
        response = client.get("/api/search/t04/vehicles")
        assert response.status_code == 200
        assert response.json()["domestic_ocr_available"] is False


def test_detection_batch_reuses_same_vehicle_and_person_boxes_once(runtime):
    from app.models.media import Image
    from app.models.vehicle_observations import VehicleObservation
    from app.services.frame_processing import Detection, FrameProcessingService

    _, sessions, settings, _ = runtime
    key = seed(runtime, 1)[0]
    calls = []

    class Detector:
        def detect(self, path):
            raise AssertionError("should use the shared full detection result")

        def detect_all(self, path):
            calls.append(path)
            return [Detection({"x": 5, "y": 5, "width": 80, "height": 80}, 0.9, "car")]

    settings = settings.model_copy(update={"face_recognition_on_ingest": False})
    with sessions() as db:
        FrameProcessingService(db, settings, Detector()).process_image(db.get(Image, key))
        assert len(calls) == 1
        assert db.scalar(select(VehicleObservation)).label == "car"


def test_morning_clothing_question_has_explicit_local_time_bounds(runtime):
    from datetime import timedelta

    from app.services.chat import ChatService
    from app.services.chat_tools import ChatToolContext

    _, sessions, settings, _ = runtime
    with sessions() as db:
        service = ChatService(db, settings)
        context = ChatToolContext(
            db, settings, service.search, service.structured_search, service.statistics, {}
        )
        filters = context.visual_filters("昨天上午穿蓝色上衣的人")
        assert filters.start_time.hour == 0
        assert filters.end_time.hour == 11
        assert filters.end_time.minute == 59
        assert filters.end_time.date() == filters.start_time.date()
        assert filters.end_time - filters.start_time == timedelta(hours=12, microseconds=-1)
