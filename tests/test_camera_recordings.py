"""Local segment registration and clock-aware playback, without a recorder service."""

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session


@pytest.fixture
def recording_state(tmp_path):
    from app.config.settings import Settings
    from app.db.session import Base
    from app.models import events, persons, reid, vectors  # noqa: F401
    from app.services.camera_recordings import CameraRecordingService

    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    settings = Settings(_env_file=None, data_dir=tmp_path)
    settings.videos_dir.mkdir(parents=True)
    (settings.videos_dir / "segment.mp4").write_bytes(b"synthetic stored recording")
    with Session(engine) as db:
        yield db, settings, CameraRecordingService(db, settings)
    engine.dispose()


def test_recording_manifest_maps_stream_frame_and_reports_gap_expiry_and_missing_file(
    recording_state,
):
    from app.models.media import Image
    from app.schemas.media import CameraRecordingCreate

    db, settings, service = recording_state
    start = datetime(2026, 12, 1, 9, tzinfo=UTC)
    camera = uuid.uuid4()
    payload = CameraRecordingCreate(
        camera_id=camera,
        video_url="/data/videos/segment.mp4",
        start_at=start,
        end_at=start + timedelta(minutes=5),
        time_basis="received",
        clock_offset_seconds=2,
    )
    row = service.register(payload)
    db.commit()
    assert service.register(payload).id == row.id  # retries update the same manifest interval
    frame = Image(
        image_url="/data/frame.jpg",
        source_type="stream_frame",
        camera_id=camera,
        captured_at=start + timedelta(seconds=10),
    )
    result = service.for_image(frame)
    assert result.available and result.offset_seconds == 12
    assert result.recording_segment_id == row.id and result.time_basis == "received"
    assert service.resolve(camera, start + timedelta(minutes=6)).reason == "recording_gap"
    row.expires_at = service._time(datetime.now(UTC) - timedelta(seconds=1))
    db.commit()
    assert service.for_image(frame).reason == "recording_expired"
    row.expires_at = None
    db.commit()
    (settings.videos_dir / "segment.mp4").unlink()
    assert service.for_image(frame).reason == "media_missing"


def test_source_clock_is_not_inferred_from_receive_time(recording_state):
    from app.models.media import Image
    from app.schemas.media import CameraRecordingCreate

    db, _, service = recording_state
    start = datetime(2026, 12, 1, 9, tzinfo=UTC)
    camera = uuid.uuid4()
    service.register(
        CameraRecordingCreate(
            camera_id=camera,
            video_url="/data/videos/segment.mp4",
            start_at=start,
            end_at=start + timedelta(minutes=5),
            time_basis="source",
        )
    )
    db.commit()
    result = service.for_image(
        Image(
            image_url="/data/frame.jpg",
            source_type="stream_frame",
            camera_id=camera,
            captured_at=start,
        )
    )
    assert not result.available and result.reason == "source_timestamp_unknown"


@pytest.mark.parametrize(
    "url",
    [
        "/data/videos/../secret.mp4",
        "https://example/segment.mp4",
        "/data/videos/link.mp4",
    ],
)
def test_registration_rejects_nonlocal_paths_and_links(recording_state, url):
    from app.schemas.media import CameraRecordingCreate

    _, settings, service = recording_state
    (settings.videos_dir / "link.mp4").symlink_to(settings.videos_dir / "segment.mp4")
    now = datetime.now(UTC)
    with pytest.raises(ValueError, match="invalid_source"):
        service.register(
            CameraRecordingCreate(
                camera_id=uuid.uuid4(),
                video_url=url,
                start_at=now,
                end_at=now + timedelta(minutes=1),
                time_basis="received",
            )
        )


def test_recording_and_sampling_apis_use_existing_playback_contract(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    from test_vector_index_queue_durability import load_app

    main = load_app(monkeypatch, tmp_path, "recording-api")
    from app.config.settings import get_settings
    from app.db.session import SessionLocal
    from app.models.media import Image, PersonCrop, VideoStream
    from app.services.time_utils import database_datetime

    main.init_db()
    settings = get_settings()
    settings.videos_dir.mkdir(parents=True, exist_ok=True)
    (settings.videos_dir / "registered.mp4").write_bytes(b"synthetic local media")
    start = datetime.now(UTC) - timedelta(minutes=1)
    camera_id = uuid.uuid4()
    with SessionLocal() as db:
        stream = VideoStream(name="test camera", stream_url="rtsp://unused", camera_id=camera_id)
        image = Image(
            image_url="/data/frames/test.jpg",
            source_type="stream_frame",
            camera_id=camera_id,
            captured_at=database_datetime(start + timedelta(seconds=20), settings, "sqlite"),
        )
        db.add_all([stream, image])
        db.flush()
        crop = PersonCrop(image_id=image.id, crop_url="/data/crops/test.jpg", bbox={})
        db.add(crop)
        db.commit()
        crop_id, stream_id = crop.id, stream.id
    client = TestClient(main.app)
    response = client.post(
        "/api/camera-recordings",
        json={
            "camera_id": str(camera_id),
            "video_url": "/data/videos/registered.mp4",
            "start_at": start.isoformat(),
            "end_at": (start + timedelta(minutes=5)).isoformat(),
            "time_basis": "received",
        },
    )
    assert response.status_code == 200, response.text
    segment_id = response.json()["id"]
    playback = client.get(f"/api/person-crops/{crop_id}/playback").json()
    assert playback["available"] and playback["offset_seconds"] == 20
    assert playback["recording_segment_id"] == segment_id
    assert len(client.get(f"/api/camera-recordings?camera_id={camera_id}").json()) == 1
    changed = client.patch(
        f"/api/streams/{stream_id}/sampling", json={"frame_interval_seconds": 0.5}
    )
    assert changed.status_code == 200 and changed.json()["frame_interval_seconds"] == 0.5
    assert (
        client.patch(
            f"/api/streams/{stream_id}/sampling", json={"frame_interval_seconds": 0}
        ).status_code
        == 422
    )
    budget = client.patch(
        f"/api/streams/{stream_id}/budget",
        json={
            "motion_enabled": True,
            "full_frame_interval_seconds": 15,
            "detection_budget_ms_per_minute": 500,
        },
    )
    assert budget.status_code == 200 and budget.json()["motion_enabled"] is True
    stream = client.get(f"/api/streams/{stream_id}").json()
    assert stream["sampling_budget"]["full_frame_interval_seconds"] == 15
    assert (
        client.patch(f"/api/streams/{stream_id}/budget", json={"motion_enabled": False}).json()[
            "full_frame_interval_seconds"
        ]
        == 15
    )
    assert client.delete(f"/api/camera-recordings/{segment_id}").json() == {"deleted": True}
    assert (
        client.get(f"/api/person-crops/{crop_id}/playback").json()["reason"]
        == "recording_not_configured"
    )
    assert (settings.videos_dir / "registered.mp4").exists()  # metadata deletion preserves media
