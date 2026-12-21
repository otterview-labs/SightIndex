"""The real crop writer and stream finalizer must share their first SQL commit."""

import uuid
from datetime import datetime
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session


@pytest.mark.parametrize("fail_finalizer", [False, True])
def test_crop_files_track_members_counts_and_frame_commit_together(
    tmp_path, sample_jpeg, fail_finalizer
):
    from app.config.settings import Settings
    from app.db.session import Base
    from app.models import persons, reid, vectors  # noqa: F401
    from app.models.events import CountingEvent
    from app.models.media import Image, PersonCrop, SingleCameraTrack, TrackMember
    from app.services.frame_processing import Detection, FrameProcessingService
    from app.services.stream_runtime import StreamRuntime
    from app.services.tracks import TrackService

    settings = Settings(
        _env_file=None,
        data_dir=tmp_path,
        person_detector="whole_frame",
        face_recognition_on_ingest=False,
        appearance_tone_on_ingest=False,
        vector_index_on_ingest=False,
        reid_enabled=False,
    )
    settings.frames_dir.mkdir(parents=True)
    (settings.frames_dir / "atomic.jpg").write_bytes(sample_jpeg)
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine, autoflush=False) as db:
        tracks = TrackService(db)
        when = datetime(2026, 12, 2, 9)
        session = tracks.start_session(uuid.uuid4(), when)
        db.commit()
        track_id = uuid.uuid4()
        tracks.observe([str(track_id)], session, when, None, None)
        image = Image(
            image_url="/data/frames/atomic.jpg", source_type="stream_frame", captured_at=when
        )
        db.add(image)
        db.flush()
        processor = FrameProcessingService(db, settings)
        detection = Detection(
            bbox={"x": 0, "y": 0, "width": 60, "height": 45, "track_id": str(track_id)},
            confidence=0.9,
        )
        finalized = []

        def finalize(crops):
            assert len(crops) == 1
            tracks.record_samples(crops, session, when)
            db.add(
                CountingEvent(
                    image_id=image.id,
                    crop_id=crops[0].id,
                    count_type="line_crossing",
                    direction="a_to_b",
                    counted_at=when,
                )
            )
            db.flush()
            finalized.append(crops[0].id)
            if fail_finalizer:
                raise RuntimeError("synthetic finalize failure")

        if fail_finalizer:
            with pytest.raises(RuntimeError, match="finalize failure"):
                StreamRuntime._process_frame_transaction(processor, image, [detection], finalize)
        else:
            StreamRuntime._process_frame_transaction(processor, image, [detection], finalize)
        assert len(finalized) == 1
        assert "stream_frame_finalize" not in db.info
        expected = 0 if fail_finalizer else 1
        for model in (Image, PersonCrop, SingleCameraTrack, TrackMember, CountingEvent):
            assert db.scalar(select(func.count()).select_from(model)) == expected
        assert len(list(settings.crops_dir.glob("*.jpg"))) == expected
    engine.dispose()


def test_unverified_offsets_and_naive_source_dates_never_become_wall_clock():
    from app.services.stream_runtime import StreamRuntime

    when = datetime(2026, 12, 2, 9)
    assert (
        StreamRuntime._verified_source_time(
            SimpleNamespace(last_source_at=when, last_source_time_basis="rtcp_ntp")
        )
        is None
    )
    assert (
        StreamRuntime._verified_source_time(
            SimpleNamespace(last_source_at=123, last_source_time_basis="pts")
        )
        is None
    )
