"""Synthetic track lifecycle and query contracts, with no devices or model downloads."""

import uuid
from datetime import datetime, timedelta

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.config.settings import Settings
from app.db.session import Base
from app.models import events, persons, reid, vectors  # noqa: F401
from app.models.media import Image, PersonCrop, SingleCameraTrack
from app.models.persons import Person
from app.models.vectors import VectorIndexCapacityLock
from app.services.appearance_tracker import AppearanceTracker
from app.services.observation_index import ObservationIndexService
from app.services.persons import PersonService
from app.services.tracks import TrackService


@pytest.fixture
def state(tmp_path):
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine, autoflush=False) as db:
        db.add(VectorIndexCapacityLock(target="observation_index", revision=0))
        db.commit()
        settings = Settings(_env_file=None, data_dir=tmp_path)
        yield db, TrackService(db), ObservationIndexService(db, settings), settings
    engine.dispose()


def sample(state, track_id, session, when, quality, person=None):
    db, tracks, observations, _ = state
    tracks.observe([str(track_id)], session, when, uuid.UUID(int=1), None)
    image = Image(image_url="/data/frame.jpg", captured_at=when)
    db.add(image)
    db.flush()
    crop = PersonCrop(
        image_id=image.id,
        crop_url=f"/data/{uuid.uuid4()}.jpg",
        captured_at=when,
        bbox={"track_id": str(track_id), "roi_quality": {"score": quality}},
        person_id=person.id if person else None,
        person_id_source="manual" if person else None,
    )
    db.add(crop)
    db.flush()
    tracks.record_samples([crop], session, when, source_offset_seconds=2.5)
    observations.upsert_crop(crop)
    db.commit()
    return crop


def test_first_best_and_last_are_separate_and_receive_time_is_explicit(state):
    db, tracks, observations, _ = state
    start = datetime(2026, 12, 2, 9)
    session = tracks.start_session(uuid.uuid4(), start)
    track_id = uuid.uuid4()
    first = sample(state, track_id, session, start, 0.2)
    best = sample(state, track_id, session, start + timedelta(seconds=2), 0.9)
    last = sample(state, track_id, session, start + timedelta(seconds=4), 0.4)
    tracks.observe([str(track_id)], session, start + timedelta(seconds=20), uuid.UUID(int=1), None)
    db.commit()
    track = db.get(SingleCameraTrack, track_id)
    assert (track.first_crop_id, track.best_crop_id, track.last_crop_id) == (
        first.id,
        best.id,
        last.id,
    )
    rows, total = observations.list_rows(group_by_track=True)
    assert total == 1 and rows[0].crop_id == best.id
    assert rows[0].first_seen == start
    assert rows[0].last_seen == start + timedelta(seconds=20)
    assert set(rows[0].member_crop_ids) == {first.id, best.id, last.id}
    assert rows[0].time_basis == "received" and rows[0].source_at is None
    assert rows[0].source_offset_seconds == 2.5
    assert [crop.id for crop in tracks.members_for_crop(best.id)] == [first.id, best.id, last.id]


def test_track_session_cannot_be_reused_and_new_visit_stays_separate(state):
    _, tracks, observations, _ = state
    start = datetime(2026, 12, 2, 9)
    one = tracks.start_session(uuid.uuid4(), start)
    two = tracks.start_session(one.stream_id, start + timedelta(seconds=30))
    track_id = uuid.uuid4()
    sample(state, track_id, one, start, 1)
    with pytest.raises(ValueError, match="cannot span"):
        tracks.observe([str(track_id)], two, start, None, None)
    sample(state, uuid.uuid4(), two, start + timedelta(seconds=30), 1)
    assert observations.list_rows(group_by_track=True)[1] == 2


def test_legacy_sampling_tokens_do_not_become_tracks(state):
    db, tracks, observations, _ = state
    image = Image(image_url="/data/legacy.jpg")
    db.add(image)
    db.flush()
    for _ in range(2):
        crop = PersonCrop(
            image_id=image.id,
            crop_url="/data/legacy.jpg",
            bbox={"sampling_visit_token": "shared-old-token"},
        )
        db.add(crop)
        db.flush()
        observations.upsert_crop(crop)
    db.commit()
    rows, total = observations.list_rows(group_by_track=True)
    assert total == 2
    assert all(not getattr(row, "track_id", None) for row in rows)
    assert len(tracks.members_for_crop(rows[0].crop_id)) == 1


def test_first_appearance_and_count_use_track_endpoints_without_changing_manual_identity(state):
    db, tracks, observations, settings = state
    person = Person(name="测试人员")
    db.add(person)
    db.flush()
    start = datetime(2026, 12, 2, 9)
    session = tracks.start_session(uuid.uuid4(), start)
    track_id = uuid.uuid4()
    first = sample(state, track_id, session, start, 0.3, person)
    sample(state, track_id, session, start + timedelta(seconds=3), 0.9, person)
    tracks.observe([str(track_id)], session, start + timedelta(seconds=45), None, None)
    db.commit()
    count, earliest, latest, points = PersonService(db, settings).attendance_summary(
        person,
        start - timedelta(seconds=1),
        start + timedelta(minutes=1),
        limit=1,
    )
    assert count == 1 and len(points) == 1
    assert earliest.recognized_at == start
    assert latest.recognized_at == start + timedelta(seconds=45)
    assert earliest.track_id == track_id and earliest.time_basis == "received"
    db.refresh(first)
    assert first.person_id == person.id and first.person_id_source == "manual"
    rows, total = observations.list_rows(group_by_track=True, only_named=True)
    assert total == 1 and rows[0].person_id == person.id


def test_tracker_uses_independent_track_ids_and_expires_visits():
    tracker = AppearanceTracker(match_distance=0.2, idle_seconds=6, max_seconds=300)
    tracker.new_visits([(0.4, 0.5), (0.6, 0.5)], 0)
    initial = tracker.observed_tracks()
    assert len(set(initial.values())) == 2
    assert set(initial.values()).isdisjoint(tracker.retained_tokens().values())
    assert tracker.new_visits([(0.41, 0.5), (0.59, 0.5)], 2) == []
    assert tracker.observed_tracks() == initial
    tracker.new_visits([(0.41, 0.5)], 20)
    assert tracker.observed_tracks()[0] not in initial.values()


def test_two_crossing_bodies_keep_motion_tracks_through_short_occlusion():
    pytest.importorskip("scipy")
    tracker = AppearanceTracker(
        match_distance=0.2, idle_seconds=6, max_seconds=300, use_box_assignment=True
    )

    def update(xs, now):
        tracker.new_visits(
            [(x / 200, 0.5) for x in xs], now, boxes=[(x, 0, x + 60, 120) for x in xs]
        )
        return tracker.observed_tracks()

    initial = update([0, 100], 0)
    update([20, 80], 1)
    update([40, 60], 2)
    # Detection order follows screen position; the moving bodies have crossed.
    crossed = update([40, 60], 3)
    assert crossed == {0: initial[1], 1: initial[0]}
    tracker.new_visits([], 4, boxes=[])
    after_gap = update([0, 100], 5)
    assert after_gap == {0: initial[1], 1: initial[0]}
