"""A blocked camera must not stop the other two camera loops or mix their health facts."""

import os
import threading
import types
from datetime import UTC, datetime

from test_vector_index_queue_durability import load_app


def test_three_synthetic_cameras_have_independent_progress_faults_and_stage_timings(
    monkeypatch, tmp_path
):
    main = load_app(
        monkeypatch,
        tmp_path,
        "three-cameras",
        STREAM_WARMUP_FRAMES="0",
        STREAM_SHARPEST_FRAME_BURST_SIZE="1",
        STREAM_DIAGNOSTICS_ENABLED="false",
    )
    from app.db.session import SessionLocal
    from app.models.media import PersonCrop, VideoStream
    from app.schemas.media import VideoStreamRead
    from app.services import stream_runtime
    from app.services.frame_processing import Detection

    main.init_db()
    blocked = threading.Event()
    release = threading.Event()
    completed = {key: threading.Event() for key in ("slow", "fast", "broken")}

    class Capture:
        def __init__(self, source, _settings, stop):
            self.source, self.stop = source, stop

        def isOpened(self):
            return True

        def read(self):
            if self.source == "slow":
                blocked.set()
                if not release.wait(5):
                    raise TimeoutError("test deadline")
            self.stop.set()
            return self.source != "broken", types.SimpleNamespace(shape=(200, 200, 3))

        def release(self):
            completed[self.source].set()

    class Processor:
        def __init__(self, db, _settings):
            self.db = db

        def detect_image_path(self, path):
            return [Detection(bbox={"x": 20, "y": 20, "width": 80, "height": 150}, confidence=0.9)]

        def quality_filter_detections(self, detections, *_args):
            return detections

        def process_image(self, image, detections):
            rows = [
                PersonCrop(
                    image_id=image.id,
                    crop_url="/data/test.jpg",
                    bbox=d.bbox,
                    camera_id=image.camera_id,
                    captured_at=image.captured_at,
                )
                for d in detections
            ]
            self.db.add_all(rows)
            self.db.flush()
            return rows

    def write_frame(stream, _frame, _cv2):
        path = tmp_path / f"{stream.id}.jpg"
        path.write_bytes(b"synthetic")
        return "/data/frame.jpg", path, datetime.now(UTC)

    monkeypatch.setattr(stream_runtime, "CaptureProcess", Capture)
    monkeypatch.setattr(stream_runtime, "FrameProcessingService", Processor)
    monkeypatch.setattr(stream_runtime, "measure_person_roi", lambda *_: None)
    runtime = stream_runtime.StreamRuntime()
    monkeypatch.setattr(runtime, "_usable_frame_reference", lambda *_: (True, None))
    monkeypatch.setattr(runtime, "_write_frame_file", write_frame)
    monkeypatch.setattr(runtime, "_try_index_frame_image", lambda *_: None)
    with SessionLocal() as db:
        rows = [
            VideoStream(name=name, stream_url=name, frame_interval_seconds=0.2)
            for name in completed
        ]
        db.add_all(rows)
        db.commit()
        ids = {row.name: row.id for row in rows}
    try:
        runtime.start(ids["slow"])
        assert blocked.wait(2)
        runtime.start(ids["fast"])
        runtime.start(ids["broken"])
        assert completed["fast"].wait(3), "a blocked camera stalled a healthy camera"
        assert completed["broken"].wait(3)
        assert not completed["slow"].is_set()
    finally:
        release.set()
        for stream_id in ids.values():
            runtime.wait_stopped(stream_id, 5)
    with SessionLocal() as db:
        for name in ("fast", "slow"):
            health = VideoStreamRead.model_validate(db.get(VideoStream, ids[name])).pipeline_health
            assert health.last_capture_at and health.last_detection_at and health.last_ingest_at
            assert health.capture_ms >= 0 and health.detection_ms >= 0 and health.ingest_ms >= 0
            assert health.error is None
        broken = db.get(VideoStream, ids["broken"]).pipeline_health
        assert broken.error_stage == "capture" and "Failed to read" in broken.error
        assert broken.last_detection_at is None and broken.last_ingest_at is None

        report_path = os.environ.get("SIGHTINDEX_SYNTHETIC_LOAD_OUTPUT")
        if report_path:
            from pathlib import Path

            from scripts.evaluate_reid_rankings import write_report

            samples = []
            for name, stream_id in ids.items():
                health = db.get(VideoStream, stream_id).pipeline_health
                samples.append(
                    {
                        "camera_id": name,
                        "samples": [
                            {
                                "capture_ms": health.capture_ms,
                                "detection_ms": health.detection_ms,
                                "ingest_ms": health.ingest_ms,
                                "error": health.error,
                            }
                        ],
                    }
                )
            write_report(
                Path(report_path),
                {
                    "synthetic": True,
                    "workload": "one blocked / one healthy / one failed capture",
                    "streams": samples,
                },
            )
