import logging
import shutil
import threading
import time
import uuid
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

from sqlalchemy.orm import Session

from app.config.settings import Settings, get_settings
from app.db.session import SessionLocal
from app.models.media import Image, VideoStream
from app.services.appearance_tracker import AppearanceTracker
from app.services.capture_process import CaptureProcess
from app.services.crop_quality import measure_person_roi
from app.services.frame_processing import Detection, FrameProcessingService
from app.services.stream_budget import StreamBudgetPolicy, StreamDetectionBudget
from app.services.stream_health import StreamHealthService
from app.services.time_utils import local_now
from app.services.tracks import TrackService
from app.services.vector_index_queue import VectorQueueFullError
from app.services.video_processing import CountingLine, PersonTrack, VideoProcessingService

logger = logging.getLogger("sightindex.stream_diagnostics")


class StreamRuntime:
    def __init__(self) -> None:
        self._stop_events: dict[uuid.UUID, threading.Event] = {}
        self._threads: dict[uuid.UUID, threading.Thread] = {}
        self._restart_on_shutdown: set[uuid.UUID] = set()
        self._lock = threading.Lock()

    def is_running(self, stream_id: uuid.UUID) -> bool:
        thread = self._threads.get(stream_id)
        return thread is not None and thread.is_alive()

    def start(self, stream_id: uuid.UUID) -> str:
        with self._lock:
            if self.is_running(stream_id):
                return "already running"
            stop_event = threading.Event()
            self._restart_on_shutdown.discard(stream_id)
            thread = threading.Thread(
                target=self._run_capture_loop,
                args=(stream_id, stop_event),
                daemon=True,
                name=f"sightindex-stream-{stream_id}",
            )
            self._stop_events[stream_id] = stop_event
            self._threads[stream_id] = thread
            thread.start()
            return "started"

    def stop(self, stream_id: uuid.UUID) -> str:
        with self._lock:
            stop_event = self._stop_events.get(stream_id)
            if stop_event is None:
                return "not running"
            self._restart_on_shutdown.discard(stream_id)
            stop_event.set()
            return "stopping"

    def wait_stopped(self, stream_id: uuid.UUID, timeout_seconds: float = 10.0) -> bool:
        with self._lock:
            thread = self._threads.get(stream_id)
        if thread is None:
            return True
        thread.join(timeout=max(timeout_seconds, 0.0))
        return not thread.is_alive()

    def stop_all(self) -> None:
        with self._lock:
            restarting = [
                stream_id
                for stream_id, thread in self._threads.items()
                if thread.is_alive() and not self._stop_events[stream_id].is_set()
            ]
            self._restart_on_shutdown.update(restarting)
            for event in self._stop_events.values():
                event.set()
            threads = list(self._threads.values())
        for thread in threads:
            thread.join(timeout=3)
        # An API upgrade is not a user request to disable the cameras. Preserve autostart.
        with SessionLocal() as db:
            for stream_id in restarting:
                stream = db.get(VideoStream, stream_id)
                if stream is not None:
                    stream.status = "starting"
            db.commit()

    def _run_capture_loop(self, stream_id: uuid.UUID, stop_event: threading.Event) -> None:
        try:
            import cv2  # type: ignore[import-not-found]
        except Exception as exc:
            self._mark_error(stream_id, f"OpenCV is not installed: {exc}")
            return

        while not stop_event.is_set():
            db = SessionLocal()
            stream = db.get(VideoStream, stream_id)
            if stream is None:
                db.close()
                return
            reconnect_interval = stream.reconnect_interval_seconds
            settings = get_settings()
            stream.status = "starting"
            stream.last_error = None
            stream.started_at = stream.started_at or local_now(settings)
            db.commit()
            db.refresh(stream)
            counting_line_value = self._counting_line_value(stream.counting_line)
            counting_line = self._counting_line(counting_line_value)
            tracks: dict[int, PersonTrack] = {}
            next_track_id = 1
            visits = AppearanceTracker(
                match_distance=settings.person_crop_visit_match_distance,
                idle_seconds=max(
                    settings.person_crop_visit_idle_seconds, stream.frame_interval_seconds * 2
                ),
                max_seconds=settings.person_crop_visit_max_seconds,
                max_samples_per_visit=settings.person_crop_visit_max_samples,
                min_sample_interval_seconds=settings.person_crop_visit_sample_interval_seconds,
                quality_improvement_ratio=settings.person_crop_visit_quality_improvement_ratio,
                use_box_assignment=settings.person_detector.lower() == "focusai",
            )
            detection_budget = StreamDetectionBudget()
            previous_frame_reference = None
            warmup_frames_remaining = int(settings.stream_warmup_frames)
            last_diagnostic_at = 0.0
            queue_backpressure_failures = 0
            last_read_heartbeat = float("-inf")
            capture = None
            try:
                capture = CaptureProcess(stream.stream_url, settings, stop_event)
            except InterruptedError:
                db.close()
                break
            except (OSError, EOFError):
                pass
            if capture is None or not capture.isOpened():
                stream.consecutive_read_failures += 1
                StreamHealthService(db).fail(
                    stream.id, "capture", "Could not open stream within the configured timeout"
                )
                self._set_stream_error(
                    db,
                    stream,
                    "Could not open stream within the configured timeout",
                    status="error",
                )
                db.close()
                stop_event.wait(reconnect_interval)
                continue
            capture_session = TrackService(db).start_session(stream.id, local_now(settings))
            db.commit()
            try:
                while not stop_event.is_set():
                    read_timed_out = False
                    stage_started = time.monotonic()
                    pipeline_stage = "capture"
                    try:
                        ok, frame = capture.read()
                    except InterruptedError:
                        break
                    except (OSError, EOFError):
                        ok, frame = False, None
                        read_timed_out = True
                    if ok:
                        frame = self._sharpest_of_burst(capture, frame, cv2, settings, stop_event)
                    if not ok:
                        stream.consecutive_read_failures += 1
                        reason = (
                            "Frame read timed out" if read_timed_out else "Failed to read frame"
                        )
                        StreamHealthService(db).fail(stream.id, "capture", reason)
                        self._set_stream_error(db, stream, reason, status="error")
                        break
                    StreamHealthService(db).record(
                        stream.id,
                        "capture",
                        datetime.now(UTC),
                        (time.monotonic() - stage_started) * 1000,
                    )
                    if time.monotonic() - last_read_heartbeat >= 5:
                        stream.last_frame_read_at = datetime.now(UTC)
                        stream.consecutive_read_failures = 0
                        stream.status = "running"
                        stream.last_error = None
                        db.commit()
                        last_read_heartbeat = time.monotonic()
                    settings = get_settings()
                    if warmup_frames_remaining > 0:
                        warmup_frames_remaining -= 1
                        stop_event.wait(stream.frame_interval_seconds)
                        continue
                    is_usable, frame_reference = self._usable_frame_reference(
                        frame,
                        previous_frame_reference,
                        cv2,
                        settings,
                    )
                    if not is_usable:
                        last_diagnostic_at = self._log_diagnostic(
                            settings=settings,
                            stream=stream,
                            captured_at=local_now(settings),
                            last_diagnostic_at=last_diagnostic_at,
                            raw_detections=0,
                            quality_detections=0,
                            crossings=0,
                            reason="corrupt_frame_skipped",
                            counting_line_set=counting_line is not None,
                        )
                        stop_event.wait(stream.frame_interval_seconds)
                        continue
                    previous_frame_reference = (
                        frame_reference if frame_reference is not None else previous_frame_reference
                    )
                    db.refresh(stream)
                    policy_row = stream.sampling_budget
                    budget_policy = (
                        StreamBudgetPolicy(
                            **{
                                name: getattr(policy_row, name)
                                for name in (
                                    "motion_enabled",
                                    "motion_threshold",
                                    "full_frame_interval_seconds",
                                    "detection_budget_ms_per_minute",
                                )
                            }
                        )
                        if policy_row is not None
                        else StreamBudgetPolicy()
                    )
                    budget_idle = (
                        budget_policy.full_frame_interval_seconds * 2
                        if budget_policy.motion_enabled
                        or budget_policy.detection_budget_ms_per_minute > 0
                        else 0
                    )
                    visits.idle_seconds = max(
                        settings.person_crop_visit_idle_seconds,
                        stream.frame_interval_seconds * 2,
                        budget_idle,
                    )
                    if not detection_budget.should_detect(
                        frame, cv2, time.monotonic(), budget_policy
                    ):
                        StreamHealthService(db).skip(stream.id, detection_budget.last_reason)
                        db.commit()
                        stop_event.wait(stream.frame_interval_seconds)
                        continue
                    next_line_value = self._counting_line_value(stream.counting_line)
                    if next_line_value != counting_line_value:
                        counting_line_value = next_line_value
                        counting_line = self._counting_line(counting_line_value)
                        tracks = {}
                        next_track_id = 1
                    frame_url, frame_path, captured_at = self._write_frame_file(stream, frame, cv2)
                    received_epoch = getattr(capture, "last_received_at", None)
                    if isinstance(received_epoch, (int, float)):
                        captured_at = datetime.fromtimestamp(received_epoch, captured_at.tzinfo)
                    processor = FrameProcessingService(db, settings)
                    pipeline_stage = "detection"
                    stage_started = time.monotonic()
                    raw_detections = processor.detect_image_path(frame_path)
                    vehicle_detections = [
                        d
                        for d in raw_detections
                        if d.label
                        in {"car", "truck", "bus", "motorcycle", "bicycle", "van", "train"}
                    ]
                    frame_height, frame_width = frame.shape[:2]
                    detections = processor.quality_filter_detections(
                        raw_detections, frame_width, frame_height
                    )
                    detection_elapsed_ms = (time.monotonic() - stage_started) * 1000
                    detection_budget.detected(
                        frame, cv2, time.monotonic(), detection_elapsed_ms, budget_policy
                    )
                    StreamHealthService(db).record(
                        stream.id,
                        "detection",
                        datetime.now(UTC),
                        detection_elapsed_ms,
                    )
                    if counting_line is not None:
                        detections = self._first_sightings(
                            detections, frame, visits, retain_all=True
                        )
                        TrackService(db).observe(
                            list(visits.observed_tracks().values()),
                            capture_session,
                            captured_at,
                            stream.camera_id,
                            stream.location_id,
                            source_at=self._verified_source_time(capture),
                        )
                        crossings = []
                        tracks_before_crossing = {
                            track_id: replace(track) for track_id, track in tracks.items()
                        }
                        next_track_id_before_crossing = next_track_id
                        count_service = VideoProcessingService(db, settings)
                        crossings, next_track_id = count_service._line_crossings(
                            detections=detections,
                            frame=frame,
                            line=counting_line,
                            tracks=tracks,
                            next_track_id=next_track_id,
                            now=time.monotonic(),
                            max_idle_seconds=max(
                                settings.line_crossing_track_idle_seconds,
                                stream.frame_interval_seconds * 2.0,
                                budget_idle,
                            ),
                        )
                        if not crossings and not vehicle_detections:
                            reason = self._skip_reason(raw_detections, detections)
                            last_diagnostic_at = self._log_diagnostic(
                                settings=settings,
                                stream=stream,
                                captured_at=captured_at,
                                last_diagnostic_at=last_diagnostic_at,
                                raw_detections=len(raw_detections),
                                quality_detections=len(detections),
                                crossings=0,
                                reason=reason,
                                counting_line_set=True,
                                frame_path=frame_path,
                            )
                            db.commit()
                            frame_path.unlink(missing_ok=True)
                            stop_event.wait(stream.frame_interval_seconds)
                            continue

                        image = self._create_frame_image(db, stream, frame_url, captured_at)
                        crossing_detections = [
                            replace(
                                detections[crossing.detection_index],
                                source_index=crossing.detection_index,
                            )
                            for crossing in crossings
                        ]
                        try:
                            pipeline_stage = "ingest"
                            stage_started = time.monotonic()
                            crops = self._process_frame_transaction(
                                processor,
                                image,
                                [*crossing_detections, *vehicle_detections],
                                partial(
                                    self._finalize_stream_frame,
                                    db,
                                    stream,
                                    image,
                                    capture_session,
                                    captured_at,
                                    stage_started,
                                    capture,
                                    count_service=count_service,
                                    crossings=crossings,
                                ),
                            )
                        except VectorQueueFullError as exc:
                            tracks = tracks_before_crossing
                            next_track_id = next_track_id_before_crossing
                            queue_backpressure_failures += 1
                            last_diagnostic_at, backoff_seconds = self._handle_vector_queue_full(
                                db=db,
                                stream=stream,
                                settings=settings,
                                captured_at=captured_at,
                                last_diagnostic_at=last_diagnostic_at,
                                frame_path=frame_path,
                                raw_detections=len(raw_detections),
                                quality_detections=len(detections),
                                crossings=len(crossings),
                                failures=queue_backpressure_failures,
                                error=exc,
                            )
                            stop_event.wait(backoff_seconds)
                            continue
                        self._refresh_crossing_identity(db, image, crops, count_service)
                        self._try_index_frame_image(db, image, settings)
                        queue_backpressure_failures = 0
                        last_diagnostic_at = self._log_diagnostic(
                            settings=settings,
                            stream=stream,
                            captured_at=captured_at,
                            last_diagnostic_at=last_diagnostic_at,
                            raw_detections=len(raw_detections),
                            quality_detections=len(detections),
                            crossings=len(crossings),
                            reason="crossing_saved",
                            counting_line_set=True,
                            frame_path=frame_path,
                            force=True,
                        )
                    elif detections or vehicle_detections or settings.stream_store_empty_frames:
                        # With a counting line the crossing already picks the one frame worth
                        # storing; without one, every frame of a stationary person qualifies.
                        visits_before_frame = visits.snapshot()
                        if detections:
                            detections = self._first_sightings(
                                detections,
                                frame,
                                visits,
                                retain_all=not settings.person_crop_dedupe_enabled,
                            )
                            TrackService(db).observe(
                                list(visits.observed_tracks().values()),
                                capture_session,
                                captured_at,
                                stream.camera_id,
                                stream.location_id,
                                source_at=self._verified_source_time(capture),
                            )
                            if (
                                not detections
                                and not vehicle_detections
                                and not settings.stream_store_empty_frames
                            ):
                                last_diagnostic_at = self._log_diagnostic(
                                    settings=settings,
                                    stream=stream,
                                    captured_at=captured_at,
                                    last_diagnostic_at=last_diagnostic_at,
                                    raw_detections=len(raw_detections),
                                    quality_detections=0,
                                    crossings=0,
                                    reason="already_stored_this_visit",
                                    counting_line_set=False,
                                    frame_path=frame_path,
                                )
                                db.commit()
                                frame_path.unlink(missing_ok=True)
                                stop_event.wait(stream.frame_interval_seconds)
                                continue
                        image = self._create_frame_image(db, stream, frame_url, captured_at)
                        try:
                            pipeline_stage = "ingest"
                            stage_started = time.monotonic()
                            crops = self._process_frame_transaction(
                                processor,
                                image,
                                [*detections, *vehicle_detections],
                                partial(
                                    self._finalize_stream_frame,
                                    db,
                                    stream,
                                    image,
                                    capture_session,
                                    captured_at,
                                    stage_started,
                                    capture,
                                ),
                            )
                            if settings.person_crop_dedupe_enabled:
                                saved_tokens = {
                                    crop.bbox["sampling_visit_token"]
                                    for crop in crops
                                    if isinstance(crop.bbox.get("sampling_visit_token"), str)
                                }
                                visits.rollback_retained(
                                    set(visits.retained_tokens().values()) - saved_tokens,
                                    visits_before_frame,
                                )
                        except VectorQueueFullError as exc:
                            # This frame is being dropped, so its visits were never stored.
                            visits.restore(visits_before_frame)
                            queue_backpressure_failures += 1
                            last_diagnostic_at, backoff_seconds = self._handle_vector_queue_full(
                                db=db,
                                stream=stream,
                                settings=settings,
                                captured_at=captured_at,
                                last_diagnostic_at=last_diagnostic_at,
                                frame_path=frame_path,
                                raw_detections=len(raw_detections),
                                quality_detections=len(detections),
                                crossings=0,
                                failures=queue_backpressure_failures,
                                error=exc,
                            )
                            stop_event.wait(backoff_seconds)
                            continue
                        self._try_index_frame_image(db, image, settings)
                        queue_backpressure_failures = 0
                        last_diagnostic_at = self._log_diagnostic(
                            settings=settings,
                            stream=stream,
                            captured_at=captured_at,
                            last_diagnostic_at=last_diagnostic_at,
                            raw_detections=len(raw_detections),
                            quality_detections=len(detections),
                            crossings=0,
                            reason="saved_without_counting_line",
                            counting_line_set=False,
                            frame_path=frame_path,
                            force=bool(detections),
                        )
                    else:
                        last_diagnostic_at = self._log_diagnostic(
                            settings=settings,
                            stream=stream,
                            captured_at=captured_at,
                            last_diagnostic_at=last_diagnostic_at,
                            raw_detections=len(raw_detections),
                            quality_detections=len(detections),
                            crossings=0,
                            reason=self._skip_reason(raw_detections, detections),
                            counting_line_set=False,
                            frame_path=frame_path,
                        )
                        db.commit()
                        frame_path.unlink(missing_ok=True)
                    stop_event.wait(stream.frame_interval_seconds)
            except Exception:
                db.rollback()
                logger.exception("Frame processing failed for stream %s", stream_id)
                StreamHealthService(db).fail(
                    stream.id, pipeline_stage, "Frame processing failed; reconnecting"
                )
                self._set_stream_error(db, stream, "Frame processing failed; reconnecting")
            finally:
                try:
                    capture.release()
                except RuntimeError:
                    # The decoder process survived SIGTERM and SIGKILL (e.g. stuck in an
                    # uninterruptible kernel/GPU-driver wait). Suspend reconnect rather than
                    # creating another decoder owner for the same camera. The visible error
                    # remains available for recovery after the decoder/driver is repaired.
                    logger.exception("Could not reap decoder process for stream %s", stream_id)
                    self._set_stream_error(
                        db, stream, "Decoder could not be reaped; reconnect suspended"
                    )
                    with self._lock:
                        self._restart_on_shutdown.discard(stream_id)
                    stop_event.set()
                finally:
                    db.rollback()
                    session_row = db.get(type(capture_session), capture_session.id)
                    if session_row is not None:
                        session_row.ended_at = local_now(settings)
                        db.commit()
                    db.close()
            stop_event.wait(reconnect_interval)

        self._mark_stopped(stream_id)

    @staticmethod
    def _process_frame_transaction(processor, image, detections, finalize):
        """Attach stream facts inside the crop/outbox transaction, before its first commit."""
        db = processor.db
        previous = db.info.get("stream_frame_finalize")
        finalized = False

        def finalize_once(crops):
            nonlocal finalized
            if not finalized:
                finalize(crops)
                finalized = True

        db.info["stream_frame_finalize"] = finalize_once
        try:
            crops = processor.process_image(image, detections=detections)
            if not finalized:  # Also supports small custom processors without a commit hook.
                finalize_once(crops)
                db.commit()
            return crops
        finally:
            if previous is None:
                db.info.pop("stream_frame_finalize", None)
            else:
                db.info["stream_frame_finalize"] = previous

    @staticmethod
    def _finalize_stream_frame(
        db,
        stream,
        image,
        capture_session,
        captured_at,
        stage_started,
        capture,
        crops,
        *,
        count_service=None,
        crossings=None,
    ):
        TrackService(db).record_samples(
            crops,
            capture_session,
            captured_at,
            source_offset_seconds=getattr(capture, "last_source_offset_seconds", None),
            source_at=StreamRuntime._verified_source_time(capture),
            source_time_basis=getattr(capture, "last_source_time_basis", None),
        )
        if count_service is not None:
            count_service._create_line_crossing_events(
                crossings=crossings,
                crops_by_detection_index=count_service._crops_by_detection_index(crops),
                counted_at=captured_at,
                camera_id=stream.camera_id,
                location_id=stream.location_id,
                stream_id=stream.id,
                image=image,
            )
        StreamHealthService(db).record(
            stream.id,
            "ingest",
            datetime.now(UTC),
            (time.monotonic() - stage_started) * 1000,
        )
        stream.last_frame_image_id = image.id
        stream.status = "running"
        stream.last_error = None

    @staticmethod
    def _refresh_crossing_identity(db, image, crops, count_service):
        """Face work may finish after the atomic crop/count commit; enrich without duplication."""
        from sqlalchemy import select

        from app.models.events import CountingEvent

        by_crop = {crop.id: crop for crop in crops}
        for counted in db.scalars(
            select(CountingEvent).where(
                CountingEvent.image_id == image.id, CountingEvent.crop_id.in_(by_crop)
            )
        ):
            crop = by_crop[counted.crop_id]
            event = count_service._recognition_event_for_crop(crop)
            if crop.identity_is_protected and event and event.person_id != crop.person_id:
                event = None
            counted.person_id = event.person_id if event and event.person_id else crop.person_id
            counted.recognition_event_id = event.id if event else None
            counted.unknown_cluster_id = event.unknown_cluster_id if event else None
        db.commit()

    @staticmethod
    def _verified_source_time(capture):
        source = getattr(capture, "last_source_at", None)
        basis = getattr(capture, "last_source_time_basis", None)
        if (
            basis in {"rtcp_ntp", "vendor_capture"}
            and isinstance(source, datetime)
            and source.tzinfo is not None
            and source.utcoffset() is not None
        ):
            return source
        return None

    @staticmethod
    def _first_sightings(
        detections: list[Detection],
        frame: object,
        visits: AppearanceTracker,
        *,
        retain_all: bool = False,
    ) -> list[Detection]:
        """Keep first sightings and bounded ROI-quality improvements, without identity claims."""

        height, width = frame.shape[:2]
        centers = []
        boxes = []
        qualities: list[float | None] = []
        measured_detections: list[Detection] = []
        for detection in detections:
            bbox = detection.bbox
            x = float(bbox.get("x", 0))
            y = float(bbox.get("y", 0))
            box_width = float(bbox.get("width", 0))
            box_height = float(bbox.get("height", 0))
            boxes.append((x, y, x + box_width, y + box_height))
            centers.append(
                ((x + box_width / 2) / max(width, 1), (y + box_height / 2) / max(height, 1))
            )
            quality = measure_person_roi(frame, bbox)
            qualities.append(quality.score if quality is not None else None)
            measured_detections.append(
                replace(detection, bbox={**bbox, "roi_quality": quality.metadata()})
                if quality is not None
                else detection
            )
        retained = visits.new_visits(
            centers,
            time.monotonic(),
            qualities=qualities,
            boxes=boxes if visits.use_box_assignment else None,
        )
        tokens = visits.retained_tokens()
        track_ids = visits.observed_tracks()
        return [
            replace(
                measured_detections[index],
                bbox={
                    **measured_detections[index].bbox,
                    "sampling_visit_token": tokens.get(index),
                    "track_id": track_ids[index],
                },
            )
            for index in (range(len(detections)) if retain_all else retained)
        ]

    def _write_frame_file(
        self, stream: VideoStream, frame: object, cv2: object
    ) -> tuple[str, Path, datetime]:
        settings = get_settings()
        settings.frames_dir.mkdir(parents=True, exist_ok=True)
        now = local_now(settings)
        filename = f"{stream.id}_{now.strftime('%Y%m%d%H%M%S%f')}.jpg"
        path = settings.frames_dir / filename
        cv2.imwrite(
            str(path),
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), int(settings.frame_jpeg_quality)],
        )
        return f"/data/frames/{filename}", path, now

    def _create_frame_image(
        self,
        db: Session,
        stream: VideoStream,
        image_url: str,
        captured_at: datetime,
    ) -> Image:
        image = Image(
            image_url=image_url,
            source_type="stream_frame",
            camera_id=stream.camera_id,
            location_id=stream.location_id,
            captured_at=captured_at,
        )
        db.add(image)
        db.flush()
        return image

    @staticmethod
    def _try_index_frame_image(db: Session, image: Image, settings: Settings) -> None:
        """Run the legacy synchronous image index only after the frame transaction commits."""

        from app.services.media import MediaService

        MediaService(db, settings)._try_index_image(image)

    def _skip_reason(self, raw_detections: list[object], quality_detections: list[object]) -> str:
        if not raw_detections:
            return "no_raw_detections"
        if not quality_detections:
            return "quality_filtered"
        return "no_line_crossing"

    def _handle_vector_queue_full(
        self,
        *,
        db: Session,
        stream: VideoStream,
        settings: Settings,
        captured_at: datetime,
        last_diagnostic_at: float,
        frame_path: Path,
        raw_detections: int,
        quality_detections: int,
        crossings: int,
        failures: int,
        error: VectorQueueFullError,
    ) -> tuple[float, float]:
        """Roll back the rejected crop transaction and keep capture alive with backoff."""

        db.rollback()
        backoff_seconds = self._queue_backoff_seconds(
            frame_interval_seconds=stream.frame_interval_seconds,
            failures=failures,
        )
        message = (
            "Vector index queue full; crop/index transaction rolled back; "
            f"retrying stream after {backoff_seconds:.1f}s: {error}"
        )
        StreamHealthService(db).fail(stream.id, "ingest", message)
        self._set_stream_error(db, stream, message, status="running")
        logger.warning(
            "stream_backpressure stream_id=%s failures=%s backoff_seconds=%.1f error=%s",
            stream.id,
            failures,
            backoff_seconds,
            error,
        )
        diagnostic_at = self._log_diagnostic(
            settings=settings,
            stream=stream,
            captured_at=captured_at,
            last_diagnostic_at=last_diagnostic_at,
            raw_detections=raw_detections,
            quality_detections=quality_detections,
            crossings=crossings,
            reason="vector_queue_full",
            counting_line_set=stream.counting_line is not None,
            frame_path=frame_path,
            force=True,
        )
        # Diagnostics copies the frame first when configured; the rejected source frame has no
        # database Image after rollback and must not accumulate as an orphan.
        frame_path.unlink(missing_ok=True)
        return diagnostic_at, backoff_seconds

    @staticmethod
    def _queue_backoff_seconds(frame_interval_seconds: float, failures: int) -> float:
        base = max(frame_interval_seconds, 0.2)
        return min(base * (2 ** min(max(failures - 1, 0), 6)), 30.0)

    def _log_diagnostic(
        self,
        *,
        settings: Settings,
        stream: VideoStream,
        captured_at: datetime,
        last_diagnostic_at: float,
        raw_detections: int,
        quality_detections: int,
        crossings: int,
        reason: str,
        counting_line_set: bool,
        frame_path: Path | None = None,
        force: bool = False,
    ) -> float:
        if not settings.stream_diagnostics_enabled:
            return last_diagnostic_at
        now = time.monotonic()
        if not force and now - last_diagnostic_at < settings.stream_diagnostics_interval_seconds:
            return last_diagnostic_at
        logger.warning(
            "stream_diag stream_id=%s name=%r captured_at=%s raw=%s quality=%s "
            "crossings=%s reason=%s line=%s frame=%s latest=%s",
            stream.id,
            stream.name,
            captured_at.isoformat(),
            raw_detections,
            quality_detections,
            crossings,
            reason,
            "set" if counting_line_set else "none",
            frame_path.name if frame_path else "-",
            self._keep_latest_diagnostic_frame(settings, stream, frame_path),
        )
        return now

    def _keep_latest_diagnostic_frame(
        self,
        settings: Settings,
        stream: VideoStream,
        frame_path: Path | None,
    ) -> str:
        if not settings.stream_diagnostics_keep_latest_frame or frame_path is None:
            return "-"
        try:
            settings.diagnostics_dir.mkdir(parents=True, exist_ok=True)
            target = settings.diagnostics_dir / f"latest_{stream.id}.jpg"
            shutil.copyfile(frame_path, target)
            return f"/data/diagnostics/{target.name}"
        except Exception as exc:
            return f"copy_error:{exc}"

    def _set_stream_error(
        self, db: Session, stream: VideoStream, message: str, status: str = "error"
    ) -> None:
        from app.models.media import StreamPipelineHealth

        health = db.get(StreamPipelineHealth, stream.id)
        stage = health.error_stage if health is not None and health.error_stage else "capture"
        StreamHealthService(db).fail(stream.id, stage, message)
        stream.status = status
        stream.last_error = message
        db.add(stream)
        db.commit()

    def _mark_error(self, stream_id: uuid.UUID, message: str) -> None:
        db = SessionLocal()
        stream = db.get(VideoStream, stream_id)
        if stream is not None:
            self._set_stream_error(db, stream, message)
        db.close()

    def _mark_stopped(self, stream_id: uuid.UUID) -> None:
        with self._lock:
            restarting = stream_id in self._restart_on_shutdown
        db = SessionLocal()
        stream = db.get(VideoStream, stream_id)
        if stream is not None:
            stream.status = "starting" if restarting else "stopped"
            if not restarting:
                stream.stopped_at = local_now(get_settings())
            db.add(stream)
            db.commit()
        db.close()
        with self._lock:
            self._stop_events.pop(stream_id, None)
            self._threads.pop(stream_id, None)

    def _counting_line_value(
        self,
        value: dict[str, object] | None,
    ) -> tuple[float, float, float, float] | None:
        if not value:
            return None
        try:
            return (
                float(value["x1"]),
                float(value["y1"]),
                float(value["x2"]),
                float(value["y2"]),
            )
        except (KeyError, TypeError, ValueError):
            return None

    def _counting_line(
        self,
        value: tuple[float, float, float, float] | None,
    ) -> CountingLine | None:
        if value is None:
            return None
        try:
            return VideoProcessingService.create_counting_line(*value)
        except ValueError:
            return None

    def _usable_frame_reference(
        self,
        frame: object,
        previous_reference: object | None,
        cv2: object,
        settings: Settings,
    ) -> tuple[bool, object | None]:
        threshold = settings.stream_corrupt_frame_mean_diff_threshold
        if threshold <= 0:
            return True, previous_reference
        try:
            reference = self._frame_reference(frame, cv2)
        except Exception:
            return True, previous_reference
        if previous_reference is None:
            return True, reference
        try:
            difference = cv2.absdiff(reference, previous_reference)
            mean_difference = float(cv2.mean(difference)[0])
        except Exception:
            return True, reference
        if mean_difference > threshold:
            return False, previous_reference
        return True, reference

    def _frame_reference(self, frame: object, cv2: object) -> object:
        resized = cv2.resize(frame, (160, 90))
        return cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    def _sharpest_of_burst(
        self,
        capture: object,
        frame: object,
        cv2: object,
        settings: Settings,
        stop_event: threading.Event,
    ) -> object:
        """Preserve the deployed optional sharpest-frame selection without losing a good read."""
        burst_size = settings.stream_sharpest_frame_burst_size
        if burst_size <= 1:
            return frame
        best_frame = frame
        best_received = getattr(capture, "last_received_at", None)
        best_offset = getattr(capture, "last_source_offset_seconds", None)
        best_source = getattr(capture, "last_source_at", None)
        best_basis = getattr(capture, "last_source_time_basis", None)
        best_score = self._sharpness_score(frame, cv2)
        for _ in range(burst_size - 1):
            if stop_event.is_set():
                break
            try:
                next_ok, next_frame = capture.read()
            except (InterruptedError, OSError, EOFError):
                break
            if not next_ok:
                break
            score = self._sharpness_score(next_frame, cv2)
            if score > best_score:
                best_score = score
                best_frame = next_frame
                best_received = getattr(capture, "last_received_at", None)
                best_offset = getattr(capture, "last_source_offset_seconds", None)
                best_source = getattr(capture, "last_source_at", None)
                best_basis = getattr(capture, "last_source_time_basis", None)
        # Keep timing attached to the chosen frame rather than the last burst read.
        if hasattr(capture, "last_received_at"):
            capture.last_received_at = best_received
            capture.last_source_offset_seconds = best_offset
            capture.last_source_at = best_source
            capture.last_source_time_basis = best_basis
        return best_frame

    def _sharpness_score(self, frame: object, cv2: object) -> float:
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            return float(cv2.Laplacian(gray, cv2.CV_64F).var())
        except Exception:
            return 0.0


stream_runtime = StreamRuntime()
