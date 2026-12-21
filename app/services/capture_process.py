"""A bounded RTSP decoder lifetime, including native calls that ignore timeouts."""

import math
import multiprocessing
import threading
import time
from datetime import datetime
from multiprocessing.connection import Connection
from typing import Any

from app.config.settings import Settings


def _decode(connection: Connection, source: str, options: dict[str, Any]) -> None:
    # A fresh process avoids sharing FFmpeg and CUDA state with the API's worker threads.
    import cv2

    from app.services.opencv_capture import open_video_capture

    capture = None
    try:
        capture = open_video_capture(cv2, source, Settings(_env_file=None, **options))
        connection.send(capture.isOpened())
        while capture.isOpened() and connection.recv() == "read":
            ok, frame = capture.read()
            # PTS is useful for ordering within this connection but is not a wall clock.
            try:
                offset_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC)) if ok else 0.0
                offset = offset_ms / 1000 if math.isfinite(offset_ms) and offset_ms > 0 else None
            except Exception:
                offset = None  # Optional decoder timing must never discard a usable frame.
            connection.send(
                (
                    ok,
                    frame,
                    {
                        "source_offset_seconds": offset,
                        # OpenCV does not expose an RTCP/NTP frame clock. A future decoder adapter
                        # may supply timezone-aware source_at + rtcp_ntp/vendor_capture provenance.
                        "source_at": None,
                        "source_time_basis": None,
                    },
                )
            )
    except (EOFError, BrokenPipeError, OSError):
        pass
    finally:
        if capture is not None:
            capture.release()
        connection.close()


class CaptureProcess:
    """Own exactly one decoder process; stop/reconnect reaps it before creating another."""

    def __init__(
        self,
        source: str,
        settings: Settings,
        stop_event: threading.Event,
    ) -> None:
        context = multiprocessing.get_context("spawn")
        self._connection, child = context.Pipe()
        self._stop_event = stop_event
        self._read_timeout = settings.rtsp_read_timeout_ms / 1000.0
        self.last_source_at: datetime | None = None
        self.last_source_time_basis: str | None = None
        self.last_source_offset_seconds: float | None = None
        self.last_received_at: float | None = None
        self._opened = False
        self._closed = False
        options = {
            field: getattr(settings, field)
            for field in ("rtsp_transport", "rtsp_open_timeout_ms", "rtsp_read_timeout_ms")
        }
        self._process = context.Process(
            target=_decode,
            args=(child, source, options),
            daemon=True,
            name="sightindex-rtsp-decoder",
        )
        try:
            self._process.start()
            child.close()
            self._opened = bool(self._receive(settings.rtsp_open_timeout_ms / 1000.0 + 2))
        except BaseException:
            child.close()
            self.release()
            raise
        if not self._opened:
            self.release()

    def _receive(self, timeout: float) -> Any:
        deadline = time.monotonic() + timeout
        while not self._stop_event.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Camera decoder timed out")
            if self._connection.poll(min(remaining, 0.1)):
                return self._connection.recv()
            if not self._process.is_alive():
                raise OSError("Camera decoder exited")
        raise InterruptedError("Camera capture stopped")

    def isOpened(self) -> bool:  # noqa: N802 - OpenCV-compatible boundary
        return self._opened and not self._closed

    def read(self) -> tuple[bool, Any]:
        self._connection.send("read")
        packet = self._receive(self._read_timeout)
        self.last_received_at = time.time()
        metadata = packet[2] if len(packet) > 2 else None
        self.last_source_at = None
        self.last_source_time_basis = None
        self.last_source_offset_seconds = metadata if isinstance(metadata, (int, float)) else None
        if isinstance(metadata, dict):
            self.last_source_offset_seconds = metadata.get("source_offset_seconds")
            basis, raw_source = metadata.get("source_time_basis"), metadata.get("source_at")
            if basis in {"rtcp_ntp", "vendor_capture"} and isinstance(raw_source, str):
                try:
                    source = datetime.fromisoformat(raw_source.replace("Z", "+00:00"))
                    if source.tzinfo is not None and source.utcoffset() is not None:
                        self.last_source_at, self.last_source_time_basis = source, basis
                except ValueError:
                    pass
        offset = self.last_source_offset_seconds
        if (
            isinstance(offset, bool)
            or not isinstance(offset, (int, float))
            or not math.isfinite(offset)
            or offset < 0
        ):
            self.last_source_offset_seconds = None
        return packet[0], packet[1]

    def release(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._opened = False
        self._connection.close()
        process = self._process
        if process.pid is None:
            return
        # Never call VideoCapture.release concurrently with a blocked native read. Terminating
        # its isolated owner lets the OS reclaim decoder memory, sockets and threads together.
        if process.is_alive():
            process.terminate()
        process.join(timeout=1)
        if process.is_alive():
            process.kill()
            process.join(timeout=1)
        if process.is_alive():
            raise RuntimeError("Camera decoder could not be reaped; refusing to reconnect")
        process.close()
