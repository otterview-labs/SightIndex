"""Restart-safe local edge upload outbox. Evidence is copied before enqueue returns."""

from __future__ import annotations

import fcntl
import hashlib
import json
import mimetypes
import os
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from urllib import error, request


class EdgeUploadSpool:
    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS uploads (
                key TEXT PRIMARY KEY, payload TEXT NOT NULL, evidence TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0, next_run_at REAL NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'pending', last_error TEXT)""")

    @contextmanager
    def _db(self):
        connection = sqlite3.connect(self.directory / "outbox.sqlite", timeout=20)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=FULL")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def enqueue(self, payload: dict, evidence: dict[str, Path] | None = None):
        from app.schemas.edge import EdgeEventRequest
        from app.services.edge import canonical

        payload = EdgeEventRequest.model_validate(payload).model_dump(mode="json")
        key = canonical({name: payload[name] for name in ("space_id", "device_id", "event_id")})
        attachments = {}
        for kind, source in (evidence or {}).items():
            if kind not in {"crop", "frame", "video"}:
                raise ValueError("unsupported evidence kind")
            source = Path(source)
            data = source.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            destination = self.directory / (digest + source.suffix.lower())
            temporary = destination.with_suffix(destination.suffix + ".tmp-" + os.urandom(8).hex())
            try:
                with temporary.open("wb") as handle:
                    handle.write(data)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, destination)
            finally:
                temporary.unlink(missing_ok=True)
            attachments[kind] = {
                "path": str(destination),
                "sha256": digest,
                "content_type": mimetypes.guess_type(source.name)[0] or "application/octet-stream",
            }
        serialized = json.dumps(payload, sort_keys=True)
        serialized_evidence = json.dumps(attachments, sort_keys=True)
        with self._db() as db:
            old = db.execute("SELECT payload, evidence FROM uploads WHERE key=?", (key,)).fetchone()
            if old:
                if old["payload"] != serialized or old["evidence"] != serialized_evidence:
                    raise ValueError("same event key has different payload/evidence")
            else:
                db.execute(
                    "INSERT INTO uploads(key,payload,evidence) VALUES(?,?,?)",
                    (key, serialized, serialized_evidence),
                )
        return key

    def status(self):
        with self._db() as db:
            return [
                dict(row)
                for row in db.execute(
                    "SELECT key,attempts,next_run_at,status,last_error FROM uploads ORDER BY rowid"
                )
            ]

    def retry_blocked(self, key):
        with self._db() as db:
            db.execute("UPDATE uploads SET status='pending',next_run_at=0 WHERE key=?", (key,))

    def drain(self, server: str, authorization: str, *, limit=100, now=None, transport=None):
        """Send once per eligible row; ack only after metadata and every attachment succeeded.

        A process lock serializes consumers. Server idempotency recovers a lost HTTP response.
        Network/5xx/429 failures retain rows with bounded exponential retry; other 4xx block
        for explicit operator repair. No long-running process or scheduler is started here.
        """
        now = time.time() if now is None else now
        send = transport or self._send
        counts = {"uploaded": 0, "retry": 0, "blocked": 0}
        with (self.directory / "consumer.lock").open("a+") as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return {**counts, "busy": True}
            with self._db() as db:
                rows = db.execute(
                    "SELECT * FROM uploads WHERE status='pending' AND next_run_at<=? "
                    "ORDER BY rowid LIMIT ?",
                    (now, limit),
                ).fetchall()
            for row in rows:
                try:
                    response = send(
                        server.rstrip("/") + "/api/edge/events",
                        "POST",
                        row["payload"].encode(),
                        {"Authorization": authorization, "Content-Type": "application/json"},
                    )
                    event_id = response["id"]
                    for kind, item in json.loads(row["evidence"]).items():
                        data = Path(item["path"]).read_bytes()
                        if hashlib.sha256(data).hexdigest() != item["sha256"]:
                            raise ValueError("local evidence checksum mismatch")
                        send(
                            server.rstrip("/") + f"/api/edge/events/{event_id}/evidence/{kind}",
                            "PUT",
                            data,
                            {
                                "Authorization": authorization,
                                "Content-Type": item["content_type"],
                                "X-Content-SHA256": item["sha256"],
                            },
                        )
                    with self._db() as db:
                        db.execute("DELETE FROM uploads WHERE key=?", (row["key"],))
                    counts["uploaded"] += 1
                except Exception as exc:
                    transient = isinstance(exc, (OSError, TimeoutError))
                    if isinstance(exc, error.HTTPError):
                        transient = exc.code in {408, 429} or exc.code >= 500
                    status = "pending" if transient else "blocked"
                    attempts = row["attempts"] + 1
                    delay = min(3600, 2 ** min(attempts, 12))
                    with self._db() as db:
                        db.execute(
                            "UPDATE uploads SET attempts=?,next_run_at=?,status=?,last_error=? "
                            "WHERE key=?",
                            (
                                attempts,
                                now + delay,
                                status,
                                type(exc).__name__ + ": " + str(exc)[:500],
                                row["key"],
                            ),
                        )
                    counts["retry" if transient else "blocked"] += 1
            return counts

    @staticmethod
    def _send(url, method, data, headers):
        req = request.Request(url, data=data, method=method, headers=headers)
        with request.urlopen(req, timeout=30) as response:
            return json.loads(response.read())
