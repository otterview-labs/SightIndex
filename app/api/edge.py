from __future__ import annotations

import hashlib
import hmac
import os
from datetime import UTC
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

import numpy as np
from fastapi import APIRouter, Depends, Header, HTTPException, Request
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError

from app.api.deps import AppSettings, DBSession
from app.models.edge import EdgeEvent
from app.schemas.edge import EdgeEventRequest, EdgeSearchRequest
from app.services.edge import canonical, profiles


def authorize(settings: AppSettings, authorization: Annotated[str | None, Header()] = None):
    # Global middleware has already validated Basic auth when deployment credentials are set.
    if settings.app_basic_auth_username and settings.app_basic_auth_password:
        return
    expected = os.environ.get("SIGHTINDEX_EDGE_WRITE_TOKEN")
    if not expected:
        raise HTTPException(503, "边缘读写未启用；须配置部署认证或边缘访问令牌")
    value = authorization or ""
    if not value.startswith("Bearer "):
        raise HTTPException(401, "边缘访问认证失败；需要 Bearer 授权头")
    actual = value[len("Bearer ") :]
    if not hmac.compare_digest(actual.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(401, "边缘访问认证失败")


router = APIRouter(prefix="/edge", tags=["edge"], dependencies=[Depends(authorize)])


@router.get("/profiles")
def list_profiles():
    try:
        return {
            "items": [profile.model_dump() for profile in profiles()],
            "rk_status": "RK 模型转换、量化与吞吐尚待真实设备验证",
        }
    except (OSError, ValueError) as exc:
        raise HTTPException(503, "边缘设备配置不可用") from exc


def output(row):
    return {
        "id": str(row.id),
        "event_id": row.event_id,
        "device_id": row.device_id,
        "space_id": row.space_id,
        "evidence": row.evidence,
        "captured_at": row.captured_at,
        "received_at": row.received_at,
        "missing_evidence": [
            kind for kind in ("crop", "frame", "video") if kind not in row.evidence
        ],
    }


@router.post("/events")
def ingest(payload: EdgeEventRequest, db: DBSession):
    try:
        profile = next((row for row in profiles() if row.device_id == payload.device_id), None)
    except (OSError, ValueError) as exc:
        raise HTTPException(503, "边缘设备配置不可用") from exc
    if profile is None or not profile.enabled:
        raise HTTPException(409, "设备未配置或未启用")
    if (
        payload.model_version != profile.model_version
        or payload.preprocessing_version != profile.preprocessing_version
        or payload.camera_id != profile.camera_id
        or (payload.vector is not None and len(payload.vector) != profile.embedding_dim)
    ):
        raise HTTPException(409, "设备模型、预处理版本、机位或向量维度不匹配")
    if payload.vector is not None and (
        not np.isfinite(np.linalg.norm(payload.vector)) or np.linalg.norm(payload.vector) <= 0
    ):
        raise HTTPException(422, "向量范数必须为正")
    data = payload.model_dump(mode="json")
    # Include actual model identity, input shape and backend in the immutable compatibility space.
    data["profile"] = profile.model_dump(mode="json")
    fingerprint = canonical(data)
    stmt = select(EdgeEvent).where(
        EdgeEvent.space_id == payload.space_id,
        EdgeEvent.device_id == payload.device_id,
        EdgeEvent.event_id == payload.event_id,
    )
    current = db.scalar(stmt)
    if current is None:
        current = EdgeEvent(
            space_id=payload.space_id,
            device_id=payload.device_id,
            event_id=payload.event_id,
            model_version=payload.model_version,
            preprocessing_version=payload.preprocessing_version,
            fingerprint=fingerprint,
            payload=data,
            captured_at=payload.captured_at.astimezone(UTC),
        )
        try:
            with db.begin_nested():
                db.add(current)
                db.flush()
        except IntegrityError:
            current = db.scalar(stmt)
        db.commit()
    if current.fingerprint != fingerprint:
        raise HTTPException(409, "同一事件标识的内容不同；请使用新的事件标识")
    return output(current)


@router.get("/events/{event_id}")
def event(event_id: UUID, db: DBSession):
    row = db.get(EdgeEvent, event_id)
    if row is None:
        raise HTTPException(404, "边缘事件不存在")
    return {**output(row), "payload": row.payload}


@router.put("/events/{event_id}/evidence/{kind}")
async def evidence(
    event_id: UUID,
    kind: Literal["crop", "frame", "video"],
    request: Request,
    db: DBSession,
    settings: AppSettings,
    x_content_sha256: Annotated[str, Header()],
):
    row = db.get(EdgeEvent, event_id)
    if row is None:
        raise HTTPException(404, "请先上传边缘事件")
    content_type = request.headers.get("content-type", "").split(";")[0]
    if (kind == "video" and content_type != "video/mp4") or (
        kind != "video" and content_type not in {"image/jpeg", "image/png"}
    ):
        raise HTTPException(415, "证据格式仅支持 JPEG、PNG 或 MP4")
    limit = settings.upload_video_max_bytes if kind == "video" else settings.upload_image_max_bytes
    data = bytearray()
    async for chunk in request.stream():
        data.extend(chunk)
        if len(data) > limit:
            raise HTTPException(413, "证据超过上传大小限制")
    digest = hashlib.sha256(data).hexdigest()
    if digest != x_content_sha256:
        raise HTTPException(422, "证据校验和不一致")
    if kind != "video":
        from io import BytesIO

        from PIL import Image

        try:
            with Image.open(BytesIO(data)) as photo:
                if photo.width * photo.height > settings.upload_image_max_pixels:
                    raise HTTPException(413, "证据图片像素超过限制")
                photo.verify()
        except (OSError, ValueError) as exc:
            raise HTTPException(422, "证据不是有效图片") from exc
    elif not (len(data) >= 12 and data[4:8] == b"ftyp"):
        raise HTTPException(422, "证据不是有效 MP4 容器")
    existing = (row.evidence or {}).get(kind)
    if existing:
        if existing["sha256"] != digest:
            raise HTTPException(409, "该类证据已存在且内容不同")
        return output(row)
    suffix = ".mp4" if kind == "video" else (".png" if content_type == "image/png" else ".jpg")
    # The persisted name is assembled only from server-owned values. Keep paths compatible
    # with existing evidence while rejecting linked directories under the private root.
    prefix = {"crop": "crop-", "frame": "frame-", "video": "video-"}[kind]
    relative = Path("edge") / str(row.id) / (prefix + digest + suffix)
    root = settings.data_dir.parent / (settings.data_dir.name + "-edge-private")
    path = root / relative
    if root.is_symlink() or (root / "edge").is_symlink() or path.parent.is_symlink():
        raise HTTPException(503, "边缘证据存储目录不可用")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / (".tmp-" + os.urandom(16).hex())
    try:
        with temporary.open("xb") as output_file:
            output_file.write(data)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    # Compare-and-swap JSON also fences concurrent updates on SQLite (which has no row locks).
    for _ in range(4):
        db.expire_all()
        row = db.get(EdgeEvent, event_id)
        old = row.evidence or {}
        existing = old.get(kind)
        if existing and existing["sha256"] != digest:
            raise HTTPException(409, "该类证据已存在且内容不同")
        merged = {
            **old,
            kind: {
                "sha256": digest,
                "url": f"/api/edge/events/{row.id}/evidence/{kind}",
                "bytes": len(data),
                "content_type": content_type,
                "relative_path": relative.as_posix(),
            },
        }
        result = db.execute(
            update(EdgeEvent)
            .where(
                EdgeEvent.id == event_id,
                EdgeEvent.evidence == old,
            )
            .values(evidence=merged)
            .execution_options(synchronize_session=False)
        )
        if result.rowcount == 1:
            db.commit()
            db.refresh(row)
            return output(row)
        db.rollback()
    raise HTTPException(409, "证据正在被并发更新，请重试")


@router.get("/events/{event_id}/evidence/{kind}")
def get_evidence(
    event_id: UUID, kind: Literal["crop", "frame", "video"], db: DBSession, settings: AppSettings
):
    from fastapi.responses import FileResponse

    row = db.get(EdgeEvent, event_id)
    item = (row.evidence or {}).get(kind) if row else None
    if item is None:
        raise HTTPException(404, "边缘证据未上传")
    root = settings.data_dir.parent / (settings.data_dir.name + "-edge-private")
    directory = root / "edge" / str(row.id)
    path = root / item["relative_path"]
    if (
        root.is_symlink()
        or directory.parent.is_symlink()
        or directory.is_symlink()
        or path.parent != directory
        or path.is_symlink()
        or not path.is_file()
    ):
        raise HTTPException(404, "边缘证据文件缺失")
    return FileResponse(
        path, media_type=item["content_type"], headers={"X-Content-Type-Options": "nosniff"}
    )


@router.post("/search")
def search(payload: EdgeSearchRequest, db: DBSession):
    query = np.asarray(payload.vector)
    norm = np.linalg.norm(query)
    if not np.isfinite(norm) or norm <= 0:
        raise HTTPException(422, "向量范数必须为正")
    rows = db.scalars(
        select(EdgeEvent).where(
            EdgeEvent.space_id == payload.space_id,
            EdgeEvent.model_version == payload.model_version,
            EdgeEvent.preprocessing_version == payload.preprocessing_version,
        )
    )
    candidates = []
    signatures = set()
    for row in rows:
        data = row.payload
        if data["object_type"] != payload.object_type or data.get("vector") is None:
            continue
        if payload.camera_id and data.get("camera_id") != payload.camera_id:
            continue
        if payload.start_time and row.captured_at.replace(
            tzinfo=None
        ) < payload.start_time.astimezone(UTC).replace(tzinfo=None):
            continue
        if payload.end_time and row.captured_at.replace(tzinfo=None) > payload.end_time.astimezone(
            UTC
        ).replace(tzinfo=None):
            continue
        profile = data["profile"]
        signatures.add(
            (
                profile["model_sha256"],
                profile["preprocessing_version"],
                tuple(profile["input_size"]),
                profile["backend"],
            )
        )
        vector = np.asarray(data["vector"])
        if vector.shape != query.shape:
            raise HTTPException(409, "查询向量维度与所选空间不匹配")
        score = float(vector @ query / (np.linalg.norm(vector) * norm))
        candidates.append({**output(row), "score": score})
    if len(signatures) > 1:
        raise HTTPException(409, "空间包含不兼容的模型/输入/后端，请为不同配置使用独立版本")
    candidates.sort(key=lambda row: (-row["score"], row["id"]))
    return {"items": candidates[: payload.top_k], "identity_confirmed": False}
