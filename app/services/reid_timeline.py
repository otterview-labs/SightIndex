"""Manually linked appearances and their revision history, independent of identity enrollment."""

from __future__ import annotations

from uuid import UUID

from fastapi import HTTPException
from sqlalchemy import func, or_, select

from app.models.media import Image, PersonCrop, SingleCameraTrack, TrackMember
from app.models.reid import ReidAssociationReview
from app.services.index_identity import reid_index_fingerprint


def appearance(db, crop_id: UUID) -> tuple[str, PersonCrop]:
    crop = db.get(PersonCrop, crop_id)
    if crop is None:
        raise HTTPException(404, detail="抓拍不存在")
    track_id = db.scalar(select(TrackMember.track_id).where(TrackMember.crop_id == crop_id))
    return (f"t/{track_id}" if track_id else f"c/{crop_id}"), crop


def save_review(db, settings, query_id, candidate_id, state, note, evidence):
    source_key, source = appearance(db, query_id)
    candidate_key, candidate = appearance(db, candidate_id)
    if source_key == candidate_key:
        raise HTTPException(422, detail="这两张抓拍属于同一次出现")
    if (
        state == "confirmed"
        and source.identity_is_protected
        and candidate.identity_is_protected
        and source.person_id
        and candidate.person_id
        and source.person_id != candidate.person_id
    ):
        raise HTTPException(409, detail="两次出现已人工绑定到不同人员，请先核实人员库")
    left, right = sorted((source_key, candidate_key))
    row = ReidAssociationReview(
        left_key=left,
        right_key=right,
        query_crop_id=query_id,
        candidate_crop_id=candidate_id,
        evidence=evidence,
        state=state,
        note=note,
        model_version=reid_index_fingerprint(settings),
    )
    db.add(row)
    db.commit()
    return {
        "revision": row.id,
        "state": state,
        "query_crop_id": query_id,
        "candidate_crop_id": candidate_id,
    }


def _latest_edges(db, ids):
    row = ReidAssociationReview
    latest = (
        select(func.max(row.id))
        .where(or_(row.left_key.in_(ids), row.right_key.in_(ids)))
        .group_by(row.left_key, row.right_key)
    )
    return list(db.scalars(select(row).where(row.id.in_(latest)).order_by(row.id)))


def timeline(db, settings, crop_id: UUID):
    start, _ = appearance(db, crop_id)
    seen = {start}
    frontier = {start}
    direct = []
    truncated = False
    while frontier:
        following = set()
        for edge in _latest_edges(db, frontier):
            if start in {edge.left_key, edge.right_key} and start in frontier:
                other = edge.left_key if edge.right_key == start else edge.right_key
                direct.append({"appearance_key": other, "state": edge.state, "revision": edge.id})
            if edge.state == "confirmed":
                following.update((edge.left_key, edge.right_key))
        following -= seen
        remaining = 500 - len(seen)
        if len(following) > remaining:
            seen.update(sorted(following)[:remaining])
            truncated = True
            break
        seen.update(following)
        frontier = following
    track_ids = [UUID(key[2:]) for key in seen if key.startswith("t/")]
    crop_ids = [UUID(key[2:]) for key in seen if key.startswith("c/")]
    rows = db.execute(
        select(PersonCrop, Image, SingleCameraTrack)
        .join(Image, Image.id == PersonCrop.image_id)
        .outerjoin(TrackMember, TrackMember.crop_id == PersonCrop.id)
        .outerjoin(SingleCameraTrack, SingleCameraTrack.id == TrackMember.track_id)
        .where(or_(PersonCrop.id.in_(crop_ids), SingleCameraTrack.id.in_(track_ids)))
        .order_by(TrackMember.received_at, PersonCrop.id)
    )
    # Prefer the best remaining sample, falling back to the earliest surviving member.
    representatives = {}
    for crop, frame, track in rows:
        key = f"t/{track.id}" if track else f"c/{crop.id}"
        if key not in representatives or (track and crop.id == track.best_crop_id):
            representatives[key] = crop, frame, track
    items = []
    for key, (crop, frame, track) in representatives.items():
        at = (track.first_seen if track else None) or crop.captured_at or frame.captured_at
        last = (track.last_seen if track else None) or at
        items.append(
            {
                "crop_id": crop.id,
                "camera_id": crop.camera_id or frame.camera_id,
                "crop_url": crop.crop_url,
                "first_seen": at,
                "last_seen": last,
                "source": key == start,
                "track_id": track.id if track else None,
            }
        )
    items.sort(
        key=lambda p: (
            p["first_seen"] is None,
            p["first_seen"].isoformat() if p["first_seen"] else "",
            p["crop_id"],
        )
    )
    for before, after in zip(items, items[1:], strict=False):
        key = str(before["camera_id"]) + ">" + str(after["camera_id"])
        minimum = settings.reid_route_min_seconds.get(key)
        if minimum is not None and before["last_seen"] and after["first_seen"]:
            elapsed = (after["first_seen"] - before["last_seen"]).total_seconds()
            after["travel_warning"] = minimum > 0 and elapsed < minimum
    return {"items": items, "direct_reviews": direct, "truncated": truncated}
