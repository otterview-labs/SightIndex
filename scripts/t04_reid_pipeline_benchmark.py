"""Replay the recorded SightIndex gallery with FocusAI-inspired person recognition inputs."""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from app.services.crop_quality import measure_person_roi
from app.services.t04_retrieval import T04Models, load_pixels, media_path


def box_xyxy(box):
    x, y, w, h = (float(box[k]) for k in ("x", "y", "width", "height"))
    return x, y, x + w, y + h


def pixels_for_row(data, row, box):
    path = media_path(data, row["image_url"])
    if path is None:
        raise LookupError("original frame missing")
    frame = load_pixels(path)
    if ("frame_width" in box and frame.width != box["frame_width"]) or (
        "frame_height" in box and frame.height != box["frame_height"]
    ):
        raise ValueError("bounding box and original frame have different dimensions")
    x0, y0, x1, y1 = box_xyxy(box)
    rect = (
        max(0, math.floor(x0)),
        max(0, math.floor(y0)),
        min(frame.width, math.ceil(x1)),
        min(frame.height, math.ceil(y1)),
    )
    if rect[0] >= rect[2] or rect[1] >= rect[3]:
        raise ValueError("empty person box")
    return frame.crop(rect)


def eligible_for_body(width, height, confidence, face_detected):
    ratio = 1.1 if face_detected else 1.33333337
    return (
        width >= 64
        and height >= 100
        and height >= ratio * width
        and (face_detected or confidence >= 0.9)
    )


def eval_hits(scores, eligible, positives, cameras=None, negatives=None):
    stats = Counter(
        queries=0,
        query_eligible=0,
        positive_eligible=0,
        hit_at_1=0,
        hit_at_10=0,
        positives_at_10=0,
    )
    for q, known in positives.items():
        candidates = np.arange(len(scores))
        candidates = candidates[candidates != q]
        if cameras is not None:
            candidates = candidates[cameras[candidates] != cameras[q]]
        known = known.intersection(candidates)
        if not known:
            continue
        stats["queries"] += 1
        if not eligible[q]:
            continue
        stats["query_eligible"] += 1
        candidates = candidates[eligible[candidates]]
        stats["positive_eligible"] += bool(known.intersection(candidates))
        ranked = candidates[np.argsort(-scores[q, candidates], kind="stable")[:10]]
        stats["hit_at_1"] += bool(len(ranked)) and ranked[0] in known
        hits = known.intersection(ranked)
        stats["hit_at_10"] += bool(hits)
        stats["positives_at_10"] += len(hits)
        if negatives is not None:
            stats["known_negative_pairs_in_top10"] += len(
                negatives.get(q, set()).intersection(ranked)
            )
    return dict(stats)


def track_replay(records, ids, data):
    # Inferred motion assignment for short time gaps. Original velocity, static/moving flags
    # and per-frame detections were not recorded, so the 12.5 s static expiry is not used.
    frames = defaultdict(lambda: defaultdict(list))
    for row in records:
        if row["camera_id"] and row["captured_at"]:
            timestamp = datetime.fromisoformat(row["captured_at"])
            frames[row["camera_id"]][timestamp].append(row)
    brief_gaps, frozen_pairs, gallery_adjacent = 0, 0, 0
    pairs = []
    quality_pairs = []
    for camera in frames.values():
        timestamps = sorted(camera)
        for before, after in zip(timestamps[:-1], timestamps[1:], strict=True):
            if (after - before).total_seconds() > 1.5:
                continue
            brief_gaps += 1
            earlier, later = camera[before], camera[after]
            first = np.array([box_xyxy(json.loads(row["bbox"])) for row in earlier])
            second = np.array([box_xyxy(json.loads(row["bbox"])) for row in later])
            overlap = np.maximum(
                0,
                np.minimum(first[:, None, 2:], second[:, 2:])
                - np.maximum(first[:, None, :2], second[:, :2]),
            ).prod(axis=2)
            sizes_a = (first[:, 2:] - first[:, :2]).prod(axis=1)
            sizes_b = (second[:, 2:] - second[:, :2]).prod(axis=1)
            union = sizes_a[:, None] + sizes_b - overlap
            with np.errstate(divide="ignore", invalid="ignore"):
                iou = np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0)
            ii, jj = linear_sum_assignment(np.where(iou >= 0.3, 1 - iou, 100.0))
            for i, j in zip(ii, jj, strict=True):
                if iou[i, j] >= 0.3:
                    a, b = earlier[i], later[j]
                    pairs.append((a, b))
                    frozen_pairs += a["id"] in ids and b["id"] in ids
                    gallery_adjacent += a["id"] in ids or b["id"] in ids

    for pair in pairs:
        measured = []
        for row in pair:
            try:
                pixels = pixels_for_row(data, row, json.loads(row["bbox"]))
            except (LookupError, OSError, ValueError):
                break
            rect = {"x": 0, "y": 0, "width": pixels.width, "height": pixels.height}
            quality = measure_person_roi(np.asarray(pixels)[..., ::-1], rect)
            if quality is None:
                break
            measured.append(quality.score)
        if len(measured) == 2:
            quality_pairs.append(measured)

    return {
        "short_frame_gaps": brief_gaps,
        "matched_crop_pairs": len(pairs),
        "matched_pairs_with_quality": len(quality_pairs),
        "later_crop_selected_by_quality": sum(second > first for first, second in quality_pairs),
        "pairs_with_at_least_one_crop_in_evaluation_gallery": gallery_adjacent,
        "pairs_with_both_crops_in_evaluation_gallery": frozen_pairs,
    }


def percentile_ms(times):
    return {f"p{p}": round(float(np.percentile(times, p)) * 1000, 2) for p in (50, 95)}


def main():
    args = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "data", "database", "calibration"):
        args.add_argument("--" + name, type=Path, required=True)
    args = args.parse_args()
    torch.set_num_threads(4)
    with np.load(args.root / "pilot/reid-person_crop.npz", allow_pickle=False) as data:
        ids = data["ids"].tolist()
        old = data["vectors"]
    positions = {key: i for i, key in enumerate(ids)}
    with sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        all_rows = db.execute(
            "select c.id,c.camera_id,c.captured_at,c.bbox,i.image_url from person_crops c "
            "join images i on i.id=c.image_id where c.captured_at is not null"
        ).fetchall()
        feedback = db.execute(
            "select query_crop_id,candidate_crop_id,same_person from reid_match_feedback"
        ).fetchall()
    positives, negatives, weak = defaultdict(set), defaultdict(set), defaultdict(set)
    for pairs, target in (
        (((a, b) for a, b, same in feedback if same), positives),
        (((a, b) for a, b, same in feedback if not same), negatives),
        (
            ((r["crop_a"], r["crop_b"]) for r in json.loads(args.calibration.read_text())["pairs"]),
            weak,
        ),
    ):
        for a, b in pairs:
            if a in positions and b in positions:
                target[positions[a]].add(positions[b])
                target[positions[b]].add(positions[a])
    rows = {row["id"]: row for row in all_rows}
    camera = np.array([rows[key]["camera_id"] or "" for key in ids])
    models = T04Models(args.root)
    raw_bodies, raw_faces, gate, recrop_times, face_times = [], [], [], [], []
    for key in ids:
        row = rows[key]
        box = json.loads(row["bbox"])
        t = perf_counter()
        pixels = pixels_for_row(args.data, row, box)
        body = models.embed("reid", pixels)
        recrop_times.append(perf_counter() - t)
        raw_bodies.append(body)
        t = perf_counter()
        face = models.face_crop(pixels)
        face_vec = None
        if face is not None:
            face_vec = models.run("face", face, (112, 112))[0].reshape(-1)
            norm = np.linalg.norm(face_vec)
            face_vec = face_vec / norm if np.isfinite(norm) and norm > 0 else None
        face_times.append(perf_counter() - t)
        raw_faces.append(face_vec)
        gate.append(
            eligible_for_body(pixels.width, pixels.height, box["confidence"], face is not None)
        )
    old_scores = old @ old.T
    raw = np.stack(raw_bodies)
    body_scores = raw @ raw.T
    face_mask = np.array([face is not None for face in raw_faces])
    faces = np.stack([v if v is not None else np.zeros(512) for v in raw_faces])
    face_pair = face_mask[:, None] & face_mask[None, :]
    # Weight picked before seeing outcomes. Missing faces leave the body score intact.
    fused = np.where(face_pair, 0.7 * body_scores + 0.3 * (faces @ faces.T), body_scores)
    all_eligible = np.ones(len(ids), dtype=bool)
    gate = np.asarray(gate)
    experiments = (
        ("sightindex_display_crop_baseline", old_scores, all_eligible),
        ("original_person_box", body_scores, all_eligible),
        ("display_and_original_person_box", (old_scores + body_scores) / 2, all_eligible),
        ("focusai_quality_gate_approx", body_scores, gate),
        ("body_with_optional_face", fused, all_eligible),
    )
    report = {
        "gallery": len(ids),
        "device": models.device,
        "human_confirmed": {
            name: eval_hits(scores, mask, positives, negatives=negatives)
            for name, scores, mask in experiments
        },
        "weak_cross_camera": {
            name: eval_hits(scores, mask, weak, camera) for name, scores, mask in experiments
        },
        "quality_gate": {
            "face_detected_with_24px_gate": int(face_mask.sum()),
            "body_eligible": int(gate.sum()),
            "query_face_count": int(face_mask[list(positives)].sum()),
            "fused_query_pairs_with_face": int(face_pair[list(positives)].sum())
            - int(face_mask[list(positives)].sum()),
        },
        "track_proxy": track_replay(all_rows, set(ids), args.data),
        "timing_ms": {
            "original_frame_crop_and_body_encode": percentile_ms(recrop_times[3:]),
            "face_branch_added": percentile_ms(face_times[3:]),
        },
    }
    prev = report["human_confirmed"]["sightindex_display_crop_baseline"]
    assert prev["queries"] == 13 and prev["hit_at_10"] == 8 and prev["hit_at_1"] == 2, prev
    (args.root / "pilot/reid-focusai-pipeline.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
