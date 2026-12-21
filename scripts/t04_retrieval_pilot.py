"""Build bounded T04 pilot indexes and compare archived ReID on the same candidates."""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import ImageEnhance

from app.services.t04_retrieval import INDEX_VERSION, T04Models, index_path, load_pixels, media_path


def sample(rows, key, limit):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    randomizer = random.Random(20261119)
    for group in groups.values():
        randomizer.shuffle(group)
    return [group[i] for i in range(limit) for group in groups.values() if i < len(group)][:limit]


def save_index(root, kind, target, ids, vectors):
    dest = index_path(root, kind, target)
    dest.parent.mkdir(exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as file:
        np.savez(file, ids=np.asarray(ids), vectors=np.stack(vectors), version=INDEX_VERSION)
    tmp.replace(dest)


def timing(values):
    return {f"p{p}": round(float(np.percentile(values, p)), 2) for p in (50, 95)}


def index_photos(args, model, kind, target, rows, column):
    ids, out, times, probe = [], [], [], []
    for row in rows:
        path = media_path(args.data, row[column])
        if path is None:
            continue
        im = load_pixels(path)
        start = perf_counter()
        vector = model.embed(kind, im)
        elapsed = (perf_counter() - start) * 1000
        if vector is None:
            continue
        ids.append(row["id"])
        out.append(vector)
        if len(ids) > 1:
            times.append(elapsed)
        if kind == "mobileclip" and len(probe) < 12:
            q = model.embed(kind, ImageEnhance.Brightness(im).enhance(0.8))
            probe.append(q)
    if ids:
        save_index(args.root, kind, target, ids, out)
    result = {"indexed": len(ids), "selected": len(rows), "ms": timing(times) if times else {}}
    if probe:
        scores = np.stack(probe) @ np.stack(out).T
        result["brightness_self_top1"] = int((scores.argmax(axis=1) == np.arange(len(probe))).sum())
        result["brightness_self_top10"] = int(
            sum(i in r for i, r in enumerate(np.argsort(-scores, axis=1)[:, :10]))
        )
        result["brightness_queries"] = len(probe)
    print(kind, target, result, flush=True)
    return dict(zip(ids, out, strict=True)), result


def rank_metrics(vectors, all_ids, positives, camera, *, cross_camera):
    if not all_ids:
        return None
    all_vecs = np.stack([vectors[i] for i in all_ids])
    totals = Counter()
    per_query = []
    for key in all_ids:
        candidates = [
            (i, obj)
            for i, obj in enumerate(all_ids)
            if obj != key and (not cross_camera or camera[obj] != camera[key])
        ]
        known = positives.get(key, set()).intersection(obj for _, obj in candidates)
        if not known:
            continue
        scores = all_vecs @ vectors[key]
        ranked = [obj for _, obj in sorted(candidates, key=lambda item: -scores[item[0]])[:10]]
        ranks = [j for j, obj in enumerate(ranked, 1) if obj in known]
        totals["queries"] += 1
        totals["hit_at_1"] += int(1 in ranks)
        totals["hit_at_10"] += bool(ranks)
        totals["known_positive_hits_in_top10"] += len(ranks)
        per_query.append({"query": key, "top10": ranked, "known_positive_ranks": ranks})
    return {**dict(totals), "rankings": per_query}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("database", "data", "root", "calibration"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model = T04Models(args.root)
    calibration = json.loads(args.calibration.read_text())
    db = sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    feedback = db.execute(
        "select query_crop_id,candidate_crop_id,same_person from reid_match_feedback"
    ).fetchall()
    positives = defaultdict(set)
    priority = {}
    for q, c, yes in feedback:
        priority.update({q: None, c: None})
        if yes:
            positives[q].add(c)
            positives[c].add(q)
    calibration_positives = defaultdict(set)
    for edge in calibration["pairs"]:
        q, c = edge["crop_a"], edge["crop_b"]
        calibration_positives[q].add(c)
        calibration_positives[c].add(q)
    for q, matches in sorted(calibration_positives.items(), key=lambda item: -len(item[1])):
        if len(priority) >= 86:
            break
        priority[q] = None
        priority.update(dict.fromkeys(sorted(matches)[:5]))
    crops = {
        row["id"]: row
        for row in db.execute(
            "select id,image_id,crop_url,camera_id from person_crops where captured_at is not null"
        )
    }
    paired = [
        crops[key]
        for key in priority
        if key in crops and media_path(args.data, crops[key]["crop_url"])
    ]
    background = sample([r for k, r in crops.items() if k not in priority], "camera_id", 48)
    crop_rows = paired + background
    frames = db.execute(
        "select id,image_url,camera_id from images where source_type='stream_frame'"
    ).fetchall()
    frame_rows = sample(frames, "camera_id", 70)
    stats = {"device": model.device}
    for kind, target, rows, column in (
        ("mobileclip", "image", frame_rows, "image_url"),
        ("mobileclip", "person_crop", crop_rows, "crop_url"),
        ("reid", "person_crop", crop_rows, "crop_url"),
        ("face", "person_crop", crop_rows, "crop_url"),
    ):
        vectors, stats[f"{kind}-{target}"] = index_photos(args, model, kind, target, rows, column)
        if kind == "reid":
            reid = vectors
        if kind == "face":
            face = vectors
    camera = {i: row["camera_id"] for i, row in crops.items()}
    baseline = {}
    for i, vector in calibration["reid_vectors"].items():
        arr = np.asarray(vector, dtype="float32")
        if np.linalg.norm(arr) > 0:
            baseline[i] = arr / np.linalg.norm(arr)
    all_ids = [i for i in reid if i in baseline]
    same_ids = [i for i in reid if i in face]
    stats["common_reid_gallery"] = len(all_ids)
    stats["calibration_source"] = "历史人脸阈值生成的弱标签"
    for method, data in (("bpbreid", reid), ("archived_baseline", baseline)):
        stats[f"calibration_{method}"] = rank_metrics(
            data, all_ids, calibration_positives, camera, cross_camera=True
        )
        stats[f"human_feedback_{method}_common_gallery"] = rank_metrics(
            data, all_ids, positives, camera, cross_camera=False
        )
    stats["human_feedback_bpbreid_all"] = rank_metrics(
        reid, list(reid), positives, camera, cross_camera=False
    )
    for method, data in (("bpbreid", reid), ("t04_face", face)):
        stats[f"human_feedback_{method}_face_gallery"] = rank_metrics(
            data, same_ids, positives, camera, cross_camera=False
        )
    stats["examples"] = {}
    by_image = Counter(r["image_id"] for r in crops.values())
    for row in crop_rows:
        if by_image[row["image_id"]] == 1 and row["id"] in face and row["id"] in reid:
            stats["examples"]["person_image_id"] = row["image_id"]
            break
    if frame_rows:
        stats["examples"]["scene_image_id"] = frame_rows[0]["id"]
    plate_results = Counter()
    for row in frame_rows[:20]:
        path = media_path(args.data, row["image_url"])
        if path:
            found = model.plates(load_pixels(path))
            plate_results["frames"] += 1
            plate_results["candidate_boxes"] += len(found)
            plate_results["candidate_boxes_with_ctc_tokens"] += sum(
                bool(item["character_indices"]) for item in found
            )
    stats["plate_smoke"] = dict(plate_results)
    (args.root / "pilot" / "report.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2)
    )
    print("pilot indexes and report complete", flush=True)


if __name__ == "__main__":
    main()
