"""Replay the 5090 pilot gallery with BPBreID recall and SapiensID reranking."""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from app.services.t04_retrieval import INDEX_VERSION, T04Models, load_pixels, media_path
from deploy.agx.reid_service import server

POOL_SIZES = (10, 15, 20, 25, 30, 40, 50, 75, 100)
TOP_K = 10


def summary_ms(seconds):
    return {f"p{p}": round(float(np.percentile(seconds, p)) * 1000, 3) for p in (50, 95)}


def rank(vectors, query, eligible, limit):
    scores = vectors[eligible] @ query
    return eligible[np.argsort(-scores, kind="stable")[:limit]]


def evaluate(bp_gallery, sapiens_gallery, positives, camera_ids, pools, *, cross_camera=False):
    metrics = defaultdict(lambda: defaultdict(int))
    rank_times = defaultdict(list)
    candidates_by_query = {}
    for q, confirmed in positives.items():
        eligible = np.arange(len(bp_gallery))
        eligible = eligible[eligible != q]
        if cross_camera:
            eligible = eligible[camera_ids[eligible] != camera_ids[q]]
        known = confirmed.intersection(eligible)
        if not known:
            continue

        started = perf_counter()
        baseline = rank(sapiens_gallery, sapiens_gallery[q], eligible, TOP_K)
        rank_times["sapiensid"].append(perf_counter() - started)
        started = perf_counter()
        bp_ranked = rank(bp_gallery, bp_gallery[q], eligible, len(eligible))
        bp_elapsed = perf_counter() - started
        candidates_by_query[q] = bp_ranked

        def add(name, ranked, pool, known, baseline):
            correct = known.intersection(ranked)
            row = metrics[name]
            row["queries"] += 1
            row["hit_at_1"] += int(ranked[0] in known)
            row["hit_at_10"] += bool(correct)
            row["known_positives_at_10"] += len(correct)
            row["candidate_hit"] += bool(known.intersection(pool))
            row["changed_top10"] += int(not np.array_equal(ranked, baseline))
            row["same_set_top10"] += int(set(ranked) == set(baseline))

        add("sapiensid", baseline, eligible, known, baseline)
        add("bpbreid", bp_ranked[:TOP_K], bp_ranked[:TOP_K], known, baseline)
        for size in pools:
            pool = bp_ranked[:size]
            started = perf_counter()
            # Use SapiensID cosine only, and preserve full-gallery tie ordering.
            ranked = rank(sapiens_gallery, sapiens_gallery[q], np.sort(pool), TOP_K)
            rank_times[str(size)].append(bp_elapsed + perf_counter() - started)
            add(str(size), ranked, pool, known, baseline)
    return (
        {name: dict(row) for name, row in metrics.items()},
        candidates_by_query,
        {name: summary_ms(elapsed) for name, elapsed in rank_times.items()},
    )


def sapiens_vectors(images):
    raw, identity = server._embed(images)
    vectors = np.asarray(raw, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(~np.isfinite(norms)) or np.any(norms <= 0):
        raise ValueError("SapiensID returned an invalid vector")
    return vectors / norms, identity


def measure_cached(paths, positions, bp, sapiens, models, budget, repeat):
    timings = defaultdict(list)
    effective = min(budget, len(paths) - 1)
    for run in range(repeat):
        for i, query in enumerate(positions):
            eligible = np.delete(np.arange(len(paths)), query)
            order = ("sapiensid", "cascade") if (run + i) % 2 == 0 else ("cascade", "sapiensid")
            for strategy in order:
                t = perf_counter()
                image = load_pixels(paths[query])
                pool = eligible
                if strategy == "cascade":
                    quick = models.embed("reid", image)
                    pool = np.sort(rank(bp, quick, eligible, effective))
                vectors, _ = sapiens_vectors([image])
                rank(sapiens, vectors[0], pool, TOP_K)
                timings[strategy].append(perf_counter() - t)
    return {name: {"samples": len(times), **summary_ms(times)} for name, times in timings.items()}


def measure_uncached(paths, bp, models, queries, budget):
    strategies = {"sapiensid": None, "cascade": budget, "cascade_30": 30}
    timings = defaultdict(list)
    for i, query in enumerate(queries):
        eligible = np.delete(np.arange(len(paths)), query)
        order = tuple(strategies)
        for strategy in order[i:] + order[:i]:
            t = perf_counter()
            image = load_pixels(paths[query])
            pool = eligible
            if (limit := strategies[strategy]) is not None:
                pool = np.sort(rank(bp, models.embed("reid", image), eligible, limit))
            query_vectors, _ = sapiens_vectors([image])
            scores = []
            for offset in range(0, len(pool), 8):
                chunk = pool[offset : offset + 8]
                vectors, _ = sapiens_vectors([load_pixels(paths[p]) for p in chunk])
                scores.extend((vectors @ query_vectors[0]).tolist())
            np.argsort(-np.asarray(scores), kind="stable")[:TOP_K]
            timings[strategy].append(perf_counter() - t)
    return {name: {"samples": len(times), **summary_ms(times)} for name, times in timings.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "data", "database", "calibration"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(4)
    path = args.root / "pilot" / "reid-person_crop.npz"
    with np.load(path, allow_pickle=False) as gallery:
        assert gallery["version"].item() == INDEX_VERSION
        ids = gallery["ids"].tolist()
        bp_gallery = gallery["vectors"]

    with sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        crops = dict(
            (i, (url, camera))
            for i, url, camera in db.execute("select id,crop_url,camera_id from person_crops")
        )
        feedback = db.execute(
            "select query_crop_id,candidate_crop_id from reid_match_feedback where same_person=1"
        ).fetchall()
    positions = {key: i for i, key in enumerate(ids)}
    positives = defaultdict(set)
    for a, b in feedback:
        if a in positions and b in positions:
            positives[positions[a]].add(positions[b])
            positives[positions[b]].add(positions[a])
    calibration = json.loads(args.calibration.read_text())
    weak_positives = defaultdict(set)
    for pair in calibration["pairs"]:
        a, b = pair["crop_a"], pair["crop_b"]
        if a in positions and b in positions:
            weak_positives[positions[a]].add(positions[b])
            weak_positives[positions[b]].add(positions[a])
    paths = [media_path(args.data, crops[key][0]) for key in ids]
    if any(path is None for path in paths):
        raise ValueError("The original pilot gallery has missing images")
    cameras = np.asarray([crops[key][1] or "" for key in ids])
    models = T04Models(args.root)
    print(f"Frozen gallery: {len(ids)} crops. Confirmed queries: {len(positives)}", flush=True)
    server._load_runtime()
    t = perf_counter()
    sapiens_gallery = []
    for crop_path in paths:
        vector, identity = sapiens_vectors([load_pixels(crop_path)])
        sapiens_gallery.append(vector[0])
    gallery_build_ms = (perf_counter() - t) * 1000
    sapiens_gallery = np.stack(sapiens_gallery)
    assert len(bp_gallery) == len(sapiens_gallery) == 135
    pool_range = range(TOP_K, len(ids))
    metrics, queries, rank_only = evaluate(
        bp_gallery, sapiens_gallery, positives, cameras, pool_range
    )
    budget = next(
        n for n in pool_range if metrics[str(n)]["hit_at_10"] == metrics["sapiensid"]["hit_at_10"]
    )
    reported_pools = {
        "sapiensid",
        "bpbreid",
        *(str(n) for n in POOL_SIZES),
        str(budget - 1),
        str(budget),
        str(len(ids) - 1),
    }
    metrics = {name: row for name, row in metrics.items() if name in reported_pools}
    rank_only = {name: row for name, row in rank_only.items() if name in reported_pools}
    weak, _, _ = evaluate(
        bp_gallery,
        sapiens_gallery,
        weak_positives,
        cameras,
        (*POOL_SIZES, budget),
        cross_camera=True,
    )
    original = json.loads((args.root / "pilot" / "online-baseline.json").read_text())
    for model in ("sapiensid", "bpbreid"):
        for key in ("queries", "hit_at_1", "hit_at_10"):
            assert metrics[model][key] == original[model][key], (model, key, metrics[model])
    print("Confirmed query results:", metrics, flush=True)
    print("Weak cross-camera results:", weak, flush=True)
    for _ in range(4):
        models.embed("reid", load_pixels(paths[next(iter(queries))]))
    warm = measure_cached(
        paths, list(queries), bp_gallery, sapiens_gallery, models, budget, args.repeat
    )
    print("Cached latency:", warm, "best pool:", budget, flush=True)
    uncached = measure_uncached(paths, bp_gallery, models, list(queries)[::5], budget)
    print("Uncached latency:", uncached, flush=True)
    report = {
        "gallery": len(ids),
        "device": models.device,
        "sapiensid_identity": identity,
        "sapiensid_gallery_build_ms": round(gallery_build_ms, 2),
        "human_confirmed": metrics,
        "weak_cross_camera": weak,
        "smallest_pool_preserving_human_hit_at_10": budget,
        "cached_query_ms": warm,
        "cached_rank_only_ms": rank_only,
        "uncached_query_ms": uncached,
    }
    dest = args.root / "pilot" / "reid-cascade-benchmark.json"
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Report saved: {dest}", flush=True)


if __name__ == "__main__":
    main()
