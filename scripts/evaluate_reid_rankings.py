#!/usr/bin/env python3
"""Evaluate saved API rankings against visit-separated manual truth, entirely offline.

No application imports, models, media, databases or network calls. The report preserves
camera IDs but omits crop IDs, visit IDs and free text; keep input annotations private.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import stat
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

MAX_BYTES = 32 * 1024 * 1024


def read_json(path: Path) -> dict:
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ValueError("input_not_regular")
        raw = handle.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("input_too_large")
    result = json.loads(
        raw, parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite_json"))
    )
    if not isinstance(result, dict):
        raise ValueError("expected_json_object")
    return result


def write_report(path: Path, report: dict) -> None:
    # Match the existing walkthrough tool: exclusive creation, private permissions, no links.
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "w") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        return None
    return float(value) if math.isfinite(value) and value >= 0 else None


def percentiles(values: list[float]) -> dict:
    values = sorted(values)

    def percentile(q):
        if not values:
            return None
        position = (len(values) - 1) * q
        left, right = math.floor(position), math.ceil(position)
        return round(values[left] + (values[right] - values[left]) * (position - left), 6)

    return {"samples": len(values), "p50": percentile(0.5), "p95": percentile(0.95)}


def validate_labels(labels: dict, *, minimum_cameras: int = 3) -> tuple[dict, list]:
    if labels.get("truth_kind", "unspecified") not in {"manual", "synthetic", "unspecified"}:
        raise ValueError("invalid_truth_kind")
    if labels.get("schema_version") != 1:
        raise ValueError("unsupported_labels_version")
    crops, visits, queries = {}, {}, labels.get("queries")
    if not isinstance(labels.get("crops"), list) or not isinstance(queries, list):
        raise ValueError("missing_crops_or_queries")
    for crop in labels["crops"]:
        if (
            not isinstance(crop, dict)
            or any(
                not isinstance(crop.get(key), str) or not crop[key]
                for key in ("crop_id", "camera_id", "visit_id", "split")
            )
            or crop["split"] not in {"train", "test"}
        ):
            raise ValueError("invalid_crop_manifest")
        if crop["crop_id"] in crops:
            raise ValueError("duplicate_crop_manifest")
        if crop["visit_id"] in visits and visits[crop["visit_id"]] != crop["split"]:
            raise ValueError("visit_leaks_between_train_and_test")
        visits[crop["visit_id"]] = crop["split"]
        crops[crop["crop_id"]] = crop
    if len({crop["camera_id"] for crop in crops.values()}) < minimum_cameras:
        raise ValueError("insufficient_camera_count")
    seen = set()
    known_cameras = {crop["camera_id"] for crop in crops.values()}
    for query in queries:
        if not isinstance(query, dict) or query.get("query_crop_id") not in crops:
            raise ValueError("query_missing_from_manifest")
        query_id = query["query_crop_id"]
        if query_id in seen:
            raise ValueError("duplicate_query_annotation")
        seen.add(query_id)
        source = crops[query_id]
        if not isinstance(query.get("targets"), list) or not query["targets"]:
            raise ValueError("missing_camera_targets")
        cameras = set()
        for target in query["targets"]:
            if not isinstance(target, dict) or not isinstance(target.get("camera_id"), str):
                raise ValueError("invalid_target_camera")
            camera = target["camera_id"]
            if camera not in known_cameras:
                raise ValueError("target_camera_missing_from_manifest")
            if camera == source["camera_id"] or camera in cameras:
                raise ValueError("duplicate_or_same_camera_target")
            cameras.add(camera)
            if type(target.get("present")) is not bool:
                raise ValueError("presence_must_be_explicit")
            positives, negatives = (
                target.get("positive_crop_ids", []),
                target.get("negative_crop_ids", []),
            )
            if not isinstance(positives, list) or not isinstance(negatives, list):
                raise ValueError("invalid_verdict_lists")
            if set(positives) & set(negatives) or bool(positives) != target["present"]:
                raise ValueError("contradictory_or_missing_positive_truth")
            if not target["present"] and target.get("absence_reviewed") is not True:
                raise ValueError("no_target_requires_explicit_gallery_review")
            for candidate in positives + negatives:
                if candidate not in crops or crops[candidate]["camera_id"] != camera:
                    raise ValueError("candidate_missing_or_wrong_camera")
                if crops[candidate]["split"] != source["split"]:
                    raise ValueError("candidate_leaks_between_train_and_test")
    return crops, queries


def readiness_summary(rows: list) -> dict:
    known, unknown, invalid = [], 0, 0
    by_camera = defaultdict(list)
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("invalid_readiness_record")
        values = row.get("received_at"), row.get("first_searchable_at")
        if not all(isinstance(value, str) for value in values):
            unknown += 1
            continue
        try:
            start, end = [datetime.fromisoformat(value.replace("Z", "+00:00")) for value in values]
            if start.tzinfo is None or end.tzinfo is None:
                raise ValueError("timestamps_need_offsets")
            delay = (end - start).total_seconds()
            if not math.isfinite(delay) or delay < 0:
                raise ValueError("invalid_delay")
        except (ValueError, TypeError):
            invalid += 1
            continue
        known.append(delay)
        by_camera[str(row.get("camera_id", "unknown"))].append(delay)
    return {
        "seconds": percentiles(known),
        "unknown": unknown,
        "invalid": invalid,
        "status": "measured" if known else "unknown",
        "by_camera": {camera: percentiles(values) for camera, values in sorted(by_camera.items())},
    }


def summarize_load(logs: list[dict]) -> list[dict]:
    result = []
    for log in logs:
        if log.get("synthetic") is not True or not isinstance(log.get("streams"), list):
            raise ValueError("load_log_must_explicitly_be_synthetic")
        streams = []
        for stream in log["streams"]:
            samples = stream.get("samples", [])
            if not isinstance(samples, list):
                raise ValueError("invalid_load_samples")
            timing = {
                stage: percentiles(
                    [
                        value
                        for sample in samples
                        if (value := _number(sample.get(stage))) is not None
                    ]
                )
                for stage in ("capture_ms", "detection_ms", "ingest_ms", "query_seconds")
            }
            streams.append(
                {
                    "camera_id": stream.get("camera_id"),
                    "samples": len(samples),
                    "faults": sum(bool(sample.get("error")) for sample in samples),
                    "timings": timing,
                }
            )
        result.append(
            {
                "synthetic": True,
                "stream_count": len(streams),
                "three_streams_recorded": len(streams) == 3,
                "streams": streams,
                "production_capacity_evaluated": False,
            }
        )
    return result


def evaluate(
    labels: dict,
    replays: list[dict],
    *,
    endpoint: str = "similar",
    minimum_cameras: int = 3,
    association_min_score: float | None = None,
    load_logs: list[dict] | None = None,
) -> dict:
    if association_min_score is not None and not math.isfinite(association_min_score):
        raise ValueError("association_threshold_must_be_finite")
    crops, queries = validate_labels(labels, minimum_cameras=minimum_cameras)
    by_id = {query["query_crop_id"]: query for query in queries}
    buckets: dict[tuple, dict] = {}
    seen = set()
    readiness, unlabelled = [], 0
    replayed_by_run: dict[str, set] = defaultdict(set)
    for replay in replays:
        run = replay.get("label")
        if not isinstance(run, str) or not run or not isinstance(replay.get("queries"), list):
            raise ValueError("invalid_replay_report")
        readiness.extend(replay.get("readiness", []))
        for response in replay["queries"]:
            if response.get("endpoint") != endpoint:
                continue
            query_id = response.get("query_crop_id")
            query = by_id.get(query_id)
            if query is None:
                unlabelled += 1
                continue
            source = crops[query_id]
            replayed_by_run[run].add(query_id)
            items = response.get("items", [])
            if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
                raise ValueError("invalid_replay_items")
            for target in query["targets"]:
                key = (run, source["split"], source["camera_id"], target["camera_id"])
                bucket = buckets.setdefault(
                    key,
                    {
                        "independent_queries": 0,
                        "positive_queries": 0,
                        "no_target_queries": 0,
                        "hit_at_1": 0,
                        "hit_at_10": 0,
                        "rank1_mismatches": 0,
                        "rank1_unjudged": 0,
                        "no_reliable_candidate": 0,
                        "no_target_returned_candidates": 0,
                        "no_target_false_associations": 0,
                        "no_target_association_unknown": 0,
                        "retrieval_errors": 0,
                        "repeated_visit_requests": 0,
                        "possibly_truncated": 0,
                        "latencies": [],
                    },
                )
                elapsed = _number(response.get("elapsed_seconds"))
                if elapsed is not None:
                    bucket["latencies"].append(elapsed)
                # First annotated response for an arrival is the accuracy observation.
                # Repeated crops/requests only contribute timing, never a best-of-N hit.
                independent = (*key, source["visit_id"])
                if independent in seen:
                    bucket["repeated_visit_requests"] += 1
                    continue
                seen.add(independent)
                bucket["independent_queries"] += 1
                present = target["present"]
                bucket["positive_queries" if present else "no_target_queries"] += 1
                if response.get("error"):
                    bucket["retrieval_errors"] += 1
                    continue  # failures are not successful no-target abstentions
                coverage = response.get("candidate_coverage") or {}
                bucket["possibly_truncated"] += int(coverage.get("possibly_truncated") is True)
                ranked, ids_seen = [], set()
                for item in items:
                    candidate_id = item.get("crop_id")
                    camera = item.get("camera_id") or crops.get(candidate_id, {}).get("camera_id")
                    if camera == target["camera_id"] and candidate_id not in ids_seen:
                        if not isinstance(candidate_id, str):
                            continue
                        ranked.append(item)
                        ids_seen.add(candidate_id)
                positive, negative = (
                    set(target.get("positive_crop_ids", [])),
                    set(target.get("negative_crop_ids", [])),
                )
                ranked_ids = [item["crop_id"] for item in ranked]
                if present:
                    bucket["hit_at_1"] += int(bool(ranked_ids) and ranked_ids[0] in positive)
                    bucket["hit_at_10"] += int(bool(set(ranked_ids[:10]) & positive))
                    if ranked_ids and ranked_ids[0] not in positive:
                        bucket[
                            "rank1_mismatches" if ranked_ids[0] in negative else "rank1_unjudged"
                        ] += 1
                accepted, unknown = False, False
                for item in ranked:
                    if association_min_score is None:
                        evidence = item.get("evidence_level")
                        accepted |= evidence == "reliable"
                        unknown |= evidence is None
                    else:
                        raw = item.get("fusion_score", item.get("score"))
                        if (
                            isinstance(raw, bool)
                            or not isinstance(raw, (int, float))
                            or not math.isfinite(raw)
                        ):
                            unknown = True
                        else:
                            accepted |= raw >= association_min_score
                bucket["no_reliable_candidate"] += int(not accepted and not unknown)
                if not present:
                    bucket["no_target_returned_candidates"] += int(bool(ranked))
                    bucket["no_target_false_associations"] += int(accepted)
                    bucket["no_target_association_unknown"] += int(unknown and not accepted)
    rows = []
    for key, bucket in sorted(buckets.items()):
        latency = bucket.pop("latencies")
        positives = bucket["positive_queries"]
        rows.append(
            {
                "run": key[0],
                "split": key[1],
                "source_camera_id": key[2],
                "target_camera_id": key[3],
                **bucket,
                "recall_at_1": bucket["hit_at_1"] / positives if positives else None,
                "recall_at_10": bucket["hit_at_10"] / positives if positives else None,
                "query_seconds": percentiles(latency),
            }
        )
    return {
        "schema_version": 1,
        "accuracy_evaluated": bool(rows) and labels.get("truth_kind") == "manual",
        "ranking_metrics_calculated": bool(rows),
        "truth_kind": labels.get("truth_kind", "unspecified"),
        "annotation_review": {
            "reviewer_count": len(
                {
                    query["reviewed_by"]
                    for query in queries
                    if isinstance(query.get("reviewed_by"), str) and query["reviewed_by"]
                }
            ),
            "unattributed_queries": sum(not query.get("reviewed_by") for query in queries),
        },
        "endpoint": endpoint,
        "association_policy": "api_reliable"
        if association_min_score is None
        else "explicit_score_threshold",
        "association_min_score": association_min_score,
        "independence_unit": "run/split/source_visit/target_camera",
        "duplicate_policy": "first_response_for_visit; all_requests_for_latency",
        "annotation_coverage": [
            {
                "run": run,
                "annotated_queries": len(by_id),
                "replayed_queries": len(ids),
                "unreplayed_annotated_queries": len(set(by_id) - ids),
            }
            for run, ids in sorted(replayed_by_run.items())
        ],
        "unlabelled_requests": unlabelled,
        "camera_pairs": rows,
        "new_crop_searchable_delay": readiness_summary(readiness),
        "synthetic_load": summarize_load(load_logs or []),
        "limitations": [
            "Manual gallery absence must cover the target camera gallery.",
            "Unknown candidates are unjudged, never silently labelled negative.",
            "No automatic threshold tuning; train/test are reported separately.",
            "Saved reports do not establish real-world accuracy or hardware capacity.",
        ],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--replay", required=True, action="append", type=Path)
    parser.add_argument("--load-log", action="append", type=Path, default=[])
    parser.add_argument("--endpoint", choices=("similar", "links"), default="similar")
    parser.add_argument("--association-min-score", type=float)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        labels = read_json(args.labels)
        replays = [read_json(path) for path in args.replay]
        report = evaluate(
            labels,
            replays,
            endpoint=args.endpoint,
            association_min_score=args.association_min_score,
            load_logs=[read_json(path) for path in args.load_log],
        )

        def digest(value):
            encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
            return hashlib.sha256(encoded.encode()).hexdigest()

        report["input_sha256"] = {
            "basis": "canonical_json",
            "labels": digest(labels),
            "replays": [digest(replay) for replay in replays],
        }
        write_report(args.output, report)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(
            2, f"Evaluation failed: {type(exc).__name__}; check input schema and output path.\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
