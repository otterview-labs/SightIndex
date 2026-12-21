"""Offline ranking metrics use explicit truth and independent visits, never score-derived labels."""

import copy
import json
import os

import pytest

from scripts.evaluate_reid_rankings import evaluate, main, read_json, write_report


def labels():
    return {
        "schema_version": 1,
        "truth_kind": "synthetic",
        "crops": [
            {"crop_id": crop, "camera_id": camera, "visit_id": visit, "split": "test"}
            for crop, camera, visit in [
                ("a1", "A", "arrival1"),
                ("a2", "A", "arrival1"),
                ("b1", "B", "arrival1"),
                ("bneg", "B", "another"),
                ("cneg", "C", "third"),
            ]
        ],
        "queries": [
            {
                "query_crop_id": crop,
                "targets": [
                    {
                        "camera_id": "B",
                        "present": True,
                        "positive_crop_ids": ["b1"],
                        "negative_crop_ids": ["bneg"],
                    },
                    {
                        "camera_id": "C",
                        "present": False,
                        "absence_reviewed": True,
                        "negative_crop_ids": ["cneg"],
                    },
                ],
            }
            for crop in ("a1", "a2")
        ],
    }


def replay(items=None):
    return {
        "label": "fixed-model",
        "queries": [
            {
                "query_crop_id": "a1",
                "endpoint": "similar",
                "elapsed_seconds": 0.2,
                "items": items
                if items is not None
                else [
                    {
                        "crop_id": "bneg",
                        "camera_id": "B",
                        "score": 0.8,
                        "evidence_level": "reliable",
                    },
                    {"crop_id": "b1", "camera_id": "B", "score": 0.7, "evidence_level": "similar"},
                    {
                        "crop_id": "cneg",
                        "camera_id": "C",
                        "score": 0.8,
                        "evidence_level": "reliable",
                    },
                ],
            },
            {
                "query_crop_id": "a2",
                "endpoint": "similar",
                "elapsed_seconds": 0.4,
                "items": [{"crop_id": "b1", "camera_id": "B", "evidence_level": "reliable"}],
            },
        ],
    }


def test_camera_pair_metrics_do_not_cherry_pick_a_later_crop_or_treat_absence_as_positive():
    report = evaluate(labels(), [replay()])
    rows = {row["target_camera_id"]: row for row in report["camera_pairs"]}
    positive = rows["B"]
    assert positive["independent_queries"] == 1 and positive["repeated_visit_requests"] == 1
    assert positive["recall_at_1"] == 0 and positive["recall_at_10"] == 1
    assert positive["rank1_mismatches"] == 1 and positive["rank1_unjudged"] == 0
    assert positive["query_seconds"] == {"samples": 2, "p50": 0.3, "p95": 0.39}
    absent = rows["C"]
    assert absent["no_target_queries"] == 1 and absent["recall_at_1"] is None
    assert absent["no_target_false_associations"] == 1
    assert absent["no_target_returned_candidates"] == 1
    assert report["new_crop_searchable_delay"]["status"] == "unknown"
    serialized = json.dumps(report)
    assert "a1" not in serialized and "arrival1" not in serialized


def test_unjudged_candidates_and_missing_association_evidence_stay_unknown():
    raw = replay(
        [
            {"crop_id": "unknown", "camera_id": "B", "score": 0.99},
            {"crop_id": "unknownC", "camera_id": "C", "score": 0.99},
        ]
    )
    rows = {row["target_camera_id"]: row for row in evaluate(labels(), [raw])["camera_pairs"]}
    assert rows["B"]["rank1_unjudged"] == 1 and rows["B"]["rank1_mismatches"] == 0
    assert rows["C"]["no_target_false_associations"] == 0
    assert rows["C"]["no_target_association_unknown"] == 1
    scored = evaluate(labels(), [raw], association_min_score=0.9)["camera_pairs"]
    assert (
        next(row for row in scored if row["target_camera_id"] == "C")[
            "no_target_false_associations"
        ]
        == 1
    )


def test_failed_retrieval_does_not_count_as_safe_abstention_and_runs_stay_separate():
    raw = replay()
    raw["queries"][0]["error"] = "HTTP 503"
    second = copy.deepcopy(raw)
    second["label"] = "other-model"
    report = evaluate(labels(), [raw, second])
    assert len(report["camera_pairs"]) == 4
    for row in report["camera_pairs"]:
        assert row["retrieval_errors"] == 1 and row["no_reliable_candidate"] == 0


def test_visit_leakage_and_unreviewed_no_target_truth_are_rejected():
    truth = labels()
    truth["crops"][1]["split"] = "train"
    with pytest.raises(ValueError, match="visit_leaks"):
        evaluate(truth, [replay()])
    truth = labels()
    truth["queries"][0]["targets"][1].pop("absence_reviewed")
    with pytest.raises(ValueError, match="explicit_gallery_review"):
        evaluate(truth, [replay()])


def test_searchable_delay_only_uses_offset_aware_real_measurements_and_load_is_explicit():
    raw = replay()
    raw["readiness"] = [
        {
            "camera_id": "B",
            "received_at": "2026-12-02T09:00:00+08:00",
            "first_searchable_at": "2026-12-02T01:00:04Z",
        },
        {"camera_id": "C"},
        {
            "camera_id": "A",
            "received_at": "2026-12-02T09:00:00",
            "first_searchable_at": "2026-12-02T09:00:05",
        },
    ]
    load = {
        "synthetic": True,
        "streams": [
            {
                "camera_id": camera,
                "samples": [
                    {
                        "capture_ms": 1,
                        "detection_ms": 2,
                        "ingest_ms": 3,
                        "error": "synthetic fault" if camera == "C" else None,
                    }
                ],
            }
            for camera in ("A", "B", "C")
        ],
    }
    report = evaluate(labels(), [raw], load_logs=[load])
    delay = report["new_crop_searchable_delay"]
    assert delay["seconds"]["p95"] == 4 and delay["unknown"] == 1 and delay["invalid"] == 1
    assert report["synthetic_load"][0]["three_streams_recorded"]
    assert report["synthetic_load"][0]["streams"][2]["faults"] == 1
    with pytest.raises(ValueError, match="explicitly_be_synthetic"):
        evaluate(labels(), [raw], load_logs=[{"streams": []}])


def test_cli_accepts_replay_json_and_writes_private_exclusive_report(tmp_path):
    truth, raw, output = [tmp_path / name for name in ("labels.json", "replay.json", "report.json")]
    truth.write_text(json.dumps(labels()))
    raw.write_text(json.dumps(replay()))
    assert main(["--labels", str(truth), "--replay", str(raw), "--output", str(output)]) == 0
    assert read_json(output)["ranking_metrics_calculated"]
    assert read_json(output)["accuracy_evaluated"] is False
    assert os.stat(output).st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        write_report(output, {})
    link = tmp_path / "link.json"
    link.symlink_to(truth)
    with pytest.raises(OSError):
        read_json(link)
