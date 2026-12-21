"""Motion-budget controls are opt-in and cannot starve quiet scenes indefinitely."""

import pytest

from app.services.stream_budget import StreamBudgetPolicy, StreamDetectionBudget


def pixels():
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    return cv2, np.full((180, 320, 3), 100, dtype=np.uint8)


def test_disabled_policy_does_not_read_pixels_or_accumulate_costs():
    budget = StreamDetectionBudget()
    policy = StreamBudgetPolicy()
    for index in range(1000):
        assert budget.should_detect(object(), object(), index, policy)
        budget.detected(object(), object(), index, 20, policy)
    assert not budget._costs and budget.skipped_frames == 0


def test_static_scene_skips_model_but_forces_periodic_full_frame():
    cv2, frame = pixels()
    policy = StreamBudgetPolicy(motion_enabled=True, full_frame_interval_seconds=30)
    budget = StreamDetectionBudget()
    assert budget.should_detect(frame, cv2, 0, policy)
    budget.detected(frame, cv2, 0, 5, policy)
    assert not budget.should_detect(frame, cv2, 1, policy)
    assert budget.last_reason == "quiet_scene"
    assert budget.should_detect(frame, cv2, 30, policy)
    assert budget.last_reason == "periodic_full_frame"


def test_gradual_movement_is_compared_with_last_detected_frame():
    cv2, frame = pixels()
    budget = StreamDetectionBudget()
    policy = StreamBudgetPolicy(motion_enabled=True, motion_threshold=3)
    budget.detected(frame, cv2, 0, 1, policy)
    assert not budget.should_detect(frame + 2, cv2, 1, policy)
    assert budget.should_detect(frame + 4, cv2, 2, policy)
    assert budget.last_reason == "motion"


def test_compute_budget_yields_but_periodic_detection_overrides_soft_limit():
    cv2, frame = pixels()
    policy = StreamBudgetPolicy(detection_budget_ms_per_minute=10, full_frame_interval_seconds=30)
    budget = StreamDetectionBudget()
    budget.detected(frame, cv2, 0, 11, policy)
    assert not budget.should_detect(frame, cv2, 2, policy)
    assert budget.last_reason == "compute_budget"
    assert budget.should_detect(frame, cv2, 30, policy)
    budget.detected(frame, cv2, 30, 11, policy)
    assert not budget.should_detect(frame, cv2, 31, policy)
    assert budget.should_detect(frame, cv2, 61, policy)


def test_motion_preprocessing_failure_falls_back_to_full_detection():
    budget = StreamDetectionBudget()
    policy = StreamBudgetPolicy(motion_enabled=True)
    budget.detected(object(), object(), 0, 1, policy)
    assert budget.should_detect(object(), object(), 1, policy)
    assert budget.last_reason == "motion_unavailable"
