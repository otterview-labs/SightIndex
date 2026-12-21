"""Optional cheap motion gate with bounded quiet-scene and compute-budget starvation."""

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class StreamBudgetPolicy:
    motion_enabled: bool = False
    motion_threshold: float = 3.0
    full_frame_interval_seconds: float = 30.0
    detection_budget_ms_per_minute: float = 0.0


class StreamDetectionBudget:
    def __init__(self):
        self._reference = None
        self._last_detection_at = None
        self._costs = deque()
        self.skipped_frames = 0
        self.last_reason = "disabled"

    def should_detect(self, frame, cv2, now: float, policy: StreamBudgetPolicy) -> bool:
        if not policy.motion_enabled and policy.detection_budget_ms_per_minute <= 0:
            self.last_reason = "disabled"
            return True  # Default path does not resize or inspect pixels.
        while self._costs and self._costs[0][0] <= now - 60:
            self._costs.popleft()
        due = self._last_detection_at is None or (
            now - self._last_detection_at >= policy.full_frame_interval_seconds
        )
        if due:
            self.last_reason = "periodic_full_frame"
            return True
        if (
            policy.detection_budget_ms_per_minute > 0
            and sum(cost for _, cost in self._costs) >= policy.detection_budget_ms_per_minute
        ):
            self.skipped_frames += 1
            self.last_reason = "compute_budget"
            return False
        if not policy.motion_enabled:
            self.last_reason = "motion_disabled"
            return True
        try:
            reference = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)
            # Compare with the last detected scene rather than the preceding frame, so small
            # gradual movements accumulate and cannot permanently suppress a slow arrival.
            motion = (
                self._reference is None
                or float(cv2.mean(cv2.absdiff(reference, self._reference))[0])
                >= policy.motion_threshold
            )
        except Exception:
            self.last_reason = "motion_unavailable"
            return True
        if motion:
            self.last_reason = "motion"
            return True
        self.last_reason = "quiet_scene"
        self.skipped_frames += 1
        return False

    def detected(self, frame, cv2, now: float, elapsed_ms: float, policy: StreamBudgetPolicy):
        self._last_detection_at = now
        if policy.detection_budget_ms_per_minute > 0:
            self._costs.append((now, max(elapsed_ms, 0)))
        else:
            self._costs.clear()
        if policy.motion_enabled:
            try:
                self._reference = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)
            except Exception:
                self._reference = None
