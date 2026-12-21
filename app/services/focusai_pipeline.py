"""FocusAI-inspired video replay using the extracted T04 weights."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np
from PIL import Image

from app.services.crop_quality import measure_person_roi
from app.services.t04_retrieval import PLATE_ALPHABET, T04Models, _iou, model_directory

VEHICLES = {"car", "truck", "bus", "motorcycle", "bicycle", "van", "train"}
ANIMALS = {
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "animal",
    "deer",
    "raccoon",
}
DETECT_CONFIDENCE = 0.55
_RECOGNITION_BUDGET_SECONDS = 0.25
_YOLO_LOCK = Lock()
logger = logging.getLogger(__name__)
ATTRIBUTE_SIZES = {
    "clothes-upper": (224, 224),
    "clothes-lower": (224, 224),
    "vehicle-color": (224, 224),
    "vehicle-utility": (224, 224),
}


@dataclass(frozen=True)
class ObjectBox:
    rect: tuple[int, int, int, int]
    label: str
    confidence: float

    @property
    def group(self) -> str:
        if self.label in VEHICLES:
            return "vehicle"
        if self.label in ANIMALS:
            return "animal"
        return self.label if self.label == "person" else "other"


@lru_cache(maxsize=4)
def _detector(root: Path, size: int):
    from ultralytics import YOLO

    return YOLO(str(model_directory(root) / f"yolo11-{size}-trainable.pt"))


def detect_objects(photo: Image.Image, root: Path, device: str, size: int = 384) -> list[ObjectBox]:
    # Ultralytics holds mutable predictor state during inference.
    with _YOLO_LOCK:
        result = _detector(root, size).predict(
            source=photo,
            device=device,
            imgsz=size,
            conf=DETECT_CONFIDENCE,
            max_det=100,
            verbose=False,
        )[0]
    if result.boxes is None:
        return []
    rects = result.boxes.xyxy.cpu().tolist()
    scores = result.boxes.conf.cpu().tolist()
    classes = result.boxes.cls.cpu().tolist()
    objects = []
    for rect, score, index in zip(rects, scores, classes, strict=True):
        left, top, right, bottom = rect
        bounded = (
            max(0, math.floor(left)),
            max(0, math.floor(top)),
            min(photo.width, math.ceil(right)),
            min(photo.height, math.ceil(bottom)),
        )
        if bounded[2] > bounded[0] and bounded[3] > bounded[1]:
            objects.append(ObjectBox(bounded, result.names[int(index)], score))
    return objects


@dataclass
class Track:
    id: int
    first_seen: float
    last_seen: float
    box: ObjectBox
    histogram: np.ndarray
    static: bool = False
    best_quality: float = -1
    representative_frame: int | None = None
    recognition_at: float | None = None


def _histogram(crop: Image.Image) -> np.ndarray:
    hsv = np.asarray(crop.resize((48, 48)).convert("HSV"))
    bins = hsv[:, :, 0].astype(np.int32) // 16 * 8 + hsv[:, :, 1] // 32
    counts = np.bincount(bins.ravel(), minlength=128)
    return np.sqrt(counts / counts.sum())


def _iou_rect(left, right) -> float:
    return float(_iou(np.asarray(left), np.asarray(right)))


def _match_tracks(tracks, boxes, features):
    from scipy.optimize import linear_sum_assignment

    cost = np.full((len(tracks), len(boxes)), 100.0)
    for i, track in enumerate(tracks):
        for j, box in enumerate(boxes):
            same_type = track.box.group == box.group and (
                box.group != "other" or track.box.label == box.label
            )
            if not same_type:
                continue
            overlap = _iou_rect(track.box.rect, box.rect)
            color_distance = math.sqrt(max(0.0, 1.0 - track.histogram @ features[j]))
            if 1 - overlap <= 0.6 and color_distance <= 0.85:
                cost[i, j] = 0.8 * (1 - overlap) + 0.2 * color_distance
    rows, columns = linear_sum_assignment(cost)
    return {j: tracks[i] for i, j in zip(rows, columns, strict=True) if cost[i, j] < 100}


class FocusAIAnalyzer:
    def __init__(self, root: Path, *, size: int = 384, pose_enabled: bool = False) -> None:
        self.root = root
        self.size = size
        self.pose_enabled = pose_enabled
        self.models = T04Models(root)
        self.tracks: dict[int, Track] = {}
        self.next_track_id = 1
        self.last_frame: np.ndarray | None = None
        self.last_timestamp = -math.inf
        self.frame_number = 0

    def process(self, photo: Image.Image, timestamp: float, *, include_clip: bool = False) -> dict:
        if not math.isfinite(timestamp) or timestamp <= self.last_timestamp:
            raise ValueError("帧时间戳必须严格递增")
        self.last_timestamp = timestamp
        frame_number = self.frame_number
        self.frame_number += 1
        old_frame = self.last_frame
        width = max(1, round(photo.width / photo.height * 360))
        self.last_frame = np.asarray(photo.resize((min(width, 720), 360)).convert("L"))
        motion = (
            old_frame is None
            or old_frame.shape != self.last_frame.shape
            or bool(np.mean(np.abs(self.last_frame.astype(np.int16) - old_frame) >= 16) > 0.01)
        )
        full = frame_number % 10 == 0
        self.tracks = {
            key: track
            for key, track in self.tracks.items()
            if timestamp - track.last_seen <= (12.5 if track.static else 1.5)
        }
        started = perf_counter()
        boxes = (
            detect_objects(photo, self.root, self.models.device, self.size)
            if full or motion
            else []
        )
        crops = [photo.crop(box.rect) for box in boxes]
        features = [_histogram(crop) for crop in crops]
        matches = _match_tracks(list(self.tracks.values()), boxes, features)
        observations = []
        jobs = []
        for i, (box, crop, feature) in enumerate(zip(boxes, crops, features, strict=True)):
            track = matches.get(i)
            if track is None:
                track = Track(self.next_track_id, timestamp, timestamp, box, feature)
                self.tracks[track.id] = track
                self.next_track_id += 1
            else:
                track.static = _iou_rect(box.rect, track.box.rect) >= 0.9
                track.last_seen = timestamp
                track.box = box
                track.histogram = feature
            rect = {"x": 0, "y": 0, "width": crop.width, "height": crop.height}
            quality = measure_person_roi(np.asarray(crop)[..., ::-1], rect)
            score = quality.score if quality else 0.0
            new_representative = score > track.best_quality
            if new_representative:
                track.best_quality = score
                track.representative_frame = frame_number
            item = {
                "track_id": track.id,
                "group": box.group,
                "label": box.label,
                "box": list(box.rect),
                "confidence": box.confidence,
                "first_seen": track.first_seen,
                "last_seen": timestamp,
                "best_frame": track.representative_frame,
                "roi_quality": score,
                "recognition": {},
            }
            observations.append(item)
            if box.group in ("person", "vehicle") and (
                track.recognition_at is None
                or (new_representative and timestamp - track.recognition_at >= 1.0)
            ):
                jobs.append((track, crop, item))
        recognition_started = perf_counter()
        for track, crop, item in sorted(jobs, key=lambda job: (-job[0].box.confidence, job[0].id)):
            if perf_counter() - recognition_started >= _RECOGNITION_BUDGET_SECONDS:
                item["recognition"]["deferred"] = "frame_budget"
                continue
            try:
                item["recognition"] = self._recognize(crop, track.box)
            except (OSError, RuntimeError) as exc:
                logger.warning(
                    "T04 recognition failed for track %s: %s", track.id, type(exc).__name__
                )
                item["recognition"]["error"] = "model_unavailable"
                continue
            track.recognition_at = timestamp
        response = {
            "frame": frame_number,
            "timestamp": timestamp,
            "motion": motion,
            "full_detection": full,
            "observations": observations,
        }
        if include_clip:
            response["image_vector"] = self.models.embed("mobileclip", photo).tolist()
        response["processing_ms"] = (perf_counter() - started) * 1000
        return response

    def _recognize(self, crop: Image.Image, box: ObjectBox) -> dict:
        if box.group == "vehicle":
            plates = self.models.plates(crop, PLATE_ALPHABET)
            return {
                **self._classifiers(crop, ("vehicle-color", "vehicle-utility")),
                "plates": plates,
                "domestic_ocr_available": any(plate.get("domestic_text") for plate in plates),
            }
        face = self.models.face_crop(crop, minimum_side=20)
        face_vector = None
        if face is not None and min(face.size) >= 24:
            vector = self.models.run("face", face, (112, 112))[0].reshape(-1)
            norm = np.linalg.norm(vector)
            if np.isfinite(norm) and norm >= 15.5:
                face_vector = vector / norm
        ratio = 1.1 if face is not None else 1.33333337
        body_allowed = (
            crop.width >= 64
            and crop.height >= 100
            and crop.height >= ratio * crop.width
            and (face is not None or box.confidence >= 0.9)
        )
        result = {
            "face_detected": face is not None,
            "face_vector_ready": face_vector is not None,
            "body_vector_ready": body_allowed,
        }
        if face_vector is not None:
            result["face_vector"] = face_vector.tolist()
        if body_allowed:
            result["body_vector"] = self.models.embed("reid", crop).tolist()
        if crop.width >= 95 and crop.height >= 150:
            result.update(self._classifiers(crop, ("clothes-upper", "clothes-lower")))
        if self.pose_enabled:
            heatmaps = self.models.run("pose", crop, (192, 256))[0][0]
            result["pose"] = [
                [int(x), int(y), float(heatmap[y, x])]
                for heatmap in heatmaps
                for y, x in [np.unravel_index(heatmap.argmax(), heatmap.shape)]
            ]
        return result

    def _classifiers(self, crop, kinds):
        from app.services.t04_attributes import classify

        return classify(self.models, crop, kinds)
