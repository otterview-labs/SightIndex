"""Class order verified against T04 va_pipeline_default_cfg.pb.txt (120–144, 185–201)."""

from __future__ import annotations

import numpy as np

from app.services.t04_retrieval import PilotUnavailable

LABELS = {
    "clothes-upper": (
        "black",
        "blue",
        "brown",
        "floral",
        "gray",
        "green",
        "purple",
        "red",
        "striped",
        "white",
        "yellow",
    ),
    "clothes-lower": (
        "black",
        "blue",
        "brown",
        "gray",
        "green",
        "none",
        "purple",
        "red",
        "white",
        "yellow",
    ),
    "vehicle-color": (
        "beige",
        "black",
        "blue",
        "brown",
        "gold",
        "green",
        "gray",
        "orange",
        "pink",
        "purple",
        "red",
        "silver",
        "tan",
        "white",
        "yellow",
    ),
    # Utility describes delivery branding, not a vehicle's body type.
    "vehicle-utility": ("amazon", "dhl", "fedex", "others", "uhaul", "ups", "usps"),
}
SOURCE = "t04-va-pipeline-default-v1"


def classify(models, crop, kinds):
    result = {}
    for kind in kinds:
        scores = models.run(kind, crop, (224, 224))[0].reshape(-1)
        labels = LABELS[kind]
        if len(scores) != len(labels) or not np.isfinite(scores).all():
            raise PilotUnavailable(f"{kind} 分类输出与已核准类别不匹配")
        if scores.min() < 0 or not np.isclose(scores.sum(), 1.0, atol=0.01):
            scores = np.exp(scores - scores.max())
            scores /= scores.sum()
        index = int(scores.argmax())
        result[kind] = {
            "class_id": index,
            "label": labels[index],
            "score": float(scores[index]),
            "source": SOURCE,
        }
    return result


def clothing_attributes(models, crop):
    if crop.width < 95 or crop.height < 150 or crop.height / crop.width < 1.5:
        return {"source": SOURCE, "status": "roi_too_small_or_incomplete"}
    classified = classify(models, crop, ("clothes-upper", "clothes-lower"))
    clothing = {}
    for kind, field in (("clothes-upper", "upper_color"), ("clothes-lower", "lower_color")):
        item = classified[kind]
        clothing[field] = item["label"] if item["score"] >= 0.6 else "unknown"
        clothing[field + "_confidence"] = item["score"]
        clothing[field + "_source"] = SOURCE
    return {"source": SOURCE, "clothing": clothing, "t04_classification": classified}
