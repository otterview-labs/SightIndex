"""Optional domestic full-plate OCR for already located plate crops; never detects again."""

from __future__ import annotations

import base64
import json
import math
import os
import re
from io import BytesIO
from urllib import error, request

DOMESTIC_PATTERN = re.compile(
    r"^[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼][A-Z][A-Z0-9挂学警港澳]{5,6}$"
)


def domestic_ocr_configured():
    return bool(os.environ.get("SIGHTINDEX_DOMESTIC_PLATE_OCR_URL"))


def recognize_domestic(crop):
    endpoint = os.environ.get("SIGHTINDEX_DOMESTIC_PLATE_OCR_URL")
    if not endpoint:
        return {"status": "not_configured", "notice": "缺少国内完整车牌 OCR 适配模型"}
    try:
        timeout = float(os.environ.get("SIGHTINDEX_DOMESTIC_PLATE_OCR_TIMEOUT_SECONDS", "5"))
        if not math.isfinite(timeout) or not 0.1 <= timeout <= 30:
            raise ValueError("invalid timeout")
    except ValueError:
        return {"status": "invalid_configuration"}
    with BytesIO() as buffer:
        crop.convert("RGB").save(buffer, "PNG")
        payload = {
            "image_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
            "region": "CN",
            "input_kind": "located_plate_crop",
        }
    headers = {"Content-Type": "application/json"}
    token = os.environ.get("SIGHTINDEX_DOMESTIC_PLATE_OCR_TOKEN")
    if token:
        headers["Authorization"] = "Bearer " + token
    req = request.Request(
        endpoint, data=json.dumps(payload).encode(), headers=headers, method="POST"
    )
    try:
        with request.urlopen(req, timeout=timeout) as response:
            # OCR responses are tiny; bound malformed service output without downloading media.
            data = json.loads(response.read(65537))
        text = str(data["text"]).strip().upper()
        confidence = float(data["confidence"])
        if (
            not math.isfinite(confidence)
            or not 0 <= confidence <= 1
            or not DOMESTIC_PATTERN.fullmatch(text)
        ):
            return {"status": "invalid_response", "notice": "适配服务未返回有效的国内完整车牌"}
        return {
            "status": "available",
            "text": text,
            "confidence": confidence,
            "model_version": str(data.get("model_version", "unspecified"))[:200],
            "source": "configured_domestic_ocr_service",
            "requires_verification": True,
        }
    except TimeoutError:
        return {"status": "timeout", "notice": "国内车牌 OCR 服务超时"}
    except error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            return {"status": "timeout", "notice": "国内车牌 OCR 服务超时"}
        return {"status": "service_unavailable"}
    except (OSError, ValueError, KeyError, TypeError):
        return {"status": "invalid_response"}
