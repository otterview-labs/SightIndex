"""Simulated domestic OCR service; all entrances share existing T04 plate localization."""

import base64
import json
from io import BytesIO

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image as Pixels
from sqlalchemy import select
from test_mobileclip_incremental import runtime as runtime_fixture
from test_mobileclip_incremental import seed

runtime = runtime_fixture


@pytest.fixture
def domestic(runtime, monkeypatch):
    from app.services import plate_ocr
    from app.services.t04_retrieval import PilotUnavailable, T04Models

    calls = []
    detector_calls = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, size=-1):
            return json.dumps(
                {"text": "粤B12345", "confidence": 0.97, "model_version": "simulated-cn-v1"}
            ).encode()

    def serve(req, timeout):
        payload = json.loads(req.data)
        assert payload["input_kind"] == "located_plate_crop"
        with Pixels.open(BytesIO(base64.b64decode(payload["image_base64"]))) as crop:
            calls.append(crop.size)
        assert req.headers["Authorization"] == "Bearer synthetic-ocr-token"
        return Response()

    def run(self, kind, photo, size, **kwargs):
        if kind == "plate-det":
            detector_calls.append(photo.size)
            return (np.array([[160, 160, 160, 80]], dtype=float), np.array([0.95]))
        # Domestic OCR remains usable when the unrelated Latin-only head is absent.
        raise PilotUnavailable("synthetic missing Latin/classifier model")

    monkeypatch.setenv("SIGHTINDEX_DOMESTIC_PLATE_OCR_URL", "http://synthetic/recognize")
    monkeypatch.setenv("SIGHTINDEX_DOMESTIC_PLATE_OCR_TOKEN", "synthetic-ocr-token")
    monkeypatch.setattr(plate_ocr.request, "urlopen", serve)
    monkeypatch.setattr(T04Models, "run", run)
    return runtime, calls, detector_calls


def test_search_chat_and_vehicle_persistence_share_domestic_decoder(domestic):
    from app.models.media import Image
    from app.models.vehicle_observations import VehicleObservation
    from app.services.chat import ChatService
    from app.services.frame_processing import Detection, FrameProcessingService

    runtime, calls, detector_calls = domestic
    main, sessions, settings, _ = runtime
    key = seed(runtime, 1)[0]
    with TestClient(main.create_app()) as client:
        response = client.post("/api/search/t04/plates", json={"image_id": str(key)})
        assert response.status_code == 200, response.text
        assert response.json()["domestic_ocr_available"] is True
        plate = response.json()["items"][0]
        assert plate["domestic_text"] == "粤B12345"
        assert plate["domestic_confidence"] == pytest.approx(0.97)
        assert "text" not in plate  # No Latin candidate is passed off as a domestic full plate.
        assert len(detector_calls) == 1
        with sessions() as db:
            result = ChatService(db, settings).handle(
                "读这张图的车牌", context={"last_image_id": str(key)}
            )
            assert result.tool_name == "visual_image_search"
            assert "粤B12345" in result.answer
            FrameProcessingService(db, settings).process_image(
                db.get(Image, key),
                [
                    Detection({"x": 0, "y": 0, "width": 128, "height": 256}, 0.9, "car"),
                ],
            )
            row = db.scalar(select(VehicleObservation))
            assert row.attributes["domestic_ocr_available"] is True
            assert row.attributes["plates"][0]["domestic_text"] == "粤B12345"
    assert len(calls) == len(detector_calls) == 3
    assert all(width > 0 and height > 0 for width, height in calls)


def test_unconfigured_timeout_and_invalid_domestic_candidate_are_explicit(runtime, monkeypatch):
    from app.services import plate_ocr

    photo = Pixels.new("RGB", (80, 30))
    monkeypatch.delenv("SIGHTINDEX_DOMESTIC_PLATE_OCR_URL", raising=False)
    assert plate_ocr.recognize_domestic(photo)["status"] == "not_configured"
    monkeypatch.setenv("SIGHTINDEX_DOMESTIC_PLATE_OCR_URL", "http://synthetic/recognize")

    def timeout(*args, **kwargs):
        raise TimeoutError("synthetic OCR deadline")

    monkeypatch.setattr(plate_ocr.request, "urlopen", timeout)
    assert plate_ocr.recognize_domestic(photo)["status"] == "timeout"

    class BadResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, size=-1):
            return b'{"text":"B12345","confidence":0.99}'

    monkeypatch.setattr(plate_ocr.request, "urlopen", lambda *args, **kwargs: BadResponse())
    result = plate_ocr.recognize_domestic(photo)
    assert result["status"] == "invalid_response"
    assert "text" not in result
