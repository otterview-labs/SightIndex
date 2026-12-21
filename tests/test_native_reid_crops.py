"""Native SapiensID ingest/query preparation is identical and cleans exports on failure."""

import importlib
import sys
from types import SimpleNamespace

import pytest
from PIL import Image as Pixels


@pytest.fixture
def native(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'native.db'}")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("REID_CROP_MODE", "native")
    monkeypatch.delenv("SIGHTINDEX_T04_PILOT_DIR", raising=False)
    for name in list(sys.modules):
        if name == "main" or name.startswith("app."):
            sys.modules.pop(name)
    main = importlib.import_module("main")
    main.init_db()
    from app.config.settings import get_settings
    from app.db.session import SessionLocal
    from app.models.media import Image, PersonCrop
    from app.services.reid_index import ReidIndexService

    settings = get_settings()
    settings.data_dir.mkdir(exist_ok=True)
    photo = Pixels.new("RGB", (40, 80), "blue")
    photo.paste("red", (5, 7, 25, 57))
    photo.save(settings.data_dir / "frame.png")
    Pixels.new("RGB", (160, 240), "green").save(settings.data_dir / "enhanced.png")
    with SessionLocal() as db:
        image = Image(image_url="/data/frame.png")
        db.add(image)
        db.flush()
        crop = PersonCrop(
            image_id=image.id,
            crop_url="/data/enhanced.png",
            bbox={
                "x": 5,
                "y": 7,
                "width": 20,
                "height": 50,
                "frame_width": 40,
                "frame_height": 80,
            },
        )
        db.add(crop)
        db.commit()
        service = ReidIndexService(db, settings)
        paths, pixels = [], []

        def embed(items):
            for path in items:
                paths.append(path)
                with Pixels.open(path) as image:
                    pixels.append((image.size, image.tobytes()))
            return [[1.0, 0.0] for _ in items]

        service.reid = SimpleNamespace(
            embed_images=embed, embed_image=lambda path: embed([path])[0]
        )
        service.index = SimpleNamespace(
            upsert_vector=lambda *args, **kwargs: None,
            flush=lambda *args: None,
            fetch_vectors=lambda *args: {},
        )
        monkeypatch.setattr(service, "record_indexed_crop", lambda crop: None)
        monkeypatch.setattr(service, "_search", lambda *args, **kwargs: [])
        yield service, crop, paths, pixels, settings


def test_native_single_batch_query_and_missing_vector_share_exact_pixels(native):
    service, crop, paths, pixels, _ = native
    assert service.index_crop(crop)
    assert service.index_crops_batch([crop], record=False).indexed == [crop.id]
    assert service.search_by_crop(crop) == []
    assert service.search_by_crop_gallery([crop]) == []
    assert service.crop_vectors([crop]) == [[1.0, 0.0]]
    assert len(pixels) == 5
    assert all(item == pixels[0] for item in pixels)
    assert pixels[0][0] == (20, 50)
    assert all(not path.exists() for path in paths)


def test_native_export_removed_after_embedding_failure(native):
    from app.services.reid import ReidRuntimeError

    service, crop, paths, _, _ = native

    def fail(path):
        paths.append(path)
        assert path.exists()
        raise ReidRuntimeError("synthetic transport failure")

    service.reid.embed_image = fail
    with pytest.raises(ReidRuntimeError):
        service.index_crop(crop)
    assert paths and all(not path.exists() for path in paths)


def test_missing_original_never_falls_back_into_native_space_and_stored_mode_restores(native):
    service, crop, _, _, settings = native
    (settings.data_dir / "frame.png").unlink()
    assert not service.index_crop(crop)
    assert service.crop_vectors([crop]) == []
    settings.reid_crop_mode = "stored"
    assert service.index_crop(crop)
    assert service._crop_path(crop) == settings.data_dir / "enhanced.png"


def test_crop_mode_changes_fingerprint_without_changing_default_identity(native):
    from app.services.index_identity import milvus_collection_name, reid_index_fingerprint

    _, _, _, _, settings = native
    stored = settings.model_copy(update={"reid_crop_mode": "stored"})
    native_collection = milvus_collection_name(settings, "reid_person_crop")
    old_collection = milvus_collection_name(stored, "reid_person_crop")
    assert native_collection != old_collection
    assert reid_index_fingerprint(settings).endswith("native-source-box-png-v1")
    assert "native-source-box" not in reid_index_fingerprint(stored)
