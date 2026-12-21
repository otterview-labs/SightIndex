import hashlib
import math
import re
import unicodedata
import uuid

try:
    from datetime import UTC
except ImportError:
    from datetime import timezone
    UTC = timezone.utc

from sqlalchemy import Select, func, select
from sqlalchemy.orm import Session

from app.config.settings import Settings
from app.models.media import Image, PersonCrop
from app.models.persons import Person
from app.models.vectors import VLEmbedding
from app.schemas.common import SearchFilters
from app.schemas.media import SearchResponse, SearchResultItem, VisualSearchRequest
from app.schemas.semantic_search import (
    SemanticSearchItem,
    SemanticSearchRequest,
    SemanticSearchResponse,
    SemanticSearchStatus,
)
from app.services.embeddings import EmbeddingRuntimeError
from app.services.time_utils import database_search_filters
from app.services.vector_index import MilvusVectorIndex, VectorIndexError, VectorSearchHit
from app.services.vlm import VLMStructuredAnalysisService

SEMANTIC_NOTICE = (
    "以下仅为视觉语义相似候选，颜色、性别、帽子等条件未逐项核验，"
    "相似度不是准确率，也不能确认人物身份。同内容、同相机且同身份标注的裁剪已合并。"
)

XRAY_DESCRIPTION = "X-ray radiograph, a projection image with visible bones or internal anatomy"
XRAY_CONTRAST_DESCRIPTIONS = (
    "一张普通的可见光照片，拍摄的是人物、场景或日常物体的外观",
    "医学核磁共振或CT断层扫描图像，显示身体的横断、矢状或冠状切面",
)
XRAY_CONFLICT_MARGIN = 0.03


class SemanticSearchUnavailable(RuntimeError):
    pass


class SemanticSearchService:
    def __init__(self, db: Session, settings: Settings) -> None:
        self.db = db
        self.settings = settings
        self.index = MilvusVectorIndex(settings)

    def _configured(self) -> bool:
        return (
            self.settings.milvus_enabled
            and self.settings.milvus_metric_type.upper() == "COSINE"
            and bool(self.settings.milvus_visual_collection_prefix)
            and self.index.visual_embedding.is_enabled()
        )

    def _indexed(self, object_type: str = "person_crop") -> Select[tuple[uuid.UUID]]:
        return select(VLEmbedding.object_id).where(
            VLEmbedding.object_type == object_type,
            VLEmbedding.embedding_model == self.settings.visual_embedding_model,
            VLEmbedding.embedding_dim == self.settings.visual_embedding_dim,
        )

    def status(self) -> SemanticSearchStatus:
        total = self.db.scalar(select(func.count()).select_from(PersonCrop)) or 0
        indexed = self.db.scalar(
            select(func.count()).select_from(PersonCrop).where(PersonCrop.id.in_(self._indexed()))
        ) or 0
        labeled = self.db.scalar(
            select(func.count()).select_from(PersonCrop).where(
                PersonCrop.attributes.is_not(None),
                PersonCrop.attributes["source"].as_string().is_not(None),
            )
        ) or 0
        return SemanticSearchStatus(
            enabled=self.settings.semantic_search_enabled,
            configured=self._configured(),
            model=self.settings.visual_embedding_model,
            min_score=self.settings.semantic_search_min_score,
            total_crops=total,
            indexed_crops=indexed,
            total_images=self.db.scalar(select(func.count()).select_from(Image)) or 0,
            indexed_images=self.db.scalar(
                select(func.count()).select_from(Image).where(Image.id.in_(self._indexed("image")))
            ) or 0,
            labeled_crops=labeled,
            attributes_enabled=VLMStructuredAnalysisService(self.settings).is_enabled(),
            auto_index_on_ingest=self.settings.vector_index_on_ingest,
        )

    def search_images(self, payload: VisualSearchRequest) -> SearchResponse:
        query = payload.query.strip()
        if not query or len(query) > 2048:
            raise ValueError("请输入 1–2048 个字符的图片描述")
        if not self.settings.semantic_search_enabled or not self._configured():
            raise SemanticSearchUnavailable("原图语义检索未启用或尚未正确配置")

        filters = database_search_filters(
            payload.filters, self.settings, self.db.get_bind().dialect.name
        )
        if filters.extra:
            raise ValueError("原图语义检索不支持 extra 标签筛选")
        scope = select(Image.id).where(Image.id.in_(self._indexed("image")))
        term = unicodedata.normalize("NFKC", query).strip().casefold()
        hair = term in {"长发", "长头发", "长发的人", "长头发的人", "长发女孩", "长头发女孩"}
        from app.services.accessory_search import accessory_kind, accessory_hits
        accessory = accessory_kind(term)
        red = term in {"红衣", "红衣的人", "红色衣服的人", "穿红色衣服的人", "穿红衣服的人"}
        if hair or accessory or red:
            people = select(PersonCrop.image_id)
            if filters.person_id:
                people = people.where(PersonCrop.person_id == filters.person_id)
            if red:
                people = people.where(
                    PersonCrop.attributes["clothing"]["upper_color"].as_string() == "red"
                )
            scope = scope.where(Image.id.in_(people))
        if filters.person_id:
            scope = scope.where(Image.id.in_(
                select(PersonCrop.image_id).where(PersonCrop.person_id == filters.person_id)
            ))
        for field in ("camera_id", "location_id"):
            value = getattr(filters, field)
            if value is not None:
                scope = scope.where(getattr(Image, field) == value)
        if filters.start_time is not None:
            scope = scope.where(Image.captured_at >= filters.start_time)
        if filters.end_time is not None:
            scope = scope.where(Image.captured_at <= filters.end_time)

        max_scope = self.settings.semantic_search_max_scope
        ids = list(self.db.scalars(scope.order_by(Image.id).limit(max_scope + 1)))
        if len(ids) > max_scope:
            raise ValueError("原图检索范围过大，请缩小相机或时间范围后重试")
        if not ids:
            return SearchResponse(items=[])
        normalized_query = unicodedata.normalize("NFKC", query).casefold()
        xray_query = re.fullmatch(r"x\s*(?:光(?:\s*片)?|[-–—]?\s*ray)", normalized_query) is not None
        candidate_limit = payload.top_k * 4
        if xray_query or accessory:
            candidate_limit = max(50, candidate_limit)
        try:
            hits = self.index.search_text_for_objects(
                "image", XRAY_DESCRIPTION if xray_query else query, min(len(ids), candidate_limit), ids
            )
            if hits and xray_query:
                allowed = set(ids)
                hits = self._filter_xray_candidates([
                    hit for hit in hits
                    if hit.object_id in allowed
                    and math.isfinite(hit.score)
                    and hit.score >= self.settings.semantic_search_min_score
                ])
            elif not hits:
                raise SemanticSearchUnavailable("原图向量索引尚未就绪")
        except (EmbeddingRuntimeError, VectorIndexError) as exc:
            raise SemanticSearchUnavailable("原图语义检索服务暂不可用") from exc

        if hair or accessory:
            try:
                if accessory:
                    hits = accessory_hits(self, hits, accessory, filters.person_id)
                else:
                    hits = self._appearance_hits(hits, ids, term, candidate_limit)
            except (EmbeddingRuntimeError, VectorIndexError) as exc:
                raise SemanticSearchUnavailable("人物外观检索服务暂不可用") from exc

        scores: dict[uuid.UUID, float] = {}
        for hit in sorted(hits, key=lambda hit: (-hit.score, str(hit.object_id))):
            if math.isfinite(hit.score) and hit.score >= self.settings.semantic_search_min_score:
                scores.setdefault(hit.object_id, hit.score)
        images = {
            image.id: image
            for image in self.db.scalars(
                select(Image).where(Image.id.in_(scores), Image.id.in_(ids))
            )
        } if scores else {}
        seen = set()
        items = []
        for object_id, score in scores.items():
            image = images.get(object_id)
            if image is None:
                continue
            digest = self._fingerprint(image.image_url)
            if digest is not None:
                if digest in seen:
                    continue
                seen.add(digest)
            items.append(
                SearchResultItem(
                    image_id=image.id,
                    image_url=image.image_url,
                    score=score,
                    captured_at=image.captured_at,
                    camera_id=image.camera_id,
                    location_id=image.location_id,
                )
            )
            if len(items) >= payload.top_k:
                break
        return SearchResponse(items=items)

    def _appearance_hits(self, hits: list[VectorSearchHit], ids: list[uuid.UUID],
                         term: str, limit: int) -> list[VectorSearchHit]:
        def search(description):
            return self.index.search_text_for_objects(
                "image", description, min(len(ids), limit), ids
            )

        candidates = {hit.object_id: hit for hit in hits}
        descriptions = ["a girl with long hair tied back"]
        if not term.endswith("女孩"):
            descriptions.extend([
                "a person with long flowing hair over their shoulders",
                "a person with long hair tied back in a ponytail",
            ])
        opposite = "a person with short cropped hair"
        for description in descriptions:
            for hit in search(description):
                previous = candidates.get(hit.object_id)
                if previous is None or hit.score > previous.score:
                    candidates[hit.object_id] = hit
        if not candidates:
            return []
        keys = list(candidates)
        contrast = {
            hit.object_id: hit.score
            for hit in self.index.search_text_for_objects("image", opposite, len(keys), keys)
        }
        return [
            hit for key, hit in candidates.items()
            if hit.score > contrast.get(key, math.inf) + 0.03
        ]

    def _filter_xray_candidates(self, hits: list[VectorSearchHit]) -> list[VectorSearchHit]:
        if not hits:
            return []
        ids = list(dict.fromkeys(hit.object_id for hit in hits))
        competing_scores: dict[uuid.UUID, float] = {}
        for description in XRAY_CONTRAST_DESCRIPTIONS:
            for hit in self.index.search_text_for_objects("image", description, len(ids), ids):
                if math.isfinite(hit.score):
                    previous = competing_scores.get(hit.object_id, -math.inf)
                    competing_scores[hit.object_id] = max(previous, hit.score)
        # A competing category has to win clearly; keeping close or unavailable
        # comparisons avoids discarding plausible radiographs.
        return [
            hit for hit in hits
            if competing_scores.get(hit.object_id, -math.inf) <= hit.score + XRAY_CONFLICT_MARGIN
        ]

    def _scope(self, filters: SearchFilters) -> Select[tuple[uuid.UUID]]:
        if filters.extra:
            raise ValueError("语义检索不支持 extra 标签筛选，请使用严格标签匹配")
        start = filters.start_time
        end = filters.end_time
        if start is not None and end is not None:
            normalized_start = start.replace(tzinfo=UTC) if start.tzinfo is None else start
            normalized_end = end.replace(tzinfo=UTC) if end.tzinfo is None else end
            if normalized_start > normalized_end:
                raise ValueError("开始时间不能晚于结束时间")
        statement = select(PersonCrop.id)
        for field in ("person_id", "camera_id", "location_id"):
            value = getattr(filters, field)
            if value is not None:
                statement = statement.where(getattr(PersonCrop, field) == value)
        if start is not None:
            statement = statement.where(PersonCrop.captured_at >= start)
        if end is not None:
            statement = statement.where(PersonCrop.captured_at <= end)
        return statement

    def _fingerprint(self, url: str) -> str | None:
        if not url.startswith("/data/"):
            return None
        root = self.settings.data_dir.resolve()
        try:
            crop_path = (root / url.removeprefix("/data/")).resolve()
            if not crop_path.is_relative_to(root) or not crop_path.is_file():
                return None
            if crop_path.stat().st_size > 20 * 1024 * 1024:
                return None
            with crop_path.open("rb") as source:
                hasher = hashlib.sha256()
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    hasher.update(chunk)
                return hasher.hexdigest()
        except OSError:
            return None

    def search(self, payload: SemanticSearchRequest) -> SemanticSearchResponse:
        if not self.settings.semantic_search_enabled or not self._configured():
            raise SemanticSearchUnavailable("视觉语义检索未启用或尚未正确配置")
        scope = self._scope(payload.filters)
        scope_count = self.db.scalar(
            select(func.count()).select_from(scope.subquery())
        ) or 0
        indexed_scope = scope.where(PersonCrop.id.in_(self._indexed()))
        object_ids = list(self.db.scalars(
            indexed_scope.order_by(PersonCrop.id).limit(self.settings.semantic_search_max_scope + 1)
        ))
        if len(object_ids) > self.settings.semantic_search_max_scope:
            raise ValueError("检索范围过大，请缩小相机或时间范围后重试")
        response = SemanticSearchResponse(
            items=[],
            model=self.settings.visual_embedding_model,
            min_score=self.settings.semantic_search_min_score,
            notice=SEMANTIC_NOTICE,
            scope_crops=scope_count,
            indexed_scope_crops=len(object_ids),
        )
        if not scope_count:
            return response
        if not object_ids:
            raise SemanticSearchUnavailable("筛选范围内尚无当前模型索引，请先补建历史向量")
        if len(object_ids) < scope_count:
            response.notice += f" 当前范围仅 {len(object_ids)}/{scope_count} 个裁剪有索引。"
        candidate_limit = min(len(object_ids), max(50, payload.top_k * 4), 400)
        try:
            hits = self.index.search_text_for_objects(
                "person_crop", payload.query, candidate_limit, object_ids
            )
        except (EmbeddingRuntimeError, VectorIndexError) as exc:
            raise SemanticSearchUnavailable("语义检索服务暂不可用，请稍后重试") from exc
        if not hits:
            raise SemanticSearchUnavailable("向量索引尚未就绪，请检查索引覆盖后重试")
        response.candidates_examined = len(hits)
        response.shortlist_limited = len(object_ids) > candidate_limit
        if response.shortlist_limited:
            response.notice += " 本次仅核对相似度最高的有限候选，去重后可能少于请求数量。"
        rows = self.db.execute(
            select(PersonCrop, Image.image_url, Person.name)
            .join(Image, Image.id == PersonCrop.image_id)
            .outerjoin(Person, Person.id == PersonCrop.person_id)
            .where(
                PersonCrop.id.in_([hit.object_id for hit in hits]),
                PersonCrop.id.in_(object_ids),
                PersonCrop.id.in_(scope),
            )
        )
        crops = {crop.id: (crop, image_url, person_name) for crop, image_url, person_name in rows}
        merged: dict[
            tuple[str, uuid.UUID | None, uuid.UUID | None, uuid.UUID | None],
            SemanticSearchItem,
        ] = {}
        for hit in sorted(hits, key=lambda item: (-item.score, str(item.object_id))):
            if not math.isfinite(hit.score) or hit.score < response.min_score:
                continue
            row = crops.get(hit.object_id)
            if row is None:
                continue
            crop, image_url, person_name = row
            fingerprint = self._fingerprint(crop.crop_url)
            if fingerprint is None:
                continue
            key = (fingerprint, crop.camera_id, crop.location_id, crop.person_id)
            if key in merged:
                merged[key].duplicate_crop_ids.append(crop.id)
                continue
            merged[key] = SemanticSearchItem(
                crop_id=crop.id,
                image_id=crop.image_id,
                image_url=image_url,
                crop_url=crop.crop_url,
                score=hit.score,
                captured_at=crop.captured_at,
                camera_id=crop.camera_id,
                location_id=crop.location_id,
                person_id=crop.person_id,
                person_name=person_name,
                attributes=crop.attributes,
            )
        response.items = list(merged.values())[:payload.top_k]
        return response
