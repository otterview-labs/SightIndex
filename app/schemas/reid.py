import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.common import ORMModel

ReidFeedbackSource = Literal["search", "camera_link"]
ReidEvidenceLevel = Literal["reliable", "similar", "clue", "rejected"]


class ReidEvidenceSnapshot(BaseModel):
    body_score: float | None = Field(default=None, ge=-1.0, le=1.0)
    face_similarity: float | None = Field(default=None, ge=-1.0, le=1.0)
    face_reliability: float | None = Field(default=None, ge=0.0, le=1.0)
    face_match: bool | None = None
    attribute_agreement: float | None = Field(default=None, ge=0.0, le=1.0)
    attribute_comparable_count: int = Field(default=0, ge=0, le=20)
    attribute_match_count: int = Field(default=0, ge=0, le=20)
    attribute_conflict_count: int = Field(default=0, ge=0, le=20)
    fusion_score: float | None = Field(default=None, ge=-2.0, le=2.0)
    evidence_level: ReidEvidenceLevel | None = None
    decision_reason: str | None = Field(default=None, max_length=500)


class ReidFeedbackUpsert(ReidEvidenceSnapshot):
    query_crop_id: uuid.UUID
    candidate_crop_id: uuid.UUID
    same_person: bool
    source: ReidFeedbackSource = "search"


class ReidFeedbackRead(ORMModel):
    id: uuid.UUID
    query_crop_id: uuid.UUID
    candidate_crop_id: uuid.UUID
    same_person: bool
    source: ReidFeedbackSource
    body_score: float | None
    face_similarity: float | None
    face_reliability: float | None
    face_match: bool | None
    attribute_agreement: float | None
    attribute_comparable_count: int
    attribute_match_count: int
    attribute_conflict_count: int
    fusion_score: float | None
    evidence_level: ReidEvidenceLevel | None
    decision_reason: str | None
    created_at: datetime
    updated_at: datetime


class ReidMatchItem(BaseModel):
    crop_id: uuid.UUID
    track_id: uuid.UUID | None = None
    track_anchor_crop_id: uuid.UUID | None = None
    cover_crop_url: str | None = None
    score: float
    image_id: uuid.UUID | None = None
    crop_url: str | None = None
    image_url: str | None = None
    captured_at: datetime | None = None
    camera_id: uuid.UUID | None = None
    camera_name: str | None = None
    location_id: uuid.UUID | None = None
    location_name: str | None = None
    person_id: uuid.UUID | None = None
    person_name: str | None = None
    # None means no labelled person at all, distinct from a labelled-but-not-VIP False.
    person_is_vip: bool | None = None
    # Where this body ranked in its own camera's crowd by height, and how closely that agrees
    # with the query. Reported so a cross-camera match can be read rather than just trusted.
    stature_percentile: int | None = None
    stature_agreement: float | None = None
    attribute_agreement: float | None = None
    attribute_matches: list[str] = Field(default_factory=list)
    attribute_conflicts: list[str] = Field(default_factory=list)
    attribute_comparable_count: int = 0
    attribute_match_count: int = 0
    attribute_conflict_count: int = 0
    attribute_evidence_weight: float | None = None
    attribute_conflict_weight: float | None = None
    # Face evidence is optional: None also covers uncertainty/unverified query identity. True
    # gets the highest rank; measured False conflicts below the configured hard gate are omitted.
    face_similarity: float | None = None
    face_match: bool | None = None
    face_query_quality: float | None = None
    face_candidate_quality: float | None = None
    face_reliability: float | None = None
    face_query_identity_verified: bool | None = None
    face_candidate_identity_verified: bool | None = None
    face_candidate_source_crop_id: uuid.UUID | None = None
    # Backend-owned explanation of the final ordering.  This is deliberately a score, not a
    # probability: calibration has not yet shown that 0.7 means a 70% identity likelihood.
    fusion_score: float | None = None
    evidence_level: str | None = None
    decision_reason: str | None = None
    # Optional estimate from an explicitly configured cross-camera body-score logistic fit.
    # Not a fused probability, and absent for same/unknown cameras or missing calibration.
    calibrated_match_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    # A match stands for a visit, not a frame: how many frames it merged and when it ran.
    frame_count: int = 1
    first_seen: datetime | None = None
    last_seen: datetime | None = None
    # Internal, identity-checked members only; never accept/expose a guessed camera track.
    occurrence_crop_ids: list[uuid.UUID] = Field(default_factory=list, exclude=True)


class ReidFaceCoverage(BaseModel):
    """Per-request face work before final admission, not a global model health claim."""

    status: Literal[
        "disabled",
        "unavailable",
        "no_candidates",
        "query_unavailable",
        "candidate_unavailable",
        "compared",
        "error",
    ] = "no_candidates"
    query_face_found: bool = False
    query_face_quality: float | None = None
    query_identity_verified: bool = False
    query_attempted_count: int = 0
    candidate_attempted_count: int = 0
    shortlist_count: int = 0
    compared_count: int = 0
    borrowed_candidate_count: int = 0
    hard_match_count: int = 0
    hard_conflict_count: int = 0
    query_absence_reasons: dict[str, int] = Field(default_factory=dict)
    candidate_absence_reasons: dict[str, int] = Field(default_factory=dict)


class ReidSearchResponse(BaseModel):
    items: list[ReidMatchItem]
    model: str
    min_score: float
    collapse_window_seconds: float = 0.0
    query_mode: str = "single_frame"
    query_frame_count: int = 1
    face_coverage: ReidFaceCoverage = Field(default_factory=ReidFaceCoverage)


class ReidCameraLink(BaseModel):
    """The likeliest appearance of this person at one other camera.

    Not a match: no threshold decides whether it is returned. It answers "if they went there,
    which one were they" and leaves the judgement to whoever is looking, which is the only
    honest thing to do when the deployment has insufficient identity evidence. Similarity and
    the reference chance ceiling alone are not calibrated same-person probabilities.
    """

    track_id: uuid.UUID | None = None
    first_seen: datetime | None = None
    last_seen: datetime | None = None
    track_anchor_crop_id: uuid.UUID | None = None
    cover_crop_url: str | None = None
    camera_id: uuid.UUID | None = None
    camera_name: str | None = None
    location_name: str | None = None
    crop_id: uuid.UUID
    crop_url: str | None = None
    # A manual label ("this crop is <person>"), not an identity confirmation: the console shows
    # it as "needs verification", same as elsewhere a name accompanies a ReID score.
    person_id: uuid.UUID | None = None
    person_name: str | None = None
    person_is_vip: bool | None = None
    calibrated_match_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    # How closely this candidate's height rank matches the query's, 1 identical and 0 fifty
    # percentile points apart. None when either side's height could not be measured.
    stature_agreement: float | None = None
    attribute_agreement: float | None = None
    attribute_matches: list[str] = Field(default_factory=list)
    attribute_conflicts: list[str] = Field(default_factory=list)
    attribute_comparable_count: int = 0
    attribute_match_count: int = 0
    attribute_conflict_count: int = 0
    attribute_evidence_weight: float | None = None
    attribute_conflict_weight: float | None = None
    face_similarity: float | None = None
    face_match: bool | None = None
    face_query_quality: float | None = None
    face_candidate_quality: float | None = None
    face_reliability: float | None = None
    face_query_identity_verified: bool | None = None
    face_candidate_identity_verified: bool | None = None
    face_candidate_source_crop_id: uuid.UUID | None = None
    fusion_score: float | None = None
    evidence_level: str | None = None
    decision_reason: str | None = None
    score: float
    captured_at: datetime | None = None
    # True when the score is out of reach of coincidence, measured against pairs that cannot be
    # the same person. False means "this is the best there is", not "this is them".
    beats_chance: bool


class ReidCandidatePoolCoverage(BaseModel):
    """Hits after retrieval and before face/attribute ranking. The indexed camera count is
    site-wide for the active model, even for a time- or camera-restricted query. The legacy
    global-pool path may be truncated; marked galleries retrieve independently per camera.
    """

    raw_hit_count: int = Field(default=0, ge=0)
    hit_camera_count: int = Field(default=0, ge=0)
    indexed_camera_count: int | None = Field(default=None, ge=0)
    pool_limit: int = Field(default=0, ge=0)
    # A Milvus hit can outlive its SQL crop row after cleanup or a partial rebuild.  Keep this
    # explicit so callers do not mistake an unresolvable hit for a negative identity result.
    sql_row_missing_count: int = Field(default=0, ge=0)
    possibly_truncated: bool = False


class ReidLinkResponse(BaseModel):
    crop_id: uuid.UUID
    camera_id: uuid.UUID | None = None
    camera_name: str | None = None
    captured_at: datetime | None = None
    links: list[ReidCameraLink]
    chance_ceiling: float
    query_mode: str = "single_frame"
    query_frame_count: int = 1
    face_coverage: ReidFaceCoverage = Field(default_factory=ReidFaceCoverage)
    candidate_coverage: ReidCandidatePoolCoverage = Field(default_factory=ReidCandidatePoolCoverage)


class ReidStatusResponse(BaseModel):
    # `enabled` keeps its original meaning: the feature is configured. `ready` is the honest
    # bit: the ReID service answered a live health probe with a matching model identity AND
    # Milvus answered a bounded connect. A fresh process against an unreachable Milvus is
    # not ready, whatever the configuration says.
    enabled: bool
    ready: bool = False
    reid_service_ok: bool = False
    milvus_configured: bool = False
    milvus_ok: bool = False
    milvus_in_cooldown: bool = False
    last_error: str | None = None
    service_url: str | None = None
    model: str
    checkpoint_revision: str = ""
    embedding_dim: int
    preprocess_version: str = ""
    milvus_namespace: str = ""
    index_fingerprint: str = ""
    indexed_crops: int
    pending_crops: int
    min_score: float
    min_score_cross_camera: float = 0.0
    attribute_filter_enabled: bool = False
    attribute_min_confidence: float = 0.0
    attribute_hard_conflicts: int = 0
    attribute_hard_confidence: float = 0.0
    attribute_full_weight: float = 0.0
    attribute_hard_filter_window_hours: float = 0.0
    face_priority_enabled: bool = False
    face_priority_ready: bool = False
    face_priority_error: str | None = None
    face_provider: str = ""
    face_model: str = ""
    face_device: str = ""
    face_candidate_limit: int = 0
    face_min_quality: float = 0.0
    face_strong_reliability: float = 0.0
    face_rescue_min_body_score: float = 0.0


class ReidRebuildResponse(BaseModel):
    requested: int
    seen: int
    indexed: int
    # seen == indexed + skipped + failed + unprocessed: files gone, embed/index failures,
    # and crops never reached because the batch loop aborted, counted separately.
    skipped: int
    failed: int = 0
    unprocessed: int = 0
    errors: list[str]


class ReidReviewRequest(BaseModel):
    candidate_crop_id: uuid.UUID
    state: Literal["confirmed", "pending", "withdrawn"]
    note: str = Field(default="", max_length=500)
    evidence: ReidEvidenceSnapshot | None = None
