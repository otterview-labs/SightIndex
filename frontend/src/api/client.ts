import { api, jsonBody, queryString } from "./http";
import type {
  ChatRequest,
  ChatResponse,
  CountingLineConfig,
  FaceDiagnosticResponse,
  FaceEmbeddingRead,
  FaceRecognitionRebuildResponse,
  FaceRecognitionResponse,
  ImageRead,
  ImageVideoPosition,
  IndexRebuildResponse,
  ObservationIndexResponse,
  Person,
  PersonCreate,
  PersonUpdate,
  PersonVisitStats,
  RequestBody,
  PersonCropRead,
  PersonTrajectoryResponse,
  ReidRebuildResponse,
  ReidFeedbackRead,
  ReidFeedbackUpsert,
  ReidLinkResponse,
  ReidSearchResponse,
  ReidStatusResponse,
  SearchResponse,
  SemanticSearchRequest,
  SemanticSearchResponse,
  SemanticSearchStatus,
  StreamActionResponse,
  VideoProcessResponse,
  VideoPlaybackRead,
  VideoStream,
  VideoStreamCreate,
  VisualSearchRequest,
} from "./types";

// Older capture servers can mark their SPA entry with data-capture-api="legacy".
export const legacyCaptureApi =
  typeof document !== "undefined" && document.documentElement?.dataset?.captureApi === "legacy";

export interface StreamCounts {
  stream_id: string;
  stream_name: string;
  counting_event_count: number;
  total_counting_event_count: number;
  start_time: string | null;
  end_time: string | null;
}

export interface MediaCounts {
  image_with_crops_count: number;
  person_crop_count: number;
}

export const streams = {
  list: () => api<VideoStream[]>("/api/streams"),
  create: (payload: RequestBody<VideoStreamCreate, "name" | "stream_url">) =>
    api<VideoStream>("/api/streams", jsonBody(payload)),
  remove: (id: string) =>
    api<unknown>(`/api/streams/${id}`, { method: "DELETE" }),
  start: (id: string) =>
    api<StreamActionResponse>(`/api/streams/${id}/start`, { method: "POST" }),
  stop: (id: string) =>
    api<StreamActionResponse>(`/api/streams/${id}/stop`, { method: "POST" }),
  counts: (id: string) => api<StreamCounts>(`/api/streams/${id}/counts`),
  snapshot: (id: string) =>
    api<ImageRead>(`/api/streams/${id}/snapshot`, { method: "POST" }),
  saveCountingLine: (id: string, countingLine: CountingLineConfig | null) =>
    api<VideoStream>(`/api/streams/${id}/counting-line`, {
      method: "PATCH",
      body: JSON.stringify({ counting_line: countingLine }),
    }),
};

export const images = {
  listWithCrops: (limit = 60, offset = 0) =>
    api<ImageRead[]>(`/api/images${queryString({ limit, offset, has_crops: true })}`),
  get: (id: string) => api<ImageRead>(`/api/images/${id}`),
  playback: (id: string, signal?: AbortSignal) =>
    api<VideoPlaybackRead>(`/api/images/${encodeURIComponent(id)}/playback`, { signal }),
  process: (id: string) =>
    api<PersonCropRead[]>(`/api/images/${id}/process`, { method: "POST" }),
  upload: (body: FormData) =>
    api<ImageRead>("/api/images/upload", { method: "POST", body }),
};

export const crops = {
  list: (limit = 80, offset = 0) =>
    api<PersonCropRead[]>(`/api/person-crops${queryString({ limit, offset })}`),
  get: (cropId: string) => api<PersonCropRead>(`/api/person-crops/${cropId}`),
  playback: (cropId: string, signal?: AbortSignal) =>
    api<VideoPlaybackRead>(`/api/person-crops/${encodeURIComponent(cropId)}/playback`, { signal }),
};

export const media = {
  counts: () => api<MediaCounts>("/api/media/counts"),
};

export const videos = {
  upload: (
    body: FormData,
    params: Record<string, string | number | boolean | undefined>,
  ) =>
    api<VideoProcessResponse>(`/api/videos/upload${queryString(params)}`, {
      method: "POST",
      body,
    }),
  position: (imageId: string) =>
    api<ImageVideoPosition>(`/api/images/${encodeURIComponent(imageId)}/video-position`),
};

export const search = {
  semanticStatus: () => api<SemanticSearchStatus>("/api/search/semantic/status"),
  semanticImages: (payload: SemanticSearchRequest) =>
    api<SearchResponse>("/api/search/images", jsonBody(payload)),
  semanticPersonCrops: (payload: SemanticSearchRequest) =>
    api<SemanticSearchResponse>("/api/search/semantic/person-crops", jsonBody(payload)),
  personCrops: (payload: RequestBody<VisualSearchRequest, "query">) =>
    api<SearchResponse>("/api/search/person-crops", jsonBody(payload)),
  observations: (params: URLSearchParams, signal?: AbortSignal) =>
    api<ObservationIndexResponse>(
      `/api/search/observations?${params.toString()}`,
      { signal },
    ),
  trackMembers: (trackId: string, signal?: AbortSignal) =>
    api<ObservationIndexResponse>(`/api/search/tracks/${encodeURIComponent(trackId)}/members`, { signal }),
  rebuildObservations: (limit = 500) =>
    api<IndexRebuildResponse>(
      `/api/search/observations/rebuild${queryString({ limit })}`,
      {
        method: "POST",
      },
    ),
};

export interface AttributeBackfillResult {
  requested: number;
  force: boolean;
  seen: number;
  updated: number;
  errors: string[];
}

export const attributes = {
  backfillCrops: (limit = 50, force = true) =>
    api<AttributeBackfillResult>(
      `/api/attributes/person-crops/backfill${queryString({ limit, force })}`,
      { method: "POST" },
    ),
};

export const persons = {
  list: (limit?: number) =>
    api<Person[]>(`/api/persons${queryString({ limit })}`),
  create: (payload: RequestBody<PersonCreate, "name">) =>
    api<Person>("/api/persons", jsonBody(payload)),
  setVip: (personId: string, isVip: boolean) =>
    api<Person>(`/api/persons/${personId}`, {
      method: "PATCH",
      body: JSON.stringify({ is_vip: isVip } satisfies PersonUpdate),
    }),
  visitStats: (personId: string) =>
    api<PersonVisitStats>(`/api/persons/${personId}/visit-stats`),
  faces: (personId: string) =>
    api<FaceEmbeddingRead[]>(`/api/persons/${personId}/faces`),
  addFace: (personId: string, body: FormData) =>
    api<FaceEmbeddingRead>(`/api/persons/${personId}/faces`, {
      method: "POST",
      body,
    }),
  enrollFromCrop: (personId: string, cropId: string) =>
    api<FaceEmbeddingRead>(
      `/api/persons/${personId}/faces/from-crop/${cropId}`,
      {
        method: "POST",
      },
    ),
  // Labelling a crop needs no face, so it works with face recognition switched off.
  labelledCrops: (personId: string) =>
    api<PersonCropRead[]>(`/api/persons/${personId}/crops`),
  labelCrop: (personId: string, cropId: string) =>
    api<PersonCropRead>(`/api/persons/${personId}/crops/${cropId}`, {
      method: "POST",
    }),
  unlabelCrop: (personId: string, cropId: string) =>
    api<PersonCropRead>(`/api/persons/${personId}/crops/${cropId}`, {
      method: "DELETE",
    }),
  trajectory: (personId: string, mode: string, signal?: AbortSignal) =>
    api<PersonTrajectoryResponse>(
      `/api/persons/${personId}/trajectory${queryString({
        limit: 100,
        mode,
        backfill_missing: false,
      })}`,
      { signal },
    ),
};

export const face = {
  recognize: (body: FormData, threshold: number) =>
    api<FaceRecognitionResponse>(
      `/api/face/recognize${queryString({ threshold })}`,
      {
        method: "POST",
        body,
      },
    ),
  diagnostics: (limit: number) =>
    api<FaceDiagnosticResponse>(
      `/api/face/diagnostics/recent${queryString({ limit })}`,
    ),
  diagnosticsForCrops: (cropIds: string[], signal?: AbortSignal) =>
    api<FaceDiagnosticResponse>("/api/face/diagnostics/crops", {
      ...jsonBody({ crop_ids: cropIds }),
      signal,
    }),
  rebuildRecognition: (limit = 1000) =>
    api<FaceRecognitionRebuildResponse>(
      `/api/face/index/rebuild${queryString({ limit })}`,
      {
        method: "POST",
      },
    ),
};

export interface ReidRegionResult { width: number; height: number; boxes: number[][] }
export type ReidScopeParams = { camera_id?: string; start_time?: string; end_time?: string };

export const reid = {
  regions: (file: File, signal: AbortSignal) => {
    const body = new FormData();
    body.set("file", file);
    return api<ReidRegionResult>("/api/reid/query-regions", { method: "POST", body, signal });
  },
  status: () => api<ReidStatusResponse>("/api/reid/status"),
  feedback: (queryCropId: string) =>
    api<ReidFeedbackRead[]>(
      `/api/reid/feedback${queryString({ query_crop_id: queryCropId })}`,
    ),
  saveFeedback: (
    payload: RequestBody<
      ReidFeedbackUpsert,
      "query_crop_id" | "candidate_crop_id" | "same_person"
    >,
  ) =>
    api<ReidFeedbackRead>("/api/reid/feedback", {
      method: "PUT",
      body: JSON.stringify(payload),
    }),
  search: (body: FormData, topK?: number, signal?: AbortSignal, scope: ReidScopeParams = {}) =>
    api<ReidSearchResponse>(`/api/reid/search${queryString({ top_k: topK, ...scope })}`, {
      method: "POST",
      body,
      signal,
    }),
  // Best candidate at each other camera, whatever its score -- ranking, not a verdict.
  links: (cropId: string, scope: ReidScopeParams = {}) =>
    api<ReidLinkResponse>(`/api/reid/crops/${cropId}/links${queryString(scope)}`, { method: "POST" }),
  similarToCrop: (cropId: string, topK?: number, scope: ReidScopeParams = {}) =>
    api<ReidSearchResponse>(
      `/api/reid/crops/${cropId}/similar${queryString({ top_k: topK, ...scope })}`,
      { method: "POST" },
    ),
  rebuild: (limit = 200) =>
    api<ReidRebuildResponse>(`/api/reid/index/rebuild${queryString({ limit })}`, {
      method: "POST",
    }),
};

export const chat = {
  ask: (payload: ChatRequest) =>
    api<ChatResponse>("/api/chat", jsonBody(payload)),
};
