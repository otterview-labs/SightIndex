<script setup lang="ts">
import { PUBLIC_DEMO } from "@/demo";
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from "vue";
import { RouterLink, useRoute } from "vue-router";

import { face as faceApi, legacyCaptureApi, persons as personsApi, search as searchApi } from "@/api/client";
import type { FaceDiagnosticItem, ObservationIndexItem } from "@/api/types";
import FaceBoxThumb from "@/components/FaceBoxThumb.vue";
import ObservationReview from "@/components/ObservationReview.vue";
import PersonSelect from "@/components/PersonSelect.vue";
import VideoPlaybackButton from "@/components/VideoPlaybackButton.vue";
import { usePersons } from "@/composables/usePersons";
import { useToast } from "@/composables/useToast";
import { fmtTime, formatScore, shortId, shortText } from "@/utils/format";

const LABEL_KEYS = [
  "上衣颜色",
  "下装颜色",
  // Read off the pose keypoints rather than a VLM, so unlike the rest of this list they carry a
  // value on most rows. Placed next to the colours because they describe the same garment.
  "袖长",
  "裤长",
  "朝向",
  "身高",
  "背包",
  "帽子",
  "眼镜",
  "拿手机",
  "抽烟",
  "跌倒",
  "打架",
] as const;

const VERDICT_TEXT: Record<string, string> = {
  known: "已命中",
  unknown: "疑似",
  no_face: "无脸",
  error: "错误",
};

const route = useRoute();
const { showError, toast } = useToast();
const { persons, activePersonId, activePersonName, refresh: refreshPersons } = usePersons();

const items = ref<ObservationIndexItem[]>([]);
const reviewing = ref<{row: ObservationIndexItem; tab: "reid" | "nearby"} | null>(null);
let reviewTrigger: HTMLElement | null = null;
function openReview(row: ObservationIndexItem, tab: "reid" | "nearby", event: Event) {
  reviewTrigger = event.currentTarget as HTMLElement;
  reviewing.value = {row,tab};
}
async function closeReview() {
  reviewing.value = null;
  await nextTick();
  reviewTrigger?.focus({preventScroll:true});
  reviewTrigger = null;
}
const diagnostics = ref(new Map<string, FaceDiagnosticItem>());
const diagnosticsStatus = ref("");
const diagnosing = ref(false);
const total = ref(0);
const offset = ref(0);
const limit = ref(50);
const status = ref("未加载");
const loading = ref(false);
const firstImageMs = ref<number | null>(null);
const failedImages = ref(0);
let pageLoadStarted = performance.now();
const measuredImages = new Set<string>();
function recordImageLoad(cropId: string, metric: { status: "loaded" | "failed" }) {
  if (measuredImages.has(cropId)) return;
  measuredImages.add(cropId);
  if (metric.status === "loaded" && firstImageMs.value === null) {
    firstImageMs.value = Math.round(performance.now() - pageLoadStarted);
  }
  if (metric.status === "failed") failedImages.value++;
}
const rebuilding = ref(false);
const busyCrop = ref<string | null>(null);
const newPersonName = ref("");
const creatingPerson = ref(false);

const query = ref("");
const startTime = ref("");
const endTime = ref("");
const groupByTrack = ref(true);
const expandedTracks = ref(new Map<string, ObservationIndexItem[]>());
const loadingTracks = ref(new Set<string>());
async function expandTrack(trackId: string) {
  if (expandedTracks.value.has(trackId) || loadingTracks.value.has(trackId)) return;
  loadingTracks.value.add(trackId);
  try {
    const result = await searchApi.trackMembers(trackId, loadController?.signal);
    expandedTracks.value.set(trackId, result.items);
  } catch (error) { showError(error); }
  finally { loadingTracks.value.delete(trackId); }
}
const onlyNamed = ref(false);
const onlyLabeled = ref(false);
const onlyFaceVector = ref(false);
const onlyVlVector = ref(false);

const scopedPersonId = computed(() =>
  typeof route.query.person_id === "string" ? route.query.person_id : "",
);
const scopedCropId = computed(() =>
  typeof route.query.crop_id === "string" ? route.query.crop_id : "",
);
const scopedPerson = computed(() =>
  persons.value.find((person) => person.id === scopedPersonId.value),
);
const scopeLabel = computed(() => {
  if (scopedCropId.value) return "来源观察记录";
  if (scopedPersonId.value) return scopedPerson.value?.name || "指定人员";
  return "观察表";
});

const canPrev = computed(() => offset.value > 0);
const canNext = computed(() => offset.value + limit.value < total.value);

function buildParams(): URLSearchParams {
  const params = new URLSearchParams({
    limit: String(limit.value),
    offset: String(offset.value),
  });
  if (!legacyCaptureApi) params.set("group_by_track", String(groupByTrack.value && !scopedCropId.value));
  if (scopedCropId.value) {
    params.set("crop_id", scopedCropId.value);
    return params;
  }
  if (scopedPersonId.value) params.set("person_id", scopedPersonId.value);
  if (query.value.trim()) params.set("query", query.value.trim());
  if (startTime.value) params.set("start_time", new Date(startTime.value).toISOString());
  if (endTime.value) params.set("end_time", new Date(endTime.value).toISOString());
  if (onlyNamed.value) params.set("only_named", "true");
  if (onlyLabeled.value) params.set("only_labeled", "true");
  if (onlyFaceVector.value) params.set("only_face_vector", "true");
  if (onlyVlVector.value) params.set("only_vl_vector", "true");
  return params;
}

let loadSequence = 0;
let loadController: AbortController | null = null;

async function loadDiagnostics(cropIds: string[], sequence: number, signal: AbortSignal) {
  diagnosticsStatus.value = cropIds.length ? "人脸诊断加载中" : "";
  try {
    for (let start = 0; start < cropIds.length; start += 100) {
      if (sequence !== loadSequence || signal.aborted) return;
      const result = await faceApi.diagnosticsForCrops(cropIds.slice(start, start + 100), signal);
      if (sequence !== loadSequence || signal.aborted) return;
      diagnostics.value = new Map([
        ...diagnostics.value,
        ...(result.items ?? []).map((item) => [String(item.crop_id), item] as const),
      ]);
      diagnosticsStatus.value = `人脸诊断 ${diagnostics.value.size}/${cropIds.length}`;
    }
  } catch (error) {
    if (sequence !== loadSequence || signal.aborted) return;
    console.warn("observation diagnostics unavailable", error);
    diagnosticsStatus.value = "人脸诊断暂不可用，表格查询不受影响";
  }
}

async function load(resetOffset = false) {
  if (!scopedCropId.value && startTime.value && endTime.value && startTime.value > endTime.value) {
    showError(new Error("开始时间不能晚于结束时间"));
    return;
  }
  const sequence = ++loadSequence;
  loadController?.abort();
  const controller = new AbortController();
  loadController = controller;
  if (resetOffset) offset.value = 0;
  loading.value = true;
  pageLoadStarted = performance.now();
  firstImageMs.value = null;
  failedImages.value = 0;
  measuredImages.clear();
  status.value = "加载中";
  diagnostics.value = new Map();
  diagnosticsStatus.value = "";
  diagnosing.value = false;
  try {
    const data = await searchApi.observations(buildParams(), controller.signal);
    if (sequence !== loadSequence || controller.signal.aborted) return;
    offset.value = data.offset ?? 0;
    limit.value = data.limit ?? limit.value;
    total.value = data.total ?? 0;
    items.value = data.items ?? [];
    expandedTracks.value.clear();
    const start = total.value ? offset.value + 1 : 0;
    const end = Math.min(offset.value + items.value.length, total.value);
    status.value = `${start}-${end} / ${total.value}`;

  } catch (error) {
    if (sequence !== loadSequence || controller.signal.aborted) return;
    status.value = "加载失败";
    items.value = [];
    total.value = 0;
    showError(error);
  } finally {
    if (sequence === loadSequence) loading.value = false;
  }
}

async function diagnosePage() {
  const signal = loadController?.signal;
  if (!signal || signal.aborted || diagnosing.value || loading.value) return;
  const ids = items.value.flatMap((item) => item.crop_id ? [item.crop_id] : []);
  if (!ids.length) return;
  const sequence = loadSequence;
  diagnosing.value = true;
  try {
    await loadDiagnostics(ids, sequence, signal);
  } finally {
    if (sequence === loadSequence) diagnosing.value = false;
  }
}

onBeforeUnmount(() => {
  loadSequence++;
  loadController?.abort();
});

function diagnosticFor(item: ObservationIndexItem) {
  return diagnostics.value.get(String(item.crop_id));
}

function labelsOf(item: ObservationIndexItem) {
  const labels = item.labels_zh as Record<string, unknown> | null | undefined;
  if (!labels || typeof labels !== "object") return { known: [], unknown: [] };
  const present = LABEL_KEYS.filter(
    (key) => labels[key] !== undefined && labels[key] !== null && labels[key] !== "",
  ).map((key) => [key, String(labels[key])] as const);
  return {
    known: present.filter(([, value]) => value !== "未知"),
    unknown: present.filter(([, value]) => value === "未知"),
  };
}

// The unknown labels used to be reachable only by hovering for a tooltip, which is no way to
// read them and no way at all on a touchscreen.
const expandedLabels = ref(new Set<string>());

function toggleLabels(item: ObservationIndexItem) {
  const key = String(item.crop_id);
  const next = new Set(expandedLabels.value);
  next.has(key) ? next.delete(key) : next.add(key);
  expandedLabels.value = next;
}

function labelsExpanded(item: ObservationIndexItem) {
  return expandedLabels.value.has(String(item.crop_id));
}

function fileName(url: string | null | undefined) {
  // These are uuid.jpg. Printed in full they take a column's width and are still cut off, so
  // nobody could read one anyway -- the head identifies it well enough, and title has the rest.
  const name = url ? (url.split("/").pop() ?? url) : "";
  return name ? `${name.slice(0, 8)}…` : "-";
}

function vectorBadges(item: ObservationIndexItem) {
  return [
    item.has_face_embedding ? "人脸" : "",
    item.has_vl_embedding ? "图向量" : "",
    item.vl_embedding_model ? `VL ${shortText(item.vl_embedding_model, 18)}` : "",
    item.vl_embedding_dim ? `${item.vl_embedding_dim}d` : "",
  ].filter(Boolean);
}

function personParts(item: ObservationIndexItem) {
  return [
    item.person_name || "未关联人员",
    item.employee_no ? `工号 ${item.employee_no}` : "",
    item.department || "",
  ].filter(Boolean);
}

function placeParts(item: ObservationIndexItem) {
  return [
    item.location_name || item.camera_name || (item.camera_id ? `摄像头 ${shortId(item.camera_id)}` : ""),
    item.location_name && item.camera_name ? item.camera_name : "",
  ].filter(Boolean);
}

function faceState(item: ObservationIndexItem) {
  if (item.recognition_result_type === "known") return "已有识别记录";
  if (item.has_face_embedding) return "有人脸向量";
  if (item.recognition_result_type === "no_face") return "未检测到人脸";
  if (item.recognition_result_type === "unknown") return "未匹配人员";
  if (item.recognition_result_type === "error") return "识别失败";
  return "暂无人脸记录";
}

function resetFilters() {
  query.value = "";
  startTime.value = "";
  endTime.value = "";
  onlyNamed.value = false;
  onlyLabeled.value = false;
  onlyFaceVector.value = false;
  onlyVlVector.value = false;
  void load(true);
}

interface Suspect {
  verdict: string;
  headline: string;
  detail: string;
  confidence: "strong" | "weak";
  personId?: string | null;
  personName: string;
  scoreText: string;
}

function suspectOf(item: ObservationIndexItem): Suspect | null {
  const diagnostic = diagnosticFor(item);
  if (!diagnostic) return null;
  const personName = diagnostic.top_person_name || "";
  if (!personName && diagnostic.verdict !== "no_face" && diagnostic.verdict !== "error") {
    return null;
  }
  const similarity =
    diagnostic.top_similarity === null || diagnostic.top_similarity === undefined
      ? null
      : Number(diagnostic.top_similarity);
  const threshold = Number(diagnostic.threshold || 0);
  const scoreText = similarity === null ? "-" : similarity.toFixed(3);
  const detText =
    diagnostic.detection_score === null || diagnostic.detection_score === undefined
      ? "-"
      : Number(diagnostic.detection_score).toFixed(3);
  return {
    verdict: VERDICT_TEXT[diagnostic.verdict] ?? "诊断",
    headline: personName || diagnostic.reason || "-",
    detail: `sim ${scoreText} / det ${detText} / 阈值 ${threshold.toFixed(2)}`,
    confidence: similarity !== null && similarity >= threshold ? "strong" : "weak",
    personId: diagnostic.top_person_id,
    personName,
    scoreText,
  };
}

async function createPerson() {
  const name = newPersonName.value.trim();
  if (!name) {
    toast("请输入新人姓名");
    return;
  }
  creatingPerson.value = true;
  try {
    const person = await personsApi.create({ name });
    activePersonId.value = person.id;
    newPersonName.value = "";
    await refreshPersons();
    toast(`已新增 ${person.name}`);
  } catch (error) {
    showError(error);
  } finally {
    creatingPerson.value = false;
  }
}

async function enrollCrop(item: ObservationIndexItem) {
  const personId = activePersonId.value;
  if (!personId) {
    toast("请先选择入库人员");
    return;
  }
  if (!item.crop_id) {
    toast("这条记录没有 crop_id");
    return;
  }
  if (!window.confirm(`把这张裁剪图补入 ${activePersonName.value} 的人脸库？`)) return;
  busyCrop.value = item.crop_id;
  try {
    await personsApi.enrollFromCrop(personId, item.crop_id);
    toast(`已补入 ${activePersonName.value} 人脸库`);
    await load(false);
  } catch (error) {
    showError(error);
  } finally {
    busyCrop.value = null;
  }
}

async function labelCrop(item: ObservationIndexItem) {
  const personId = activePersonId.value;
  if (!personId) {
    toast("请先选择人员");
    return;
  }
  if (!item.crop_id) {
    toast("这条记录没有 crop_id");
    return;
  }
  if (!window.confirm(`把这张人体裁剪标记为 ${activePersonName.value}？将作为 ReID 底图。`)) return;
  busyCrop.value = item.crop_id;
  try {
    await personsApi.labelCrop(personId, item.crop_id);
    toast(`已标记为 ${activePersonName.value}`);
    await load(false);
  } catch (error) {
    showError(error);
  } finally {
    busyCrop.value = null;
  }
}

async function unlabelCrop(item: ObservationIndexItem) {
  if (!item.crop_id || !item.person_id) return;
  if (!window.confirm(`取消 ${item.person_name || "该人员"} 在这张裁剪上的标记？`)) return;
  busyCrop.value = item.crop_id;
  try {
    await personsApi.unlabelCrop(item.person_id, item.crop_id);
    toast("已取消标记");
    await load(false);
  } catch (error) {
    showError(error);
  } finally {
    busyCrop.value = null;
  }
}

async function confirmSuspect(item: ObservationIndexItem, suspect: Suspect) {
  if (!item.crop_id || !suspect.personId) {
    toast("缺少疑似人员或 crop_id");
    return;
  }
  const label = suspect.personName || "疑似人员";
  if (!window.confirm(`确认把这条疑似 ${label}（sim ${suspect.scoreText}）的裁剪图入库并打姓名标签？`)) {
    return;
  }
  busyCrop.value = item.crop_id;
  try {
    await personsApi.enrollFromCrop(suspect.personId, item.crop_id);
    activePersonId.value = suspect.personId;
    toast(`已确认入库 ${label}`);
    await load(false);
  } catch (error) {
    showError(error);
  } finally {
    busyCrop.value = null;
  }
}

async function rebuild() {
  rebuilding.value = true;
  status.value = "重建中";
  try {
    const result = await searchApi.rebuildObservations(500);
    toast(`已重建 ${result.indexed ?? 0}/${result.seen ?? 0}`);
    await load(true);
  } catch (error) {
    showError(error);
  } finally {
    rebuilding.value = false;
  }
}

function prevPage() {
  offset.value = Math.max(0, offset.value - limit.value);
  void load();
}

function nextPage() {
  if (!canNext.value) return;
  offset.value += limit.value;
  void load();
}

watch([scopedPersonId, scopedCropId], () => {
  if (route.name === "observations") void load(true);
});

onMounted(() => {
  void refreshPersons().catch(showError);
  void load(true);
});
</script>

<template>
  <main class="page-workspace page-shell observation-workspace">
    <Teleport to="#page-actions">
      <button class="button ghost" type="button" :disabled="loading" @click="load(false)">
        {{ loading ? "刷新中" : "刷新" }}
      </button>
    </Teleport>

    <section class="observation-shell" aria-labelledby="observationTitle">
      <div class="observation-head page-header desk-heading">
        <div class="observation-heading-copy desk-title">
          <h1 id="observationTitle">{{ scopeLabel }}</h1>
          <p v-if="scopedPersonId && !scopedCropId">
            仅查看此人的记录<span v-if="scopedPerson?.employee_no"> · 工号 {{ scopedPerson.employee_no }}</span>
          </p>
          <p v-else-if="!scopedCropId">按拍摄时间查看来源画面，核对人物与机位。</p>
        </div>
        <div v-if="scopedPersonId || scopedCropId" class="observation-scope-links">
          <RouterLink v-if="route.query.from === 'chat'" :to="{ name: 'chat' }">← 返回问图</RouterLink>
          <RouterLink
            v-if="route.query.from === 'faces' && scopedPersonId"
            :to="{ name: 'faces', query: { person_id: scopedPersonId } }"
          >← 返回人员库</RouterLink>
          <RouterLink :to="{ name: 'observations' }">查看全部观察记录</RouterLink>
        </div>
      </div>

      <form v-if="!scopedCropId" class="observation-filters" @submit.prevent="load(true)">
        <div class="observation-quick-filter">
          <label>
            筛选记录
            <input v-model="query" placeholder="姓名、工号、衣着或摄像头" />
          </label>
          <button class="button primary" type="submit">查询</button>
          <button class="button ghost" type="button" @click="resetFilters">重置</button>
        </div>
        <details class="observation-advanced">
          <summary>时间、标签和向量筛选</summary>
          <div class="observation-advanced-fields">
            <label>开始时间 <input v-model="startTime" type="datetime-local" /></label>
            <label>结束时间 <input v-model="endTime" type="datetime-local" /></label>
            <label>
              每页
              <select v-model.number="limit">
                <option :value="50">50</option>
                <option :value="100">100</option>
                <option :value="200">200</option>
                <option :value="500">500</option>
              </select>
            </label>
            <div class="filter-toggles">
              <label v-if="!legacyCaptureApi" class="filter-toggle"><input v-model="groupByTrack" type="checkbox" />按一次出现展示</label>
              <label class="filter-toggle"><input v-model="onlyNamed" type="checkbox" />仅有姓名</label>
              <label class="filter-toggle"><input v-model="onlyLabeled" type="checkbox" />仅有标签</label>
              <label class="filter-toggle"><input v-model="onlyFaceVector" type="checkbox" />人脸向量</label>
              <label class="filter-toggle"><input v-model="onlyVlVector" type="checkbox" />图向量</label>
            </div>
          </div>
        </details>
      </form>

      <div class="observation-results-bar">
        <div role="status">
          <strong>{{ loading ? "正在加载记录…" : status === "加载失败" ? status : `${total.toLocaleString()} 条记录` }}</strong>
          <span v-if="total && !loading"> · 本页 {{ offset + 1 }}–{{ offset + items.length }}</span>
        </div>
        <div class="observation-diagnostics">
          <span v-if="firstImageMs !== null">首图 {{ firstImageMs }}ms</span>
          <span v-if="failedImages" role="status">{{ failedImages }} 张图片加载失败，结果仍可核对</span>
          <span v-if="diagnosticsStatus" role="status">{{ diagnosticsStatus }}</span>
          <button
            class="button ghost"
            type="button"
            v-if="!PUBLIC_DEMO"
            :disabled="loading || diagnosing || !items.length"
            @click="diagnosePage"
          >{{ diagnosing ? "诊断中…" : "诊断本页人脸" }}</button>
        </div>
        <details v-if="!PUBLIC_DEMO" class="observation-maintenance">
          <summary>人员入库与索引维护</summary>
          <div class="observation-actions">
            <label class="observation-person-select">
              入库人员
              <PersonSelect v-model="activePersonId" :persons="persons" />
            </label>
            <form class="observation-person-create" @submit.prevent="createPerson">
              <label>
                新人姓名
                <input v-model="newPersonName" placeholder="输入姓名" autocomplete="off" required />
              </label>
              <button class="mini-button primary" type="submit" :disabled="creatingPerson">
                {{ creatingPerson ? "新增中" : "新增" }}
              </button>
            </form>
            <button class="button ghost" type="button" :disabled="rebuilding" @click="rebuild">
              {{ rebuilding ? "重建中" : "重建最近 500" }}
            </button>
          </div>
        </details>
      </div>

      <div class="observation-table-wrap" tabindex="0" role="region" aria-label="观察记录表格">
        <table class="observation-table">
          <colgroup>
            <col class="observation-col-frame" />
            <col class="observation-col-person" />
            <col class="observation-col-place" />
            <col class="observation-col-face" />
            <col class="observation-col-actions" />
          </colgroup>
          <thead>
            <tr>
              <th scope="col">来源画面</th>
              <th scope="col">拍摄时间 / 人员</th>
              <th scope="col">位置 / 来源</th>
              <th scope="col">人脸记录</th>
              <th scope="col">操作</th>
            </tr>
          </thead>
          <tbody aria-live="polite">
            <tr v-if="loading">
              <td colspan="5" class="table-empty">正在加载记录…</td>
            </tr>
            <tr v-else-if="!items.length">
              <td colspan="5" class="table-empty">{{ status === "加载失败" ? "无法加载，请刷新重试。" : "暂无符合条件的观察记录" }}</td>
            </tr>
            <tr v-for="item in items" v-else :key="item.crop_id ?? item.image_id ?? ''">
              <td class="observation-frame-cell">
                <div class="observation-images">
                <FaceBoxThumb
                  :src="item.thumbnail_url || item.image_url || item.crop_url || ''"
                  alt="来源画面"
                  :preview-size="320"
                  @load-metric="recordImageLoad(item.crop_id, $event)"
                />
                <FaceBoxThumb v-if="item.crop_url && (item.image_url || item.thumbnail_url) && item.crop_url !== (item.thumbnail_url || item.image_url)" class="observation-person-thumb" :src="item.crop_url" alt="人体抓拍" :preview-size="320" />
                </div>
                <div class="observation-image-caption"><span>{{ item.camera_name || item.location_name || '未知机位' }}</span><time v-if="item.captured_at">{{ fmtTime(item.captured_at) }}</time></div>
              </td>
              <td class="observation-person-cell">
                <time v-if="item.first_seen || item.captured_at" class="observation-record-time" :datetime="item.first_seen || item.captured_at || undefined">{{ fmtTime(item.first_seen || item.captured_at) }}</time>
                <span v-else class="observation-record-time missing-time">拍摄时间未记录</span>
                <div v-if="item.track_id" class="table-sub">
                  至 {{ fmtTime(item.last_seen) }} · {{ item.member_crop_ids?.length || 0 }} 张抓拍
                  <span>{{ item.source_at ? '平台接收时间（另有源时刻）' : '平台接收时间（源时刻未知）' }}</span>
                </div>
                <div v-if="item.source_at" class="table-sub">源时刻 {{ fmtTime(item.source_at) }} · {{ item.source_time_basis }}</div>
                <details v-if="item.track_id" @toggle="($event.target as HTMLDetailsElement).open && expandTrack(item.track_id)">
                  <summary>展开本次出现的抓拍</summary>
                  <span v-if="loadingTracks.has(item.track_id)">加载中…</span>
                  <div v-for="member in expandedTracks.get(item.track_id) || []" :key="member.crop_id">
                    <FaceBoxThumb :src="member.crop_url || member.image_url || ''" alt="轨迹成员抓拍" :preview-size="320" />
                    <RouterLink :to="{ path: '/observations', query: { crop_id: member.crop_id } }">
                      {{ fmtTime(member.captured_at) }}
                      {{ member.crop_id === item.first_crop_id ? '首次' : '' }}
                      {{ member.crop_id === item.best_crop_id ? '最佳' : '' }}
                      {{ member.crop_id === item.last_crop_id ? '末次抓拍' : '' }}
                    </RouterLink>
                  </div>
                </details>
                <div class="observation-record-person">
                  {{ personParts(item)[0] }}
                  <span v-if="item.person_is_vip" class="badge vip-badge">VIP</span>
                </div>
                <div v-if="personParts(item).length > 1" class="table-sub">{{ personParts(item).slice(1).join(" · ") }}</div>
              </td>
              <td class="observation-place-cell">
                <div class="observation-record-place">{{ placeParts(item)[0] || "未记录位置" }}</div>
                <div v-if="placeParts(item)[1]" class="table-sub">{{ placeParts(item)[1] }}</div>
                <details class="observation-source">
                  <summary>记录详情</summary>
                  <div class="source-cell">
                    <code :title="item.crop_id || ''">crop {{ shortId(item.crop_id) }}</code>
                    <code v-if="item.person_id" :title="item.person_id">person {{ shortId(item.person_id) }}</code>
                    <code :title="item.image_url || ''">{{ fileName(item.image_url) }}</code>
                  </div>
                  <div v-if="vectorBadges(item).length" class="badge-row">
                    <span v-for="badge in vectorBadges(item)" :key="badge">{{ badge }}</span>
                  </div>
                  <div v-if="item.milvus_collection" class="table-sub">{{ shortText(item.milvus_collection, 28) }}</div>
                  <div v-if="labelsOf(item).known.length || labelsOf(item).unknown.length" class="observation-labels">
                    <span v-for="[key, value] in labelsOf(item).known" :key="key"><small>{{ key }}</small>{{ value }}</span>
                    <template v-if="labelsExpanded(item)">
                      <span v-for="[key, value] in labelsOf(item).unknown" :key="key" class="label-unknown">
                        <small>{{ key }}</small>{{ value }}
                      </span>
                    </template>
                    <button v-if="labelsOf(item).unknown.length" class="label-more" type="button" @click="toggleLabels(item)">
                      {{ labelsExpanded(item) ? "收起未知项" : `+${labelsOf(item).unknown.length} 项未知` }}
                    </button>
                  </div>
                </details>
              </td>
              <td class="observation-face-cell">
                <span class="observation-face-state" :class="{ 'has-face': item.has_face_embedding || item.recognition_result_type === 'known' }">
                  {{ faceState(item) }}
                </span>
                <div v-if="item.face_similarity != null" class="table-sub">相似度 {{ formatScore(item.face_similarity) }}</div>
                <FaceBoxThumb
                  v-if="diagnosticFor(item)?.face_bbox && item.crop_url"
                  :src="item.crop_url"
                  :face-box="diagnosticFor(item)?.face_bbox"
                  alt="人脸诊断裁剪"
                />
                <div v-if="suspectOf(item)" class="observation-suspect" :class="suspectOf(item)!.confidence">
                  <span>{{ suspectOf(item)!.verdict }}</span>
                  <strong>{{ suspectOf(item)!.headline }}</strong>
                  <small>{{ suspectOf(item)!.detail }}</small>
                  <button
                    v-if="suspectOf(item)!.personId && !item.person_id"
                    class="mini-button"
                    type="button"
                    :disabled="busyCrop === item.crop_id"
                    @click="confirmSuspect(item, suspectOf(item)!)"
                  >{{ busyCrop === item.crop_id ? "入库中" : "确认入库" }}</button>
                </div>
              </td>
              <td class="observation-actions-cell">
                <div class="observation-row-actions">
                  <RouterLink
                    v-if="item.person_id"
                    class="mini-link"
                    :to="{ path: '/faces', query: { person_id: item.person_id } }"
                  >
                    看轨迹
                  </RouterLink>
                  <button type="button" v-if="item.crop_id" class="mini-link" @click="openReview(item,'reid',$event)">用这张找人</button>
                  <button type="button" v-if="item.camera_id && item.captured_at" class="mini-link" @click="openReview(item,'nearby',$event)">前后画面</button>
                  <VideoPlaybackButton
                    v-if="!PUBLIC_DEMO && (item.crop_id || item.image_id)"
                    :crop-id="item.crop_id || undefined"
                    :image-id="item.crop_id ? undefined : item.image_id || undefined"
                  />
                  <details v-if="!PUBLIC_DEMO && item.crop_id" class="observation-row-more">
                    <summary>标记与入库</summary>
                    <div>
                      <button
                        class="mini-button primary"
                        type="button"
                        :title="activePersonId ? '' : '请先选择入库人员'"
                        :disabled="busyCrop === item.crop_id || !activePersonId"
                        @click="enrollCrop(item)"
                      >
                        {{ busyCrop === item.crop_id ? "入库中" : "入库" }}
                      </button>
                      <button
                        v-if="item.crop_id && !item.person_id"
                        class="mini-button"
                        type="button"
                        :disabled="busyCrop === item.crop_id || !activePersonId"
                        @click="labelCrop(item)"
                      >
                        标记人员
                      </button>
                      <button
                        v-if="item.crop_id && item.person_id"
                        class="mini-button"
                        type="button"
                        :disabled="busyCrop === item.crop_id"
                        @click="unlabelCrop(item)"
                      >
                        取消标记
                      </button>
                    </div>
                  </details>
                </div>
              </td>
            </tr>
          </tbody>
        </table>
      </div>

      <div class="observation-pager">
        <span v-if="total" class="page-position">第 {{ Math.floor(offset / limit) + 1 }} / {{ Math.ceil(total / limit) }} 页</span>
        <button class="button ghost" type="button" :disabled="!canPrev" @click="prevPage">
          上一页
        </button>
        <button class="button ghost" type="button" :disabled="!canNext" @click="nextPage">
          下一页
        </button>
      </div>
    </section>
    <ObservationReview v-if="reviewing" :row="reviewing.row" :initial="reviewing.tab" :samples="items" @close="closeReview" />
  </main>
</template>
