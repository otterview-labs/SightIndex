<script setup lang="ts">
import { PUBLIC_DEMO } from "@/demo";
import { isAttendanceQuery } from "@/utils/searchIntent";
import { computed, onMounted, ref, watch } from "vue";

import { useRoute, useRouter } from "vue-router";

import { attributes as attributesApi, search as searchApi } from "@/api/client";
import type { SearchFilters, SearchResultItem, SemanticSearchStatus } from "@/api/types";
import VehicleSearchPanel from "@/components/VehicleSearchPanel.vue";
import ImageSearchPanel from "@/components/ImageSearchPanel.vue";
import EmptyState from "@/components/EmptyState.vue";
import ConsoleIcon from "@/components/ConsoleIcon.vue";
import SearchResultCard from "@/components/SearchResultCard.vue";
import { useSummary } from "@/composables/useSummary";
import { useToast } from "@/composables/useToast";
import { DISPLAY_TIME_ZONE } from "@/utils/format";

const searchTabs = [
  {key:"text", label:"一句话搜图", icon:"spark"},
  {key:"image", label:"以图搜图", icon:"photo"},
  {key:"vehicle", label:"车辆观察", icon:"vehicle"},
] as const;
const searchTab = ref<"text" | "image" | "vehicle">("text");
const expandedPrompts = ref(false);
const compactGrid = ref(false);
const filterTray = ref<HTMLDetailsElement>();
const QUERY_CHIPS = PUBLIC_DEMO ? [{query:"深色",label:"深色"},{query:"浅色上衣",label:"浅色上衣"}] : [
  { query: "红衣戴帽的人", label: "红衣戴帽" },
  { query: "戴眼镜的人", label: "戴眼镜" },
  { query: "背包的人", label: "背包" },
  { query: "黑衣背包的人", label: "黑衣背包" },
  { query: "白衣戴眼镜的人", label: "白衣眼镜" },
  { query: "玩手机的人", label: "玩手机" },
  { query: "抽烟的人", label: "抽烟" },
  { query: "跌倒的人", label: "跌倒" },
  { query: "打架的人", label: "打架" },
];

const ATTRIBUTE_HINT = "衣服 / 背包 / 眼镜 / 抽烟 / 手机 / 跌倒 / 打架";

const { showError, toast } = useToast();
const { crops, imageTotal, cropTotal, runningCount, cameraOptions, refresh } = useSummary();

const route = useRoute();
const router = useRouter();
const applied = ref<{query:string;camera:string;cameraName:string;start:string;end:string} | null>(null);
function editApplied(field: string) {
  const a=applied.value;
  if (!a || searching.value) return;
  query.value=a.query; cameraId.value=a.camera; startTime.value=a.start; endTime.value=a.end;
  if (field !== "query" && filterTray.value) filterTray.value.open = true;
  document.querySelector<HTMLElement>(`[data-search-field="${field}"]`)?.focus();
}
async function removeApplied(field: "camera"|"start"|"end") {
  editApplied(field);
  if(field==="camera") cameraId.value="";
  if(field==="start") startTime.value="";
  if(field==="end") endTime.value="";
  await runSearch(query.value);
}
const query = ref("");
const ready = ref(false);
const cameraId = ref("");
const startTime = ref("");
const endTime = ref("");
type SearchMode = "images" | "semantic" | "structured";
const mode = ref<SearchMode>("structured");
const resultMode = ref<"recent" | SearchMode>("recent");
const resultIsSemantic = computed(() => resultMode.value === "images" || resultMode.value === "semantic");
const capabilities = ref<SemanticSearchStatus | null>(null);
const searchNotice = ref("");
const capabilityError = ref("");
const semanticEnabled = computed(() =>
  capabilities.value?.enabled && capabilities.value?.configured,
);

const results = ref<SearchResultItem[]>([]);
const hint = ref("按时间分组展示候选裁剪");
const status = ref<"idle" | "loading" | "empty" | "error">("loading");
const loadingLabel = ref("加载最近裁剪...");
const searching = ref(false);
const backfilling = ref(false);
const attributeStatus = ref(ATTRIBUTE_HINT);

const dayFormatter = new Intl.DateTimeFormat("zh-CN", {
  timeZone: DISPLAY_TIME_ZONE,
  year: "numeric",
  month: "long",
  day: "numeric",
});

const groups = computed(() => {
  if (resultIsSemantic.value) {
    return results.value.length
      ? [{ title: "按语义相似度排序 · 待人工核验", items: results.value }]
      : [];
  }
  const today = dayFormatter.format(new Date());
  const buckets = new Map<string, { title: string; items: SearchResultItem[] }>();
  for (const item of results.value) {
    const date = item.captured_at ? new Date(item.captured_at) : null;
    const key = date && !Number.isNaN(date.valueOf()) ? dayFormatter.format(date) : "未记录时间";
    if (!buckets.has(key)) buckets.set(key, { title: key === today ? "今天" : key, items: [] });
    buckets.get(key)!.items.push(item);
  }
  return [...buckets.values()];
});

function filters(): SearchFilters {
  const value: SearchFilters = {};
  if (cameraId.value) value.camera_id = cameraId.value;
  if (startTime.value) value.start_time = new Date(startTime.value).toISOString();
  if (endTime.value) value.end_time = new Date(endTime.value).toISOString();
  return value;
}

function showRecentCrops() {
  applied.value=null;
  resultMode.value = "recent";
  searchNotice.value = "";
  const fallback: SearchResultItem[] = crops.value.map((crop) => ({
    crop_id: crop.id,
    image_id: crop.image_id,
    crop_url: crop.crop_url,
    captured_at: crop.captured_at ?? crop.created_at,
    attributes: crop.attributes,
    person_id: crop.person_id,
    camera_id: crop.camera_id,
    location_id: crop.location_id,
    score: null as unknown as number,
  }));
  if (!fallback.length) {
    results.value = [];
    status.value = "empty";
    hint.value = "还没有可展示的抓拍";
    return;
  }
  results.value = fallback;
  status.value = "idle";
  hint.value = `共 ${fallback.length} 张，按日期分组`;
}

function changeMode() {
  applied.value=null;
  results.value = [];
  resultMode.value = mode.value;
  searchNotice.value = "";
  status.value = "idle";
  hint.value = mode.value === "images"
    ? "输入描述，在已建索引的原图中查找"
    : mode.value === "semantic"
    ? "语义候选仅表示相似，不代表全部条件成立；请输入描述后检索"
    : "严格标签匹配仅返回已解析的标签；请输入标签后检索";
}

// Lift explicit place and day words into the same editable controls used by manual search.
function applySentenceScope(sentence: string) {
  const cameras = cameraOptions.value.filter(c => c.name && sentence.includes(c.name));
  const camera = cameras.length === 1 ? cameras[0] : undefined;
  const days = [...new Set(sentence.match(/今天|昨天/g) || [])];
  const day = days.length === 1 ? days[0] : undefined;
  let description = sentence;
  if (camera) description = description.replace(camera.name, "");
  if (day) description = description.replace(day, "");
  description = description.trim();
  if (!description || (!day && !camera)) return sentence;
  if (camera) cameraId.value = camera.id;
  if (day) {
    const shanghaiDate = new Intl.DateTimeFormat("sv-SE", { timeZone: DISPLAY_TIME_ZONE, year:"numeric",month:"2-digit",day:"2-digit" }).format(new Date());
    const midnight = Date.parse(shanghaiDate+"T00:00:00+08:00") - (day==="昨天" ? 86400000 : 0);
    const inputTime = (ms:number) => {
      const d=new Date(ms);
      return new Date(ms-d.getTimezoneOffset()*60000).toISOString().slice(0,-1);
    };
    startTime.value = inputTime(midnight);
    endTime.value = inputTime(midnight + 86400000 - 1);
  }
  query.value = description;
  return description;
}

async function runSearch(text: string) {
  let trimmed = text.trim();
  if (!ready.value || !trimmed || searching.value) return;
  if (isAttendanceQuery(trimmed)) {
    const target = { name:"chat",query:{q:trimmed} };
    if (route.query.q === trimmed) await router.replace(target);
    else await router.push(target);
    return;
  }
  trimmed = applySentenceScope(trimmed);
  searching.value = true;
  applied.value=null;
  const requestedMode = mode.value;
  resultMode.value = requestedMode;
  results.value = [];
  searchNotice.value = "";
  status.value = "loading";
  loadingLabel.value = requestedMode === "images" ? "正在检索原图..." : requestedMode === "semantic" ? "正在检索视觉语义候选..." : "正在匹配结构化标签...";
  hint.value = requestedMode === "images"
    ? "按原图与描述的相似度排序"
    : requestedMode === "semantic"
    ? "按视觉语义相似度召回，结果需要人工核验"
    : "仅返回同时满足全部已解析标签和筛选条件的结果";
  try {
    if (startTime.value && endTime.value && startTime.value > endTime.value) {
      throw new Error("开始时间不能晚于结束时间");
    }
    const payload = {
      query: trimmed,
      top_k: 20,
      filters: filters(),
    };
    const submitted = {query:trimmed,camera:cameraId.value,cameraName:cameraOptions.value.find(c => c.id===cameraId.value)?.name || cameraId.value,start:startTime.value,end:endTime.value};
    const response = requestedMode === "images"
      ? await searchApi.semanticImages(payload)
      : requestedMode === "semantic"
        ? await searchApi.semanticPersonCrops(payload)
        : await searchApi.personCrops({ ...payload, rerank: false });
    applied.value=submitted;
    if ("notice" in response) searchNotice.value = String(response.notice);
    const items = response.items ?? [];
    if (!items.length) {
      results.value = [];
      status.value = "empty";
      hint.value = requestedMode === "images"
        ? `没有与“${trimmed}”相似的原图`
        : requestedMode === "semantic"
        ? `“${trimmed}”暂无达到门槛且可读取的语义候选`
        : `没有匹配“${trimmed}”的结构化标签结果`;
      return;
    }
    results.value = items;
    status.value = "idle";
    hint.value = requestedMode === "images"
      ? `返回 ${items.length} 张原图`
      : requestedMode === "semantic"
      ? `返回 ${items.length} 个语义候选（非标签命中，非身份确认）`
      : `返回 ${items.length} 个标签命中结果`;
  } catch (error) {
    results.value = [];
    status.value = "error";
    hint.value = error instanceof Error ? error.message : "检索服务暂不可用，请稍后重试";
    showError(error);
  } finally {
    searching.value = false;
  }
}

function useChip(chip: (typeof QUERY_CHIPS)[number]) {
  query.value = chip.query;
  void runSearch(chip.query);
}

async function backfillAttributes() {
  if (backfilling.value) return;
  backfilling.value = true;
  attributeStatus.value = "正在解析最近 50 个未解析裁剪";
  try {
    const result = await attributesApi.backfillCrops(50, true);
    const message = `已解析 ${result.updated ?? 0}/${result.seen ?? 0}`;
    attributeStatus.value = message;
    toast(message);
    await refresh();
    showRecentCrops();
  } catch (error) {
    attributeStatus.value = ATTRIBUTE_HINT;
    showError(error);
  } finally {
    backfilling.value = false;
  }
}

function searchRouteQuery() {
  if (route.name !== "search" || typeof route.query.q !== "string") return;
  searchTab.value = "text";
  query.value = route.query.q;
  void runSearch(query.value);
}

watch(() => route.query.q, () => {
  if (ready.value) searchRouteQuery();
});

onMounted(async () => {
  await Promise.all([
    refresh().catch(showError),
    searchApi.semanticStatus().then((value) => {
      capabilities.value = value;
      if (value.enabled && value.configured) {
          mode.value = (value.indexed_images ?? 0) > 0 ? "images" : "semantic";
        }
    }).catch(() => {
      capabilityError.value = "无法读取语义检索状态，暂用严格标签匹配";
    }),
  ]);
  ready.value = true;
  if (typeof route.query.q === "string" && route.query.q.trim()) searchRouteQuery();
  else showRecentCrops();
});
</script>

<template>
  <main class="page-workspace page-shell sentinel-search-workspace">
    <section class="search-main sentinel-question-page" aria-labelledby="searchTitle">
      <div class="sentinel-page-header page-header">
        <div><h1 id="searchTitle">画面检索</h1><p>从历史抓拍中查找人物、场景和车辆。</p></div>
      </div>
      <form class="sentinel-search-form" @submit.prevent="searchTab==='text' && runSearch(query)">
        <section class="retrieval-controls" aria-label="检索设置">
          <nav class="retrieval-tabs" aria-label="检索方式">
            <button v-for="tab in (PUBLIC_DEMO ? searchTabs.slice(0,1) : searchTabs)" :key="tab.key" type="button" :aria-pressed="searchTab === tab.key" @click="searchTab = tab.key">
              <ConsoleIcon :name="tab.icon" />{{ tab.label }}
            </button>
          </nav>
          <div v-if="searchTab === 'text'" class="retrieval-compose">
            <div class="retrieval-query">
              <label>
                <ConsoleIcon name="search" />
                <input data-search-field="query" v-model="query" name="query" aria-label="一句话搜图"
                  :placeholder="PUBLIC_DEMO ? '输入深色，检索两张样例抓拍' : '描述你想找的画面，例如：胸部 X 光片、背着包的人'" required />
              </label>
              <button class="button primary" type="submit" :disabled="!ready || searching">{{ searching ? '检索中…' : '搜索' }}</button>
            </div>
            <div class="retrieval-prompts" aria-label="常用检索">
              <span>试试</span>
              <button v-for="chip in (expandedPrompts ? QUERY_CHIPS : QUERY_CHIPS.slice(0, 3))" :key="chip.query" type="button" @click="useChip(chip)">{{ chip.label }}</button>
              <button v-if="!PUBLIC_DEMO" class="more-prompts" type="button" :aria-expanded="expandedPrompts" @click="expandedPrompts = !expandedPrompts">{{ expandedPrompts ? '收起' : '更多' }}<ConsoleIcon name="chevron" /></button>
            </div>
          </div>
          <div class="retrieval-tools">
          <details ref="filterTray" class="retrieval-filters">
            <summary><ConsoleIcon name="filters" />筛选条件<ConsoleIcon name="chevron" /></summary>
            <div class="question-filter-panel">
            <label v-if="searchTab==='text'">
              检索模式
              <select v-model="mode" name="search_mode" :disabled="searching" @change="changeMode">
                <option value="images" :disabled="!semanticEnabled">原图语义</option>
                <option value="semantic" :disabled="!semanticEnabled">人物语义</option>
                <option value="structured">严格标签匹配</option>
              </select>
            </label>
            <label>
              摄像头
              <select v-model="cameraId" name="camera_id" aria-label="摄像头" data-search-field="camera">
                <option value="">全部摄像头</option>
                <option v-for="camera in cameraOptions" :key="camera.id" :value="camera.id">
                  {{ camera.name }}
                </option>
              </select>
            </label>
            <label>
              开始时间
              <input v-model="startTime" name="start_time" data-search-field="start" type="datetime-local" step="any" />
            </label>
            <label>
              结束时间
              <input v-model="endTime" name="end_time" data-search-field="end" type="datetime-local" step="any" />
            </label>
            <div v-if="searchTab==='text'" class="attribute-panel" v-show="!PUBLIC_DEMO">
              <div>
                <strong>结构化解析</strong>
                <span>{{ attributeStatus }}</span>
              </div>
              <button
                class="button ghost wide"
                type="button"
                :disabled="backfilling || !capabilities?.attributes_enabled"
                @click="backfillAttributes"
              >
                {{ backfilling ? "解析中" : capabilities?.attributes_enabled ? "解析最近裁剪" : "属性解析模型未启用" }}
              </button>
            </div>
            <div class="metric-list search-metrics">
              <div><span>全部人物裁剪</span><strong>{{ cropTotal }}</strong></div>
              <div><span>全部有人帧</span><strong>{{ imageTotal }}</strong></div>
              <div><span>运行视频流</span><strong>{{ runningCount }}</strong></div>
            </div>
            </div>
          </details>
          <details v-if="searchTab === 'text' && capabilities" class="retrieval-index">
            <summary><ConsoleIcon name="info" />原图索引 {{ capabilities.indexed_images ?? 0 }} / {{ capabilities.total_images ?? 0 }}</summary>
            <p>人物索引 {{ capabilities.indexed_crops }} / {{ capabilities.total_crops }}。{{ capabilities.auto_index_on_ingest ? '新抓拍会自动建索引。' : '新增抓拍尚未开启自动建索引。' }}</p>
          </details>
          <span v-else-if="searchTab === 'text' && capabilityError" class="retrieval-index-error" role="status">{{ capabilityError }}</span>
          </div>
        </section>
        <div class="question-layout">
          <ImageSearchPanel v-if="searchTab==='image'" open :filters="filters()" />
          <VehicleSearchPanel v-if="searchTab==='vehicle'" open :filters="filters()" />

          <section v-show="searchTab==='text'" class="question-content-panel" aria-label="检索结果">
            <div v-if="applied" class="applied-filters" aria-label="本次检索条件">
              <strong>本次检索</strong><button type="button" @click="editApplied('query')">描述 · {{ applied.query }}</button>
              <template v-for="field in (['camera','start','end'] as const)" :key="field">
                <span v-if="applied[field]"><button type="button" @click="editApplied(field)">{{ field==='camera'?'机位':field==='start'?'开始':'结束' }} · {{ field==='camera'?applied.cameraName:applied[field].replace('T',' ') }}</button><button type="button" :aria-label="'移除'+({camera:'机位',start:'开始时间',end:'结束时间'}[field])" @click="removeApplied(field)">×</button></span>
              </template>
            </div>
            <header class="capture-heading">
              <div><h2>{{ resultMode === 'recent' ? '最近抓拍' : '检索结果' }}</h2><p>{{ hint }}</p></div>
              <div v-if="results.length && status === 'idle'" class="capture-density" role="group" aria-label="图片大小">
                <button type="button" aria-label="大图" title="大图" :aria-pressed="!compactGrid" @click="compactGrid = false"><ConsoleIcon name="home" /></button>
                <button type="button" aria-label="紧凑" title="紧凑" :aria-pressed="compactGrid" @click="compactGrid = true"><ConsoleIcon name="dense" /></button>
              </div>
            </header>
            <p v-if="searchNotice" class="semantic-notice" role="status">{{ searchNotice }}</p>
            <div class="question-results" aria-live="polite">
              <EmptyState v-if="status === 'loading'">{{ loadingLabel }}</EmptyState>
              <EmptyState
                v-else-if="status === 'error'"
                title="检索失败"
                hint="服务错误不代表没有目标；请检查索引或服务状态后重试，没有自动切换到其他检索方式。"
              />
              <EmptyState
                v-else-if="status === 'empty'"
                :title="resultMode === 'recent' ? '暂无抓拍' : resultIsSemantic ? '暂无语义候选' : '没有标签命中'"
                :hint="resultMode === 'recent' ? '有了历史抓拍后，会按日期显示在这里。' : resultIsSemantic
                  ? '请调整描述或筛选条件；未召回不代表目标一定不存在。'
                  : '严格标签匹配依赖已解析的属性；属性为空时不会命中，可切换到语义候选。'"
              />
              <section v-for="group in groups" v-else :key="group.title" class="result-day-group">
                <div class="capture-day">
                  <ConsoleIcon v-if="!resultIsSemantic" name="calendar" /><strong>{{ group.title }}</strong>
                  <span>{{ group.items.length }} 张</span>
                </div>
                <div class="capture-grid" :class="{ compact: compactGrid }">
                  <SearchResultCard
                    v-for="(item, index) in group.items"
                    :key="item.crop_id ?? item.image_id ?? index"
                    :item="item"
                    :semantic="resultIsSemantic"
                  />
                </div>
              </section>
            </div>
          </section>
        </div>
      </form>
    </section>
  </main>
</template>

<style scoped>
.semantic-notice {
  margin: 12px;
  padding: 12px 16px;
  border: 1px solid #bfdbfe;
  border-radius: 8px;
  background: #eff6ff;
  color: #1e40af;
  font-size: 13px;
  line-height: 1.6;
}
</style>

<style scoped>
.applied-filters{display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin-bottom:12px;color:var(--console-text);font-size:12px}
.applied-filters button{padding:5px 8px;background:var(--console-blue-tint);border:1px solid var(--console-line);border-radius:6px;color:var(--console-link);cursor:pointer;font:inherit}
.applied-filters span{display:inline-flex}.applied-filters span button+button{margin-left:1px}
</style>
