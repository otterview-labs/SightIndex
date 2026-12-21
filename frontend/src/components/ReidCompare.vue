<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from "vue";
import type { ObservationIndexItem, ReidMatchItem, ReidCameraLink } from "@/api/types";
import { search } from "@/api/client";
import { fmtTime, formatScore } from "@/utils/format";
import { previewUrl } from "@/utils/media";
type Match = ReidMatchItem | ReidCameraLink;
const props = defineProps<{
  queryUrl: string; queryId: string | null; camera?: string | null; timestamp?: string | null;
  matches: Match[]; ready: boolean; enabled?: boolean; searching: boolean; samples?: ObservationIndexItem[];
  canJudge: boolean; feedback: Record<string, { same_person: boolean }>; busy: (id: string) => boolean;
}>();
const emit = defineEmits<{ judge: [match: Match, same: boolean]; zoom: [url:string,alt:string,caption:string] }>();
const selected = ref("");
const manual = ref(false);
const loading = ref(false);
const failure = ref(false);
const recent = ref<ObservationIndexItem[]>([]);
const failed = ref(new Set<string>());
const controller = new AbortController();
const rows = computed(() => manual.value ? (props.samples ?? recent.value)
  .filter(r => r.crop_id && r.crop_id !== props.queryId && r.crop_url)
  .map(r => ({ id:r.crop_id, url:r.crop_url, camera:r.camera_name || r.location_name, time:r.captured_at, match:null as Match | null }))
  : props.matches.map(r => ({ id:r.crop_id, url:r.cover_crop_url || r.crop_url || ("image_url" in r ? r.image_url : ""), camera:r.camera_name || r.location_name, time:r.captured_at, match:r })));
const current = computed(() => rows.value.find(r => r.id === selected.value) ?? (manual.value ? undefined : rows.value[0]));
const index = computed(() => rows.value.findIndex(r => r.id === current.value?.id));
const shots = computed(() => [
  { name:"查询图", url:props.queryUrl, camera:props.camera || (props.queryId ? "来源抓拍" : "本地上传"), time:props.timestamp },
  { name:manual.value ? "手选对照图" : "候选图", url:current.value?.url, camera:current.value?.camera, time:current.value?.time },
]);
watch(() => [props.queryUrl,props.queryId], () => { selected.value = ""; manual.value = false; });
async function selectMode(value: boolean) {
  manual.value = value;
  selected.value = "";
  if (!value || props.samples || recent.value.length || loading.value) return;
  loading.value = true; failure.value = false;
  try { recent.value = (await search.observations(new URLSearchParams({limit:"12"}), controller.signal)).items; }
  catch { if (!controller.signal.aborted) failure.value = true; }
  finally { loading.value = false; }
}
onBeforeUnmount(() => controller.abort());
</script>
<template>
  <section class="review-desk" aria-label="双图对照">
    <header class="review-top"><div class="review-title"><h2>双图对照</h2><small v-if="enabled === false">ReID 未启用</small></div><div class="review-switch">
      <button type="button" :aria-pressed="!manual" @click="selectMode(false)">检索候选</button>
      <button type="button" :aria-pressed="manual" @click="selectMode(true)">手选抓拍</button>
    </div></header>
    <div class="review-layout"><div class="review-pair">
      <figure v-for="shot in shots" :key="shot.name">
        <figcaption><strong>{{ shot.name }}</strong><span>{{ shot.camera }}</span></figcaption>
        <div class="review-photo">
          <button v-if="shot.url && !failed.has(shot.url)" type="button" class="review-zoom" :aria-label="'放大查看'+shot.name" @click="emit('zoom',shot.url,shot.name,shot.camera || shot.name)"><img :src="previewUrl(shot.url,640)" :alt="shot.name" @error="failed.add(shot.url!)" /></button>
          <span v-else>{{ shot.url ? "图片暂不可用" : manual ? "请选择一张抓拍" : searching ? "正在检索…" : ready ? "暂无候选" : enabled === false ? "ReID 未启用" : "检索服务未就绪" }}</span>
        </div><time v-if="shot.time">{{ fmtTime(shot.time) }}</time>
      </figure>
    </div>
    <aside class="review-rail">
      <h3>{{ manual ? "选择对照图" : "候选记录" }} <small>{{ rows.length }}</small></h3>
      <p v-if="manual">手选图片仅用于目视比较。</p>
      <p v-else-if="!rows.length">{{ searching ? "正在读取候选…" : ready ? "当前条件下暂无候选。" : "可切到「手选抓拍」比较历史画面。" }}</p>
      <p v-if="manual && loading">正在加载抓拍…</p>
      <button v-else-if="manual && failure" type="button" @click="selectMode(true)">重新加载</button>
      <p v-else-if="manual && !rows.length">暂无其他抓拍。</p>
      <div class="review-strip"><button v-for="row in rows" :key="row.id" type="button" :aria-pressed="current?.id===row.id" @click="selected=row.id">
        <img v-if="row.url && !failed.has(row.url)" :src="previewUrl(row.url,320)" alt="" loading="lazy" @error="failed.add(row.url!)" />
        <span><b>{{ row.camera || "机位未记录" }}</b><small>{{ fmtTime(row.time) }}</small></span>
      </button></div>
    </aside></div>
    <footer v-if="current"><div class="review-verdict">
      <span v-if="current.match">人体相似度 {{ formatScore(current.match.score) }}</span>
      <template v-if="current.match && canJudge">
        <button v-for="same in [true,false]" :key="String(same)" type="button" :disabled="busy(current.id)" :aria-pressed="feedback[current.id]?.same_person===same" @click="emit('judge',current.match,same)">{{ same ? '同一个人' : '不是同一个人' }}</button>
      </template>
    </div><div class="review-step"><button type="button" :disabled="index<=0" @click="selected=rows[index-1].id">上一张</button><span>{{ index+1 }} / {{ rows.length }}</span><button type="button" :disabled="index+1>=rows.length" @click="selected=rows[index+1].id">下一张</button></div></footer>
  </section>
</template>
<style scoped>
.review-desk{grid-area:compare;min-width:0;border:1px solid var(--console-line);border-radius:12px;background:white;padding:18px;color:var(--console-text)}
.review-desk h2,.review-desk h3,.review-desk figure,.review-desk p{margin:0}
.review-top,.review-desk footer,.review-step,.review-verdict,.review-switch{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.review-top,.review-desk footer{justify-content:space-between}
.review-title{display:flex;align-items:baseline;gap:9px}.review-title small{font-size:12px;color:var(--console-muted)}.review-top h2{font-size:19px}.review-switch{padding:3px;gap:0;background:#f2f4f6;border-radius:8px}
.review-desk button{cursor:pointer;color:var(--console-link);background:#fff;border:1px solid var(--console-line);padding:6px 10px;font:inherit;font-size:13px;border-radius:6px}
.review-desk button:disabled{opacity:.48;cursor:default}.review-switch button{background:transparent;border-color:transparent}.review-desk button[aria-pressed=true]{background:var(--console-blue-tint);border-color:#b5d5ee;color:var(--console-link)}
.review-layout{margin-top:14px;display:grid;grid-template-columns:minmax(0,1fr) minmax(170px,22%);gap:18px}
.review-pair{min-width:0;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
.review-pair figure{display:flex;flex-direction:column;min-width:0}
.review-pair figcaption{display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:2px 6px;margin:0 0 6px}
.review-pair figcaption span,.review-pair time,.review-rail p,.review-step span{font-size:12px;color:var(--console-muted)}
.review-photo{height:clamp(210px,38vh,400px);border-radius:8px;background:var(--console-media);display:grid;place-items:center;overflow:hidden;color:var(--console-muted);font-size:13px}
.review-photo:has(img){background:#28323b}.review-photo .review-zoom{width:100%;height:100%;min-height:0;border:0;padding:0;background:transparent;cursor:zoom-in}.review-photo img{width:100%;height:100%;min-height:0;object-fit:contain}.review-pair time{margin-top:5px;font-variant-numeric:tabular-nums}
.review-rail{border-left:1px solid var(--console-line);padding-left:14px;min-width:0}.review-rail h3{font-size:14px}.review-rail h3 small{color:var(--console-muted)}.review-rail p{margin:6px 0}
.review-strip{display:grid;gap:5px;max-height:clamp(138px,26vh,275px);overflow:auto;margin-top:8px}
.review-strip button{display:flex;align-items:center;gap:8px;text-align:left;min-width:0;padding:4px}.review-strip img{width:33px;height:43px;object-fit:contain;background:var(--console-media)}.review-strip span{display:grid;gap:2px}.review-strip small{font-variant-numeric:tabular-nums}
.review-desk footer{padding-top:12px;margin-top:12px;border-top:1px solid var(--console-line)}.review-verdict{font-size:13px}
@media(max-width:720px){.review-desk{padding:12px}.review-layout{grid-template-columns:1fr;gap:9px}.review-photo{height:clamp(140px,25vh,220px)}.review-rail{padding:0;border:0}.review-strip{display:flex;overflow-x:auto}.review-strip button{flex:none}.review-pair figure span{font-size:11px}.review-title{display:flex;align-items:baseline;gap:9px}.review-title small{font-size:12px;color:var(--console-muted)}.review-top h2{font-size:17px}}
</style>
