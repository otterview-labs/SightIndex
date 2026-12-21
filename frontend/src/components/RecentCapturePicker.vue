<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref } from "vue";
import { RouterLink } from "vue-router";
import { legacyCaptureApi, search } from "@/api/client";
import type { ObservationIndexItem } from "@/api/types";
import { fmtTime } from "@/utils/format";
import { previewUrl } from "@/utils/media";

const records = ref<ObservationIndexItem[]>([]);
const loading = ref(true);
const error = ref(false);
const failedImages = ref(new Set<string>());
const controller = new AbortController();

async function load() {
  loading.value = true;
  error.value = false;
  try {
    const params = new URLSearchParams({ limit: "6", offset: "0" });
    if (!legacyCaptureApi) params.set("group_by_track", "true");
    const page = await search.observations(params, controller.signal);
    records.value = page.items.filter(item => item.crop_id);
  } catch {
    if (!controller.signal.aborted) error.value = true;
  } finally {
    if (!controller.signal.aborted) loading.value = false;
  }
}

function visiblePreview(url?: string | null) {
  return url && !failedImages.value.has(url) ? previewUrl(url, 320) : "";
}
onMounted(load);
onBeforeUnmount(() => controller.abort());
</script>

<template>
  <section class="capture-picker panel reid-results" aria-labelledby="capturePickerTitle">
    <header class="picker-heading">
      <div>
        <h2 id="capturePickerTitle">从最近抓拍选人</h2>
        <p>选择一张人物抓拍作为查询图。</p>
      </div>
      <RouterLink :to="{ name: 'observations' }">全部观察记录 <span aria-hidden="true">→</span></RouterLink>
    </header>
    <div v-if="loading" class="picker-message" role="status">正在读取最近抓拍…</div>
    <div v-else-if="error" class="picker-message" role="status">抓拍加载失败。<button type="button" class="mini-button" @click="load">重试</button></div>
    <p v-else-if="!records.length" class="picker-message">还没有人物抓拍。可上传一张人物图开始检索。</p>
    <ul v-else class="capture-grid">
      <li v-for="record in records" :key="record.crop_id">
        <RouterLink class="capture-choice" :to="{ name: 'reid', query: { crop_id: record.crop_id } }">
          <div class="capture-proof">
            <div v-if="record.thumbnail_url || record.image_url" class="capture-scene">
              <img v-if="visiblePreview(record.thumbnail_url || record.image_url)" :src="visiblePreview(record.thumbnail_url || record.image_url)" alt="来源画面" loading="lazy" decoding="async" @error="failedImages.add((record.thumbnail_url || record.image_url)!)" />
              <span v-else>来源图缺失</span>
            </div>
            <div class="capture-person">
              <img v-if="visiblePreview(record.crop_url)" :src="visiblePreview(record.crop_url)" alt="人物抓拍" loading="lazy" decoding="async" @error="failedImages.add(record.crop_url!)" />
              <span v-else>人物图缺失</span>
            </div>
          </div>
          <div class="capture-caption">
            <strong>{{ record.person_name || '未关联人员' }}</strong>
            <span>{{ record.camera_name || record.location_name || '机位未记录' }}</span>
            <time v-if="record.first_seen || record.captured_at">{{ fmtTime(record.first_seen || record.captured_at) }}</time>
          </div>
        </RouterLink>
      </li>
    </ul>
  </section>
</template>

<style scoped>
.capture-picker { min-width: 0; }
.picker-heading { display:flex; align-items:baseline; justify-content:space-between; flex-wrap:wrap; gap:8px 16px; margin-bottom:20px; }
.picker-heading h2 { margin:0; font-size:20px; line-height:1.35; color:var(--desk-ink); }
.picker-heading p { margin:5px 0 0; font-size:13px; color:var(--desk-muted); }
.picker-heading a { color:var(--desk-accent); font-size:13px; font-weight:650; text-decoration:none; }
.picker-heading a:hover { text-decoration:underline; }
.capture-grid { padding:0; margin:0; list-style:none; display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,235px),1fr)); gap:20px 16px; }
.capture-choice { display:block; color:inherit; text-decoration:none; }
.capture-proof { display:flex; height:clamp(165px,15vw,218px); overflow:hidden; border-radius:9px; background:var(--console-media); }
.capture-proof > div { min-width:0; display:grid; place-items:center; color:var(--desk-muted); font-size:12px; }
.capture-scene { flex:2.1; }
.capture-person { flex:1; }
.capture-scene + .capture-person { border-inline-start:3px solid white; }
.capture-proof img { display:block; width:100%; height:100%; min-height:0; object-fit:contain; }
.capture-caption { display:flex; align-items:baseline; flex-wrap:wrap; gap:4px 8px; padding-top:10px; font-size:12px; color:var(--desk-muted); }
.capture-caption strong { font-size:14px; color:var(--desk-ink); }
.capture-caption time { margin-left:auto; font-variant-numeric:tabular-nums; }
.capture-choice:hover strong { color:var(--desk-accent); text-decoration:underline; }
.picker-message { padding:26px 0; margin:0; color:var(--desk-muted); }
@media(max-width:660px){ .capture-grid {grid-template-columns:1fr;} .capture-proof {height:162px;} }
</style>
