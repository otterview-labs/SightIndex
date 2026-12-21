<script setup lang="ts">
import { PUBLIC_DEMO } from "@/demo";
import { computed, onMounted, ref } from "vue";
import { RouterLink, useRouter } from "vue-router";
import ConsoleIcon from "@/components/ConsoleIcon.vue";
import { media, search, streams, type MediaCounts } from "@/api/client";
import type { ObservationIndexItem, VideoStream } from "@/api/types";
import { fmtTime } from "@/utils/format";
import { previewUrl } from "@/utils/media";
import { isAttendanceQuery } from "@/utils/searchIntent";

const router = useRouter();
const query = ref("");
const records = ref<ObservationIndexItem[]>([]);
const total = ref<number | null>(null);
const sources = ref<VideoStream[] | null>(null);
const counts = ref<MediaCounts | null>(null);
const failedImages = ref(new Set<string>());
const status = ref<"loading" | "ready" | "error">("loading");
const examples = PUBLIC_DEMO ? ["深色","浅色上衣"] : ["红衣戴帽的人","戴眼镜的人","黑衣背包的人"];
const metrics = computed(() => [
  {label:"视频源",value:PUBLIC_DEMO ? 1 : sources.value?.length,icon:"monitor",path:"/monitor"},
  {label:"观察记录",value:total.value,icon:"observations",path:"/observations"},
  {label:"有人画面",value:counts.value?.image_with_crops_count,icon:"photo",path:"/monitor"},
  {label:"人物裁剪",value:counts.value?.person_crop_count,icon:"reid",path:"/search"},
] as const);
async function loadRecords() {
  status.value = "loading";
  try {
    const data = await search.observations(new URLSearchParams({limit:"4",offset:"0"}));
    records.value = data.items; total.value = data.total; failedImages.value.clear();
    status.value = "ready";
  } catch { status.value = "error"; }
}
function find(text: string) {
  const q = text.trim();
  if(q) void router.push({name:isAttendanceQuery(q) ? "chat" : "search",query:{q}});
}
onMounted(() => {
  void loadRecords();
  void streams.list().then(value => { sources.value = value; }).catch(() => { sources.value = null; });
  void media.counts().then(value => { counts.value = value; }).catch(() => { counts.value = null; });
});
</script>
<template>
  <main class="console-home">
    <header class="console-page-title"><h1>工作台概览</h1><p>检索历史画面，查看最近抓拍与视频源状态。</p></header>
    <section class="home-query" aria-labelledby="home-search-title">
      <h2 id="home-search-title"><ConsoleIcon name="spark" />一句话搜图</h2>
      <form @submit.prevent="find(query)"><label><ConsoleIcon name="search" /><input v-model="query" type="search" aria-label="一句话搜图" placeholder="例如：找穿深色上衣、背着包的人" required /></label>
        <button type="submit" class="button primary">搜索 <ConsoleIcon name="arrow" /></button></form>
      <div class="home-examples"><span>试试</span><button v-for="item in examples" :key="item" type="button" @click="find(item)">{{ item }}</button><RouterLink :to="{name:'chat'}">{{ PUBLIC_DEMO ? "体验问图" : "按姓名问图" }} <span aria-hidden="true">→</span></RouterLink></div>
    </section>
    <section aria-label="数据概览" class="home-metrics">
      <RouterLink v-for="m in metrics" :key="m.label" :to="m.path">
        <span><ConsoleIcon :name="m.icon" />{{ m.label }}</span><strong>{{ m.value?.toLocaleString() ?? '—' }}</strong>
      </RouterLink>
    </section>
    <div class="home-lower">
      <section class="home-card"><header><h2>最近抓拍</h2><RouterLink :to="{name:'observations'}">全部观察记录 <ConsoleIcon name="chevron" /></RouterLink></header>
        <p v-if="status==='loading'" class="home-message" role="status">正在读取抓拍…</p>
        <p v-else-if="status==='error'" class="home-message">抓拍加载失败。<button @click="loadRecords">重试</button></p>
        <p v-else-if="!records.length" class="home-message">还没有观察记录。</p>
        <div v-else class="home-photos"><RouterLink v-for="record in records" :key="record.crop_id" :to="{name:'observations',query:{crop_id:record.crop_id}}">
          <div><img v-if="!failedImages.has(record.crop_id) && (record.thumbnail_url || record.image_url || record.crop_url)" :src="previewUrl(record.thumbnail_url || record.image_url || record.crop_url,640)" alt="观察画面" decoding="async" @error="failedImages.add(record.crop_id)" /><span v-else>暂无画面</span></div>
          <strong>{{ record.camera_name || record.location_name || '未记录位置' }}</strong><time>{{ fmtTime(record.captured_at) }}</time>
        </RouterLink></div>
      </section>
      <section class="home-card home-sources"><header><h2>视频源</h2><RouterLink :to="{name:'monitor'}">查看监控 <ConsoleIcon name="chevron" /></RouterLink></header>
        <RouterLink v-if="PUBLIC_DEMO" to="/monitor" class="home-source">Big Buck Bunny · HLS 测试流 ▶</RouterLink>
        <p v-else-if="!sources?.length" class="home-message">{{ sources ? '暂无视频源' : '暂无视频源状态' }}</p>
        <div v-for="cam in sources?.slice(0,6)" :key="cam.id" class="home-source">
          <span class="source-icon"><ConsoleIcon name="monitor"/></span><div><strong>{{ cam.name }}</strong><small>{{ cam.location_name || '位置未登记' }}</small></div>
          <span class="source-state" :class="{healthy:cam.capture_health==='healthy'}">{{ cam.capture_health==='healthy' ? '采集中' : cam.status==='stopped' ? '已停止' : cam.capture_health==='stalled' ? '采集中断' : '待确认' }}</span>
        </div>
      </section>
    </div>
  </main>
</template>
