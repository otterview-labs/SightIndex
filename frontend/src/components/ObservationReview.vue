<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from "vue";
import type { ObservationIndexItem } from "@/api/types";
import { search } from "@/api/client";
import { fmtTime } from "@/utils/format";
import { previewUrl } from "@/utils/media";
import { PUBLIC_DEMO } from "@/demo";
import ReidView from "@/views/ReidView.vue";
const props = defineProps<{ row: ObservationIndexItem; samples: ObservationIndexItem[]; initial: "reid"|"nearby" }>();
const emit = defineEmits<{ close: [] }>();
const tab = ref(props.initial);
const dialog = ref<HTMLDialogElement>();
const before = ref<ObservationIndexItem[]>([]);
const after = ref<ObservationIndexItem[]>([]);
const state = ref<"loading"|"ready"|"error">("loading");
const eligible = computed(() => Boolean(props.row.camera_id && props.row.captured_at));
const attempt = ref(0);
watch(() => [tab.value,props.row.crop_id,attempt.value],async (_, __, onCleanup) => {
  if (tab.value !== "nearby" || !eligible.value) return;
  const ctl = new AbortController();
  onCleanup(() => ctl.abort());
  state.value="loading"; before.value=[]; after.value=[];
  const stamp=props.row.captured_at!;
  const hasZone = /[zZ]$|[+-]\d\d:\d\d$/.test(stamp);
  const center = Date.parse(hasZone ? stamp : stamp+"Z");
  function boundary(milliseconds: number) {
    const iso = new Date(milliseconds).toISOString();
    // Older servers return local SQLite times without an offset. Keep both bounds in that clock.
    return hasZone ? iso : iso.slice(0,-1);
  }
  function segment(start: string,end: string,offset=0) {
    return search.observations(new URLSearchParams({
      camera_id: props.row.camera_id!, start_time: start,
      end_time: end, offset:String(offset), limit:"6",
    }),ctl.signal);
  }
  try {
    const start=boundary(center-300000), end=boundary(center+300000);
    const [past, head] = await Promise.all([segment(start,stamp),segment(stamp,end)]);
    const future = head.total>6 ? await segment(stamp,end,head.total-6) : head;
    if (ctl.signal.aborted) return;
    const valid=(r:ObservationIndexItem) => r.crop_id!==props.row.crop_id && r.camera_id===props.row.camera_id;
    before.value=past.items.filter(r => valid(r) && r.captured_at! < stamp).slice(0,5).reverse();
    after.value=future.items.filter(r => valid(r) && r.captured_at! > stamp).reverse().slice(0,5);
    state.value="ready";
  } catch { if (!ctl.signal.aborted) state.value="error"; }
},{immediate:true});
onMounted(()=>dialog.value?.showModal());
onBeforeUnmount(()=>dialog.value?.close());
function cancel(e: Event) {
  if (dialog.value?.querySelector(".reid-lightbox, [aria-modal=true]")) {e.preventDefault();return;}
  e.preventDefault();emit("close");
}
</script>
<template>
<dialog ref="dialog" class="capture-drawer" aria-labelledby="drawer-title" @cancel="cancel">
  <div class="drawer-head"><div><h2 id="drawer-title">观察记录复核</h2><p>{{ row.camera_name || row.location_name || '机位未记录' }} · {{ fmtTime(row.captured_at) }}</p></div>
    <button type="button" class="drawer-close" autofocus @click="emit('close')">关闭</button>
  </div>
  <nav class="drawer-tabs" aria-label="复核内容"><button type="button" :aria-pressed="tab==='reid'" @click="tab='reid'">用这张找人</button>
    <button type="button" :aria-pressed="tab==='nearby'" :disabled="!eligible" @click="tab='nearby'">同机位前后画面</button></nav>
  <div class="drawer-body"><div v-if="PUBLIC_DEMO && tab==='reid'" style="padding:18px">
    <p>模拟对照 · 左侧为所选抓拍，右侧为另一位人物</p>
    <img v-for="src in [row.crop_url, row.crop_url?.includes('crop-1') ? '/data/crops/crop-2.png' : '/data/crops/crop-1.png']" :key="String(src)" :src="src || undefined" alt="人物裁剪" style="width:48%;max-height:55vh;object-fit:contain">
  </div><ReidView v-else-if="tab==='reid'" embedded :crop-id="row.crop_id" :observation="row" :samples="samples" />
    <section v-else class="nearby"><h3>同机位前后各 5 分钟</h3>
      <p v-if="state==='loading'" role="status">正在读取抓拍…</p>
      <p v-else-if="state==='error'" role="alert">抓拍加载失败。<button @click="attempt++">重试</button></p>
      <template v-else><div v-for="group in [{label:'之前', rows:before},{label:'选中记录',rows:[row]},{label:'之后',rows:after}]" :key="group.label">
        <h4>{{group.label}}</h4><p v-if="!group.rows.length">这段时间没有其他抓拍。</p>
        <div class="nearby-grid"><figure v-for="item in group.rows" :key="item.crop_id">
          <img v-if="item.thumbnail_url || item.image_url || item.crop_url" :src="previewUrl(item.thumbnail_url || item.image_url || item.crop_url,320)" alt="机位画面" loading="lazy" />
          <figcaption>{{ fmtTime(item.captured_at) }}</figcaption></figure></div>
      </div></template>
    </section>
  </div>
</dialog>
</template>
<style>
html:has(.capture-drawer[open]){overflow:hidden}
.capture-drawer{position:fixed;inset:0;margin:auto;width:min(1080px,94vw);max-width:96vw;max-height:92dvh;padding:0;border:1px solid var(--console-line);border-radius:14px;background:var(--console-subtle);color:var(--console-text);box-shadow:0 20px 90px #11141833}
.capture-drawer[open]{display:flex;flex-direction:column}.capture-drawer::backdrop{background:rgb(17 34 28 / .52)}
.drawer-head,.drawer-tabs{padding:14px 22px;background:#fff;display:flex;gap:12px;align-items:center}.drawer-head{justify-content:space-between}.drawer-head h2,.nearby h3{margin:0;font-size:20px}.drawer-head p,.nearby p{margin:3px 0;color:var(--console-muted);font-size:13px}
.drawer-tabs{padding-block:0;border-bottom:1px solid var(--console-line);gap:18px}.drawer-tabs button,.drawer-close{cursor:pointer;color:var(--console-link);background:transparent;font:inherit;font-size:14px}.drawer-close{padding:7px 13px;border:1px solid var(--console-line);border-radius:6px}.drawer-tabs button{padding:6px 0 10px;border:0;border-bottom:2px solid transparent}.drawer-tabs button[aria-pressed=true]{color:var(--console-link);font-weight:700;border-color:var(--console-blue)}
.drawer-body{overflow:auto;overscroll-behavior:contain;padding:16px;min-height:0}.nearby h4{margin:16px 0 6px}.nearby-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:8px}.nearby-grid figure{margin:0;max-width:260px}.nearby-grid img{width:100%;height:110px;object-fit:contain;background:var(--console-media)}.nearby-grid figcaption{font-size:12px}
@media(max-width:600px){.drawer-head,.drawer-tabs{padding-inline:12px}.drawer-body{padding:8px}.capture-drawer{width:97vw;max-width:97vw}}
</style>
