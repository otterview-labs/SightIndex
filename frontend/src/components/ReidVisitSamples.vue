<script setup lang="ts">
import { ref, watch } from "vue";
import { api } from "@/api/http";
import { fmtTime } from "@/utils/format";
import { previewUrl } from "@/utils/media";

const props = defineProps<{ trackId: string }>();
const samples = ref<{ crop_id: string; crop_url?: string | null; captured_at?: string | null }[]>([]);
const loading = ref(false);
const error = ref("");
const loaded = ref(false);
watch(() => props.trackId, () => { loaded.value = false; samples.value = []; error.value = ""; loading.value = false; });
async function toggle(event: Event) {
  if (!(event.target as HTMLDetailsElement).open || loaded.value || loading.value) return;
  const id = props.trackId;
  loading.value = true;
  error.value = "";
  try {
    const result = await api<{ items: typeof samples.value }>(`/api/search/tracks/${id}/members`);
    if (id === props.trackId) { samples.value = result.items; loaded.value = true; }
  } catch { if (id === props.trackId) error.value = "抓拍加载失败，收起后可重试"; }
  finally { if (id === props.trackId) loading.value = false; }
}
</script>
<template>
  <details @toggle="toggle">
    <summary>本次出现的抓拍</summary>
    <p v-if="loading || error" role="status">{{ error || "正在读取…" }}</p>
    <div v-else class="visit-frames">
      <figure v-for="item in samples" :key="item.crop_id">
        <img v-if="item.crop_url" :src="previewUrl(item.crop_url, 320)" alt="人物抓拍" loading="lazy" decoding="async" />
        <figcaption>{{ fmtTime(item.captured_at) }}</figcaption>
      </figure>
      <span v-if="loaded && !samples.length">暂无可用抓拍</span>
    </div>
  </details>
</template>
<style scoped>
.visit-frames { display:flex; gap:.5rem; overflow:auto; }
figure { margin:.5rem 0; }
img { width:5rem; height:7rem; object-fit:contain; }
figcaption { font-size:.75rem; }
</style>
