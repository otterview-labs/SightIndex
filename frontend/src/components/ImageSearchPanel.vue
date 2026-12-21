<script setup lang="ts">
import { onMounted, ref } from "vue";
import { images } from "@/api/client";
import { api, jsonBody } from "@/api/http";
import type { SearchFilters, SearchResultItem } from "@/api/types";
import SearchResultCard from "@/components/SearchResultCard.vue";

const props = defineProps<{ filters: SearchFilters }>();
const target = ref("image");
const busy = ref(false);
const message = ref("");
const imageId = ref("");
const imageUrl = ref("");
const results = ref<SearchResultItem[]>([]);
const capability = ref<{ configured: boolean; indexed_images: number; indexed_crops: number } | null>(null);

onMounted(async () => {
  try { capability.value = await api("/api/search/t04/mobileclip/status"); }
  catch { message.value = "图片检索状态暂不可用"; }
});

async function upload(event: Event) {
  const input = event.target as HTMLInputElement;
  const file = input.files?.[0];
  if (!file || busy.value) return;
  busy.value = true;
  results.value = [];
  imageId.value = "";
  try {
    const body = new FormData();
    body.append("file", file);
    const image = await images.upload(body);
    imageId.value = image.id;
    imageUrl.value = image.image_url;
    message.value = "图片已上传，选择范围后查找相似候选。";
  } catch (error) { message.value = error instanceof Error ? error.message : "上传失败"; }
  finally { busy.value = false; input.value = ""; }
}

async function search() {
  if (!imageId.value || busy.value) return;
  busy.value = true;
  results.value = [];
  message.value = "正在查找相似图片…";
  try {
    const response = await api<{ items: SearchResultItem[] }>("/api/search/by-image", jsonBody({
      image_id: imageId.value, target: target.value, top_k: 10, filters: props.filters,
    }));
    results.value = response.items;
    message.value = response.items.length ? `返回 ${response.items.length} 个相似候选，需人工核验。` : "没有满足筛选条件的可用候选，未建索引的画面不会出现。";
  } catch (error) { message.value = error instanceof Error ? error.message : "图片检索失败"; }
  finally { busy.value = false; }
}

async function enqueue() {
  busy.value = true;
  try {
    const response = await api<{ queued: number }>(`/api/search/t04/mobileclip/enqueue?target=${target.value}&limit=500`, { method: "POST" });
    message.value = `已加入 ${response.queued} 张图片的后台索引任务；完成后可检索。`;
  } catch (error) { message.value = error instanceof Error ? error.message : "索引任务失败"; }
  finally { busy.value = false; }
}
</script>

<template>
  <details class="image-search-panel">
    <summary>以图搜图 · 上传图片查找相似场景或人物外观</summary>
    <p v-if="capability">图片编码器{{ capability.configured ? "已配置" : "未配置" }}，已索引 {{ capability.indexed_images }} 张整帧 / {{ capability.indexed_crops }} 张人物裁剪。</p>
    <p>共用本页相机和时间筛选；排除源图片。外观相似度不代表身份相同，多人图片请先裁剪到一个人。</p>
    <label>上传参考图 <input type="file" accept="image/*" :disabled="busy" @change="upload" /></label>
    <label>查找范围 <select v-model="target" :disabled="busy"><option value="image">整帧 / 场景</option><option value="person_crop">人物外观</option></select></label>
    <button class="button primary" type="button" :disabled="busy || !imageId || !capability?.configured" @click="search">{{ busy ? "处理中…" : "查找相似图片" }}</button>
    <button class="button ghost" type="button" :disabled="busy || !capability?.configured" @click="enqueue">补建未索引图片</button>
    <img v-if="imageUrl" :src="imageUrl" alt="已上传的参考图" style="max-width: 180px; max-height: 140px; display: block; margin-top: 12px" />
    <p role="status">{{ message }}</p>
    <div class="result-grid"><SearchResultCard v-for="(item, index) in results" :key="item.crop_id || item.image_id || index" :item="item" /></div>
  </details>
</template>
