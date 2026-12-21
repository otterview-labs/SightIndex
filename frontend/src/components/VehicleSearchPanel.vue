<script setup lang="ts">
import { ref } from "vue";
import { api, queryString } from "@/api/http";
import type { SearchFilters } from "@/api/types";
const props = defineProps<{ filters: SearchFilters }>();
const color = ref("");
const vehicleType = ref("");
const busy = ref(false);
const message = ref("车辆来自同次检测的车辆框；国内完整车牌 OCR 适配模型尚缺失。");
const items = ref<{ id: string; crop_url: string; label: string; captured_at: string | null }[]>([]);
async function search() {
  busy.value = true;
  items.value = [];
  try {
    const result = await api<{ items: typeof items.value; notice: string }>("/api/search/t04/vehicles" + queryString({
      camera_id: props.filters.camera_id || undefined,
      start_time: props.filters.start_time || undefined, end_time: props.filters.end_time || undefined,
      color: color.value, vehicle_type: vehicleType.value,
    }));
    items.value = result.items;
    message.value = `${result.items.length} 条车辆观察。${result.notice}`;
  } catch (error) { message.value = error instanceof Error ? error.message : "车辆检索失败"; }
  finally { busy.value = false; }
}
</script>
<template>
  <details class="vehicle-search-panel">
    <summary>车辆观察 · 按颜色、类型与时间查询</summary>
    <label>颜色 <select v-model="color"><option value="">全部</option><option value="black">黑色</option><option value="white">白色</option><option value="blue">蓝色</option><option value="red">红色</option><option value="gray">灰色</option><option value="silver">银色</option></select></label>
    <label>类型 <select v-model="vehicleType"><option value="">全部</option><option value="car">轿车</option><option value="truck">卡车</option><option value="bus">巴士</option><option value="motorcycle">摩托车</option><option value="bicycle">自行车</option></select></label>
    <button type="button" class="button ghost" :disabled="busy" @click="search">{{ busy ? "查询中…" : "查询车辆" }}</button>
    <p role="status">{{ message }}</p>
    <div class="result-grid"><article v-for="item in items" :key="item.id"><img :src="item.crop_url" :alt="item.label" style="max-width: 240px; max-height: 180px" /><p>{{ item.label }} · {{ item.captured_at || "时间未知" }}</p></article></div>
  </details>
</template>
