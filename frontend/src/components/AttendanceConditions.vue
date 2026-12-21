<script setup lang="ts">
import { ref, nextTick } from "vue";
import type { ChatResultItem } from "./ChatResults.vue";
import { fmtTime } from "@/utils/format";
import { previewUrl } from "@/utils/media";
const props=defineProps<{person:string; scope:string; intent:"earliest"|"latest"; record?:ChatResultItem; busy:boolean}>();
const emit=defineEmits<{search:[question:string,keepPerson:boolean]}>();
const edit=ref<"person"|"scope"|"intent"|null>(null);
const name=ref(props.person), day=ref(props.scope), intent=ref(props.intent);
const input=ref<HTMLInputElement|HTMLSelectElement>();
async function change(key:"person"|"scope"|"intent") {
  name.value=props.person; day.value=props.scope; intent.value=props.intent; edit.value=key;
  await nextTick();input.value?.focus();
}
function submit(){
  if(!name.value.trim())return;
  const question=name.value.trim()+day.value+(intent.value==="earliest"?"最早几点出现？":"最后一次几点出现？");
  edit.value=null;emit("search",question,name.value.trim()===props.person);
}
</script>
<template><section class="attendance-proof" aria-label="查询条件与抓拍">
  <div class="condition-row"><span>查询条件</span>
    <button type="button" @click="change('person')">{{ person }}</button>
    <button type="button" @click="change('scope')">{{ scope }}</button>
    <button type="button" @click="change('intent')">{{ props.intent==='earliest'?'最早出现':'最后出现' }}</button>
  </div>
  <form v-if="edit" class="condition-row" @submit.prevent="submit">
    <input v-if="edit==='person'" ref="input" v-model="name" aria-label="人员姓名" required/>
    <select v-else-if="edit==='scope'" ref="input" v-model="day" aria-label="查询时间"><option>今天</option><option>昨天</option><option>最近</option></select>
    <select v-else ref="input" v-model="intent" aria-label="出现顺序"><option value="earliest">最早出现</option><option value="latest">最后出现</option></select>
    <button type="submit" :disabled="busy">重新查询</button><button type="button" @click="edit=null">取消</button></form>
  <figure v-if="record"><img v-if="record.crop_url || record.image_url" :src="previewUrl(record.crop_url || record.image_url,320)" alt="本次查询对应的抓拍" />
    <figcaption><strong>{{ scope }}{{ props.intent==='earliest'?'最早拍到':'最后拍到' }}</strong><time>{{ fmtTime(record.recognized_at || record.captured_at) }}</time><span>{{ record.camera_name || record.location_name || '机位未记录' }}</span></figcaption>
  </figure>
</section></template>
<style scoped>
.attendance-proof{padding:12px 0;color:var(--console-text)}.condition-row{display:flex;gap:7px;flex-wrap:wrap;align-items:center;margin:0 0 8px;font-size:13px}
.condition-row button,.condition-row select,.condition-row input{border:1px solid var(--console-line);border-radius:5px;background:var(--console-blue-tint);color:var(--console-link);font:inherit;padding:5px 9px}
.condition-row button{cursor:pointer}.attendance-proof figure{display:flex;margin:12px 0;gap:12px;align-items:center}.attendance-proof img{width:94px;height:104px;background:var(--console-media);object-fit:contain;border-radius:6px}
.attendance-proof figcaption{display:grid;gap:4px}.attendance-proof time{font-variant-numeric:tabular-nums}
</style>
