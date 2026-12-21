<script setup lang="ts">
import { computed, ref } from "vue";
import type { SearchResultItem } from "@/api/types";
import ConsoleIcon from "@/components/ConsoleIcon.vue";
import VideoPlaybackButton from "@/components/VideoPlaybackButton.vue";
import { useSummary } from "@/composables/useSummary";
import { structuredAttributeChips } from "@/utils/attributes";
import { previewUrl } from "@/utils/media";
import { fmtTime, formatScore } from "@/utils/format";

const props = defineProps<{
  item: SearchResultItem & { duplicate_crop_ids?: string[] };
  semantic?: boolean;
}>();

const { streams } = useSummary();
const imageUrl = computed(() => props.item.crop_url || props.item.image_url || "");
const failedPreview = ref("");
const source = computed(() => props.item.camera_id ? streams.value.find(s => s.camera_id === props.item.camera_id) : null);
const camera = computed(() => props.item.camera_name || source.value?.name || "未记录机位");
const location = computed(() => props.item.location_name || (
  props.item.location_id && source.value?.location_id === props.item.location_id ? source.value.location_name : ""
));
const title = computed(() => props.item.person_name || (props.item.crop_id ? camera.value : "原图"));
const subtitle = computed(() => props.item.person_name
  ? [camera.value, location.value].filter(Boolean).join(" · ")
  : location.value);
const timestamp = computed(() => {
  const value = props.item.captured_at;
  return value && Number.isFinite(Date.parse(value)) ? fmtTime(value) : "未记录时间";
});
const chips = computed(() => structuredAttributeChips(props.item.attributes));
</script>

<template>
  <article class="capture-card">
    <div class="capture-media">
      <a v-if="imageUrl" class="capture-original" :href="imageUrl" target="_blank" rel="noreferrer" :aria-label="'查看原图，' + title + '，' + timestamp">
        <img v-if="failedPreview !== imageUrl" :src="previewUrl(imageUrl, 640)" :alt="title + '抓拍'" loading="lazy" decoding="async" @error="failedPreview = imageUrl" />
        <span v-else class="capture-missing">预览加载失败 · 查看原图</span>
      </a>
      <span v-else class="capture-missing">暂无画面</span>
      <span v-if="item.score != null" class="capture-score">{{ semantic ? '相似度' : '得分' }} {{ semantic ? item.score.toFixed(3) : formatScore(item.score) }}</span>
      <time class="capture-time" :datetime="item.captured_at || undefined">{{ timestamp }}</time>
    </div>
    <div class="capture-caption">
      <div class="capture-labels">
        <strong :title="title">{{ title }}</strong>
        <span v-if="subtitle" :title="subtitle">{{ subtitle }}</span>
      </div>
      <VideoPlaybackButton v-if="item.crop_id || item.image_id" :crop-id="item.crop_id || undefined" :image-id="item.crop_id ? undefined : item.image_id || undefined">
        <ConsoleIcon name="play" /><span>回放</span>
      </VideoPlaybackButton>
    </div>
    <div v-if="semantic || item.duplicate_crop_ids?.length || chips.length || item.embedding_rerank_score != null || item.rerank_score != null || item.rerank_reason" class="capture-details">
      <p v-if="semantic">{{ item.crop_id ? "人物语义候选" : "原图语义候选" }}</p>
      <p v-if="item.duplicate_crop_ids?.length">合并 {{ item.duplicate_crop_ids.length }} 条同内容记录</p>
      <span v-if="item.embedding_rerank_score != null">向量 {{ formatScore(item.embedding_rerank_score) }}</span>
      <span v-if="item.rerank_score != null">重排 {{ formatScore(item.rerank_score) }}</span>
      <span v-for="chip in chips" :key="chip.label + chip.value">{{ chip.label }} · {{ chip.value }}</span>
      <p v-if="item.rerank_reason">{{ item.rerank_reason }}</p>
    </div>
  </article>
</template>
