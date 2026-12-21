<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, useTemplateRef, watch } from "vue";

export interface FaceBox {
  x?: number | null;
  y?: number | null;
  width?: number | null;
  height?: number | null;
}

import { previewUrl } from "@/utils/media";

const props = defineProps<{
  src: string;
  alt?: string;
  faceBox?: FaceBox | null;
  linkClass?: string;
  previewSize?: 320 | 640;
}>();

const emit = defineEmits<{
  loadMetric: [metric: { duration_ms: number; status: "loaded" | "failed"; preview_fallback: boolean }];
}>();
let loadStarted = performance.now();
let metricReported = false;
function reportLoad(status: "loaded" | "failed") {
  if (metricReported) return;
  metricReported = true;
  emit("loadMetric", {
    duration_ms: Math.max(0, performance.now() - loadStarted),
    status, preview_fallback: originalFallback.value,
  });
}

const frame = useTemplateRef<HTMLAnchorElement>("frame");
const image = useTemplateRef<HTMLImageElement>("image");
const boxStyle = ref<Record<string, string>>({});
const loading = ref(true);
const failed = ref(false);
const originalFallback = ref(false);
const displaySrc = computed(() =>
  props.previewSize && !props.faceBox && !originalFallback.value
    ? previewUrl(props.src, props.previewSize) : props.src,
);
function loaded() {
  loading.value = false;
  failed.value = false;
  reportLoad("loaded");
  position();
}
function imageError() {
  if (!originalFallback.value && displaySrc.value !== props.src) {
    originalFallback.value = true;
    return;
  }
  loading.value = false;
  failed.value = true;
  reportLoad("failed");
}
watch(() => props.src, () => {
  loadStarted = performance.now();
  metricReported = false;
  loading.value = true;
  failed.value = false;
  originalFallback.value = false;
});


function position() {
  const frameEl = frame.value;
  const imageEl = image.value;
  const box = props.faceBox;
  if (!frameEl || !imageEl || !box) return;
  if (!imageEl.naturalWidth || !imageEl.naturalHeight) return;

  const rect = frameEl.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  const imageRatio = imageEl.naturalWidth / imageEl.naturalHeight;
  const frameRatio = rect.width / rect.height;
  const renderedWidth = frameRatio > imageRatio ? rect.height * imageRatio : rect.width;
  const renderedHeight = frameRatio > imageRatio ? rect.height : rect.width / imageRatio;
  const offsetX = (rect.width - renderedWidth) / 2;
  const offsetY = (rect.height - renderedHeight) / 2;
  const scaleX = renderedWidth / imageEl.naturalWidth;
  const scaleY = renderedHeight / imageEl.naturalHeight;

  boxStyle.value = {
    left: `${Number(box.x ?? 0) * scaleX + offsetX}px`,
    top: `${Number(box.y ?? 0) * scaleY + offsetY}px`,
    width: `${Number(box.width ?? 0) * scaleX}px`,
    height: `${Number(box.height ?? 0) * scaleY}px`,
  };
}

let observer: ResizeObserver | undefined;

onMounted(() => {
  if (image.value?.complete && image.value.naturalWidth) loaded();
  position();
  observer = new ResizeObserver(position);
  if (frame.value) observer.observe(frame.value);
});

onBeforeUnmount(() => observer?.disconnect());

watch(() => [props.src, props.faceBox], position);
</script>

<template>
  <a
    ref="frame"
    :class="[linkClass ?? 'observation-thumb', 'thumb-frame']"
    :href="src"
    target="_blank"
    rel="noreferrer"
  >
    <img
      v-if="src"
      ref="image"
      :src="displaySrc"
      :class="{ 'thumb-failed': failed }"
      :alt="alt ?? '裁剪图'"
      loading="lazy"
      decoding="async"
      @load="loaded"
      @error="imageError"
    />
    <span v-else>无图</span>
    <span v-if="src && loading" class="thumb-state" role="status">图片加载中…</span>
    <span v-if="failed" class="thumb-state">图片暂不可用，点击查看原图</span>
    <span v-if="faceBox && !failed && !loading" class="face-bbox" :style="boxStyle"></span>
  </a>
</template>

<style scoped>
.thumb-frame { position: relative; }
.thumb-state { position: absolute; inset: 0; display: grid; place-items: center; padding: 8px; background: var(--surface-soft, #f2f4f7); color: var(--muted, #667085); font-size: 12px; text-align: center; pointer-events: none; }
.thumb-failed { visibility: hidden; }
</style>
