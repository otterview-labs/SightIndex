import { ref } from "vue";

import { images } from "@/api/client";

export interface VideoPlayerState {
  videoUrl: string;
  offsetMs: number;
  exact: boolean;
  caption: string;
}

/** Resolve stored media and its verified offset through the playback API. */
export function useVideoPlayer() {
  const activeVideo = ref<VideoPlayerState | null>(null);
  const resolvingImageId = ref("");
  let requestId = 0;

  async function openVideoAt(options: {
    imageId: string;
    caption?: string;
  }) {
    const current = ++requestId;
    resolvingImageId.value = options.imageId;
    try {
      const position = await images.playback(options.imageId);
      if (current !== requestId) return;
      const offset = position.offset_seconds;
      if (!position.available || !position.video_url || offset == null
          || !Number.isFinite(offset) || offset < 0) {
        throw new Error("该画面没有可用的录像或时间位置");
      }
      activeVideo.value = {
        videoUrl: position.video_url,
        offsetMs: offset * 1000,
        exact: true,
        caption: options.caption ?? "",
      };
    } catch (error) {
      if (current === requestId) throw error;
    } finally {
      if (current === requestId) resolvingImageId.value = "";
    }
  }

  function closeVideo() {
    requestId++;
    resolvingImageId.value = "";
    activeVideo.value = null;
  }

  return { activeVideo, resolvingImageId, openVideoAt, closeVideo };
}
