<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, watch } from "vue";
import { useRoute } from "vue-router";

const route = useRoute();
const page = computed(() => String(route.name));
const names: Record<string,string> = {monitor:"监控",faces:"人脸库",reid:"以图找人",chat:"问图"};
const pick = ref(1);
const query = ref("");
const answer = ref("");
const video = ref<HTMLVideoElement>();
const failed = ref(false);
const stream = "https://test-streams.mux.dev/x36xhzz/x36xhzz.m3u8";
let destroy: (() => void) | undefined;
function ask(text: string) {
  query.value = text;
  answer.value = /深色|几|多少|衣服/.test(text) ? "样例中检测到 2 个人物框，两人的上衣都标为深色。原图有 4 人，检测框数不能代表实际人数。" :
    /来源|哪里|拍摄/.test(text) ? "两张裁剪图来自同一张 NASA 公开照片，与监控测试流无关。" : "当前只支持下方样例问题。";
}
async function load() {
  destroy?.();
  destroy = undefined;
  pick.value = route.query.person === "2" ? 2 : 1;
  answer.value = query.value = "";
  if (page.value === "chat" && typeof route.query.q === "string") ask(route.query.q);
  const el = video.value;
  if (!el || page.value !== "monitor") return;
  failed.value = false;
  if (el.canPlayType("application/vnd.apple.mpegurl")) { el.src = stream; return; }
  const { default: Hls } = await import("hls.js");
  if (video.value !== el) return;
  if (!Hls.isSupported()) { failed.value = true; return; }
  const hls = new Hls({enableWorker:false, startLevel:1});
  destroy = () => hls.destroy();
  hls.on(Hls.Events.ERROR, (_, e) => { if (e.fatal) failed.value = true; });
  hls.loadSource(stream);
  hls.attachMedia(el);
}
onMounted(load);
watch(() => route.fullPath, load, {flush:"post"});
onUnmounted(() => destroy?.());
</script>
<template>
  <main class="console-home">
    <header class="console-page-title"><h1>{{ names[page] }}</h1>
      <p>{{ page === 'monitor' ? '公开 HLS 点播测试流 · 可拖动进度回放' : '模拟体验 · NASA 公开样例，未运行识别模型' }}</p>
    </header>
    <section class="home-card sample">
      <template v-if="page === 'monitor'">
        <video ref="video" controls autoplay muted playsinline loop @error="failed=true" @playing="failed=false" />
        <p v-if="failed">测试流暂时不可用。<button class="button" @click="load">重新加载</button></p>
        <p>Big Buck Bunny · © Blender Foundation · <a href="https://creativecommons.org/licenses/by/3.0/">CC BY 3.0</a> · <a href="https://test-streams.mux.dev/">Mux 测试流</a> · 与抓拍样例独立</p>
      </template>
      <template v-else>
        <div v-if="page === 'chat'">
          <form @submit.prevent="ask(query)"><input v-model="query" placeholder="询问样例照片" required><button class="button primary">提问</button></form>
          <button v-for="q in ['有几人穿深色上衣？','图片来源是哪里？']" :key="q" class="button" @click="ask(q)">{{q}}</button>
          <p aria-live="polite">{{answer}}</p>
        </div>
        <p v-else>{{ page === 'faces' ? '选择样例档案，查看人物抓拍并发起找人。' : '切换参考图，核对同一原图中的另一位人物。' }}</p>
        <div class="pair">
          <button v-for="n in [1,2]" :key="n" :aria-pressed="pick===n" @click="pick=n">
            <img :src="'/data/crops/crop-'+n+'.png'" :alt="'样例人物 '+n">
            样例 0{{n}} · {{page==='reid' ? (pick===n?'参考图':'对照图 · 不同人') : '深色上衣'}}
          </button>
        </div>
        <RouterLink v-if="page!=='reid'" class="button primary" :to="'/reid?person='+pick">用样例 0{{pick}} 找人</RouterLink>
        <RouterLink v-else class="button primary" to="/observations">查看抓拍记录</RouterLink>
      </template>
    </section>
  </main>
</template>
<style scoped>
.sample{padding:22px;text-align:center}
.sample video{width:100%;max-height:65vh;background:#111;border-radius:12px;aspect-ratio:16/9}
.sample p{margin:14px 0;color:#475569}
.sample a:not(.button){color:#245bd8}
.sample input{padding:10px;border:1px solid #ccd6e6;border-radius:10px;width:min(65%,480px)}
.sample .button{margin:6px}
.pair{display:flex;justify-content:center;gap:16px;margin:18px auto}
.pair button{width:min(46%,320px);background:#f4f7fb;padding:10px;border:2px solid transparent;border-radius:14px;cursor:pointer}
.pair button[aria-pressed=true]{border-color:#3065df;color:#214bc4}
.pair img{display:block;width:100%;height:clamp(170px,40vh,420px);object-fit:contain;margin-bottom:10px}
</style>
