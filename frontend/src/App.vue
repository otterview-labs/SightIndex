<script setup lang="ts">
import { computed, ref, watch } from "vue";
import { RouterView, useRoute, useRouter } from "vue-router";
import ConsoleNav from "@/components/ConsoleNav.vue";
import ConsoleIcon from "@/components/ConsoleIcon.vue";
import { SECTIONS } from "@/router";
import { isAttendanceQuery } from "@/utils/searchIntent";
import { useToast } from "@/composables/useToast";

const { toasts } = useToast();
const router = useRouter();
const route = useRoute();
const section = computed(() => SECTIONS.find(s => s.name === route.name));
const drawer = ref<HTMLDialogElement>();
const mobileOpen = ref(false);
const quick = ref("");
function search() {
  const q = quick.value.trim();
  if (q) void router.push({name:isAttendanceQuery(q) ? "chat" : "search",query:{q}});
}
function openMenu() { drawer.value?.showModal(); mobileOpen.value = true; }
function closeMenu() { drawer.value?.close(); }
watch(() => route.fullPath, () => { closeMenu(); quick.value = ""; });
</script>
<template>
  <div class="console-layout">
    <aside class="console-sidebar"><ConsoleNav /></aside>
    <div class="console-stage">
      <header class="console-header">
        <button type="button" class="console-menu" aria-label="打开导航" :aria-expanded="mobileOpen" aria-controls="mobile-navigation" @click="openMenu"><ConsoleIcon name="menu" /></button>
        <div class="console-crumb"><span>{{ section?.group }}</span><ConsoleIcon name="chevron" /><strong>{{ section?.label }}</strong></div>
        <form class="console-quick" role="search" @submit.prevent="search"><ConsoleIcon name="search" /><input v-model="quick" aria-label="全局搜索" placeholder="搜索画面或按姓名提问…" /></form>
        <div id="page-actions" class="console-actions"></div>
      </header>
      <RouterView v-slot="{ Component }">
        <KeepAlive include="ChatView"><component :is="Component" /></KeepAlive>
      </RouterView>
    </div>
  </div>
  <dialog ref="drawer" id="mobile-navigation" class="console-drawer" aria-label="应用导航" @close="mobileOpen=false" @click.self="closeMenu">
    <div><button type="button" aria-label="关闭导航" class="console-menu close-nav" @click="closeMenu"><ConsoleIcon name="close" /></button><ConsoleNav @navigate="closeMenu"/></div>
  </dialog>
  <div class="toast-host" aria-live="polite"><div v-for="item in toasts" :key="item.id" class="toast" :class="item.tone">{{ item.message }}</div></div>
</template>
