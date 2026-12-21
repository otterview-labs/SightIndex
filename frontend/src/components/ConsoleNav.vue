<script setup lang="ts">
import { PUBLIC_DEMO } from "@/demo";
import { RouterLink } from "vue-router";
import ConsoleIcon from "./ConsoleIcon.vue";
import { SECTIONS } from "@/router";
const groups = [...new Set(SECTIONS.map(section => section.group))];
defineEmits<{navigate:[]}>();
</script>
<template>
  <RouterLink class="console-brand" to="/" @click="$emit('navigate')">
    <span class="console-mark"><ConsoleIcon name="logo" /></span>
    <span><strong>SightIndex</strong><small>{{ PUBLIC_DEMO ? "公开样例 · 只读" : "视频分析控制台" }}</small></span>
  </RouterLink>
  <nav class="console-nav" aria-label="主导航">
    <div v-for="group in groups" :key="group">
      <p>{{ group }}</p>
      <RouterLink v-for="section in SECTIONS.filter(s => s.group === group)" :key="section.name" :to="section.path" @click="$emit('navigate')">
        <ConsoleIcon :name="section.name" />{{ section.label }}
      </RouterLink>
    </div>
  </nav>
  <a v-if="PUBLIC_DEMO" class="console-docs" href="https://github.com/otterview-labs/SightIndex">GitHub ↗</a>
  <a v-else class="console-docs" href="/docs" target="_blank" rel="noreferrer"><ConsoleIcon name="docs" />接口文档<span aria-hidden="true">↗</span></a>
</template>
