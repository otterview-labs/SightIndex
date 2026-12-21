import { createRouter, createWebHistory, type RouteRecordRaw } from "vue-router";
import { PUBLIC_DEMO } from "@/demo";

export const SECTIONS = [
  { path: "/", name: "home", group: "工作台", label: "首页", title: "搜索画面" },
  { path: "/monitor", name: "monitor", group: "工作台", label: "监控", title: "视频分析台" },
  { path: "/search", name: "search", group: "检索与核对", label: "搜索", title: "搜索" },
  { path: "/observations", name: "observations", group: "检索与核对", label: "观察表", title: "观察表" },
  { path: "/faces", name: "faces", group: "人员管理", label: "人脸库", title: "人脸库" },
  { path: "/reid", name: "reid", group: "检索与核对", label: "以图找人", title: "以图找人" },
  { path: "/chat-ui", name: "chat", group: "检索与核对", label: "问图", title: "问图" },
] as const;

const routes: RouteRecordRaw[] = [
  { path: "/", name: "home", component: () => import("@/views/HomeView.vue") },
  { path: "/monitor", name: "monitor", component: PUBLIC_DEMO ? () => import("@/views/SampleView.vue") : () => import("@/views/MonitorView.vue") },
  { path: "/search", name: "search", component: () => import("@/views/SearchView.vue") },
  {
    path: "/observations",
    name: "observations",
    component: () => import("@/views/ObservationsView.vue"),
  },
  { path: "/faces", name: "faces", component: PUBLIC_DEMO ? () => import("@/views/SampleView.vue") : () => import("@/views/FacesView.vue") },
  { path: "/reid", name: "reid", component: PUBLIC_DEMO ? () => import("@/views/SampleView.vue") : () => import("@/views/ReidView.vue") },
  { path: "/chat-ui", name: "chat", component: PUBLIC_DEMO ? () => import("@/views/SampleView.vue") : () => import("@/views/ChatView.vue") },
  { path: "/chat", redirect: "/chat-ui" },
  { path: "/:pathMatch(.*)*", redirect: "/" },
];

export const router = createRouter({
  history: createWebHistory(),
  routes,
  scrollBehavior: () => ({ top: 0 }),
});

router.afterEach((to) => {
  const section = SECTIONS.find((item) => item.name === to.name);
  document.title = section ? `SightIndex ${section.title}` : "SightIndex 视频分析台";
});
