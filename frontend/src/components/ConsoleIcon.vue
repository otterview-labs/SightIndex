<script setup lang="ts">
const shapes = {
  home: "M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z",
  monitor: "M3 6h13v12H3z M16 10l5-3v10l-5-3",
  search: "M16.5 16.5 21 21 M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 0 1 15 0Z",
  observations: "M4 4h16v16H4z M4 9h16 M9 9v11 M4 14h16",
  faces: "M3 8V4h4 M17 4h4v4 M3 16v4h4 M17 20h4v-4 M15 10a3 3 0 1 1-6 0 3 3 0 0 1 6 0Z M7 17c2-4 8-4 10 0",
  reid: "M3 8V4h4 M17 4h4v4 M3 16v4h4 M17 20h4v-4 M14.2 8a2.2 2.2 0 1 1-4.4 0 2.2 2.2 0 0 1 4.4 0Z M7.5 17l1.2-3.5c.7-2 6-2 6.6 0l1.2 3.5",
  chat: "M4 4h16v13H9l-5 4z M8 9h8 M8 12h5",
  logo: "M3 9V4h5 M16 4h5v5 M3 15v5h5 M16 20h5v-5 M16 12a4 4 0 1 1-8 0 4 4 0 0 1 8 0Z",
  menu: "M3 6h18 M3 12h18 M3 18h18",
  close: "M5 5l14 14 M19 5 5 19",
  arrow: "M5 12h14 M13 6l6 6-6 6",
  chevron: "m9 6 6 6-6 6",
  docs: "M8 3h9l3 3v15H5V3z M14 3v5h6 M8 12h8 M8 16h6",
  spark: "m10 3 1.8 5.2L17 10l-5.2 1.8L10 17l-1.8-5.2L3 10l5.2-1.8z M18 14l.9 2.5L21 17.5l-2.1.8L18 21l-.9-2.7-2.1-.8 2.1-1z",
  play: "M7 4.5 20 12 7 19.5Z",
  filters: "M3 7h8m4 0h6 M3 17h3m4 0h11 M15 7a2 2 0 1 1-4 0 2 2 0 0 1 4 0Z M10 17a2 2 0 1 1-4 0 2 2 0 0 1 4 0Z",
  calendar: "M4 6h16v15H4z M8 3v6 M16 3v6 M4 11h16",
  vehicle: "m5 9 2-5h10l2 5 M4 10h16v7H4z M6 17v3 M18 17v3 M7 13h2 M15 13h2",
  dense: "M3 3h18v18H3z M9 3v18 M15 3v18 M3 9h18 M3 15h18",
  info: "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0Z M12 11v6 M12 7h.01",
  photo: "M3 4h18v16H3z M3 17l5-5 4 4 3-3 6 6 M16 9h.01",
} as const;
defineProps<{name:keyof typeof shapes}>();
</script>
<template><svg class="console-icon" width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path :d="shapes[name]" /></svg></template>
