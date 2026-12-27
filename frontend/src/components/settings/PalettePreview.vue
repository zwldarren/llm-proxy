<script setup lang="ts">
import type { CSSProperties } from "vue";
import type { PalettePreviewColors } from "@/constants/themes";

defineProps<{
  light: PalettePreviewColors;
  dark: PalettePreviewColors;
}>();

const toVars = (s: PalettePreviewColors): CSSProperties =>
  ({
    "--pv-bg": s.bg,
    "--pv-sb": s.sidebar,
    "--pv-card": s.card,
    "--pv-border": s.border,
    "--pv-fg": s.foreground,
    "--pv-muted": s.muted,
    "--pv-primary": s.primary,
  }) as CSSProperties;
</script>

<template>
  <!-- Decorative diptych: left half previews light mode, right half dark mode. -->
  <div
    class="grid h-28 grid-cols-2 overflow-hidden rounded-lg border border-border/60 select-none"
    aria-hidden="true"
  >
    <div
      v-for="(mode, idx) in ['light', 'dark']"
      :key="mode"
      class="pv-pane flex min-w-0 text-left"
      :class="idx === 0 ? 'border-r border-black/10' : ''"
      :style="toVars(mode === 'light' ? light : dark)"
    >
      <div class="pv-rail flex w-9 shrink-0 flex-col gap-1.5 border-r p-1.5">
        <div class="pv-brand mb-0.5 size-3.5 rounded-[4px]" />
        <div class="pv-active flex items-center gap-1 rounded-[3px] px-1 py-1">
          <span class="pv-dot size-1.5 shrink-0 rounded-full" />
          <span class="pv-active-line h-1 flex-1 rounded-full" />
        </div>
        <div class="px-1"><div class="pv-nav-line h-1 w-3/4 rounded-full" /></div>
        <div class="px-1"><div class="pv-nav-line h-1 w-1/2 rounded-full" /></div>
      </div>

      <div class="flex min-w-0 flex-1 flex-col gap-1.5 p-2">
        <div class="flex items-center justify-between">
          <div class="pv-title h-1.5 w-10 rounded-full" />
          <div class="pv-chip h-3 w-7 rounded-[4px] border" />
        </div>
        <div class="grid grid-cols-2 gap-1.5">
          <div class="pv-card rounded-[5px] border p-1.5">
            <div class="pv-sub-line h-1 w-2/3 rounded-full" />
            <div class="pv-metric mt-1 h-1.5 w-1/2 rounded-[2px]" />
          </div>
          <div class="pv-card rounded-[5px] border p-1.5">
            <div class="pv-sub-line h-1 w-1/2 rounded-full" />
            <div class="pv-metric-soft mt-1 h-1.5 w-3/4 rounded-[2px]" />
          </div>
        </div>
        <div
          class="pv-card flex flex-1 flex-col justify-center gap-1 rounded-[5px] border px-1.5 py-1"
        >
          <div v-for="w in ['78%', '56%', '36%']" :key="w" class="flex items-center gap-1.5">
            <div class="pv-sub-line h-1 w-4 shrink-0 rounded-full" />
            <div class="pv-track h-1.5 min-w-0 flex-1 overflow-hidden rounded-full">
              <div class="pv-fill h-full rounded-full" :style="{ width: w }" />
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.pv-pane {
  background-color: var(--pv-bg);
}
.pv-rail {
  background-color: var(--pv-sb);
  border-color: var(--pv-border);
}
.pv-brand,
.pv-dot {
  background-color: var(--pv-primary);
}
.pv-active {
  background-color: color-mix(in srgb, var(--pv-primary) 18%, transparent);
}
.pv-active-line {
  background-color: var(--pv-fg);
  opacity: 0.75;
}
.pv-nav-line {
  background-color: var(--pv-fg);
  opacity: 0.25;
}
.pv-title {
  background-color: var(--pv-fg);
  opacity: 0.8;
}
.pv-chip {
  border-color: var(--pv-border);
  background-color: var(--pv-card);
}
.pv-card {
  background-color: var(--pv-card);
  border-color: var(--pv-border);
}
.pv-sub-line {
  background-color: var(--pv-fg);
  opacity: 0.32;
}
.pv-metric {
  background-color: var(--pv-primary);
}
.pv-metric-soft {
  background-color: var(--pv-fg);
  opacity: 0.55;
}
.pv-track {
  background-color: var(--pv-muted);
}
.pv-fill {
  background-color: var(--pv-primary);
  opacity: 0.75;
}
</style>
