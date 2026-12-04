<script setup lang="ts">
import { computed } from "vue";
import { cn } from "@/lib/utils";

/**
 * The telemetry panel surface, as a component instead of a class name.
 *
 * DESIGN.md §Elevation pins the recipe — 1px `--border/65`, `bg-card/85`, and a
 * lit top edge in dark mode — and `.flight-card` in `main.css` is still that
 * recipe's single definition. This component exists because the recipe was
 * being *reproduced* by hand wherever a surface was not quite a card: the two
 * compact "telemetry rails" under the KPI band spelled out
 * `rounded-xl border border-border/60 bg-card/55` and both dropped the lit
 * edge, so on the dark theme they sat flatter than the panels beside them.
 *
 * `variant` names those cases rather than leaving callers to re-derive them:
 * - `card` — the panel surface above.
 * - `rail` — the same surface on a lighter ground, for a strip of secondary
 *   instruments that should not compete with the cards above it.
 * - `bare` — no surface at all, for a panel that must disappear when it has
 *   nothing to show (the trends chart before its first bucket).
 *
 * Layout stays with the caller: this owns the surface only, so `p-4`,
 * `overflow-hidden` or `divide-y` are passed as attributes and merge onto the
 * root rather than replacing it.
 */
interface Props {
  /** The element to render. Panels are sections; inline surfaces may be divs. */
  as?: string;
  variant?: "card" | "rail" | "bare";
}

const props = withDefaults(defineProps<Props>(), {
  as: "section",
  variant: "card",
});

const surfaceClass = computed(() => {
  if (props.variant === "bare") return "";
  // The rail's lighter ground and softer edge are utilities, so they win over
  // the `.flight-card` components-layer recipe without restating it.
  if (props.variant === "rail") return "flight-card border-border/60 bg-card/55";
  return "flight-card";
});
</script>

<template>
  <component :is="as" :class="cn(surfaceClass)"> <slot /> </component>
</template>
