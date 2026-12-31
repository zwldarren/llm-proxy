<script setup lang="ts">
import { computed } from "vue";
import { cn } from "@/lib/utils";

/**
 * The budget bar itself: one track, one fill, one progressbar role.
 *
 * Three surfaces draw this bar (API key spend cell, team member budget cell,
 * account budget banner) and each had its own copy of the markup and of the
 * ARIA wiring. Only the number's source differs between them, so only that
 * stays outside.
 *
 * The fill is a `scaleX` transform rather than a width, so the transition runs
 * on the compositor; the track's `overflow-hidden` clips a ratio above 1 (an
 * overspent budget) instead of letting the fill run past the track.
 */
const props = withDefaults(
  defineProps<{
    /** Ratio in [0, 1] (unclamped): spent/budget for `used`, remaining/limit for `remaining`. */
    ratio: number | null | undefined;
    /** Accessible name for the bar — the same sentence the row shows as title. */
    label: string;
    /** Tone of the fill (e.g. destructive once the budget is exceeded). */
    barClass?: string;
    /** Optional human-readable progress text announced to assistive tech. */
    valueText?: string;
    /** Display semantics: `used` fills as consumed, `remaining` depletes as consumed. */
    mode?: "used" | "remaining";
    /** Optional vertical reference tick ratio in [0, 1] (e.g. window time gone). */
    markerRatio?: number | null;
    class?: string;
  }>(),
  { barClass: "", valueText: undefined, mode: "used", markerRatio: undefined, class: "" }
);

const hasRatio = computed(() => Number.isFinite(props.ratio));
const clamped = () => Math.min(1, Math.max(0, props.ratio ?? 0));
const hasMarker = computed(() => Number.isFinite(props.markerRatio));
const markerClamped = computed(() => Math.min(1, Math.max(0, props.markerRatio ?? 0)));
</script>

<template>
  <div
    v-if="hasRatio"
    :class="cn('relative h-1.5 w-full rounded-full', props.class)"
    role="progressbar"
    :aria-label="label"
    :aria-valuenow="Math.round(clamped() * 100)"
    :aria-valuetext="valueText || undefined"
    aria-valuemin="0"
    aria-valuemax="100"
  >
    <div
      class="h-full w-full overflow-hidden rounded-full bg-muted-foreground/25"
      :data-meter-mode="mode"
    >
      <div
        class="h-full w-full origin-left rounded-full transition-transform motion-reduce:transition-none"
        :class="barClass"
        :style="{ transform: `scaleX(${clamped()})` }"
      />
    </div>
    <div
      v-if="hasMarker"
      class="pointer-events-none absolute top-1/2 h-[calc(100%+6px)] w-[2px] -translate-x-1/2 -translate-y-1/2 rounded-full bg-foreground/85 ring-2 ring-card"
      :style="{ left: `${markerClamped * 100}%` }"
      data-meter-marker="true"
      aria-hidden="true"
    />
  </div>
  <!-- No ratio means the spend is unknown, not zero. Keep the track as a
       visual placeholder but do not expose a progressbar value. -->
  <div
    v-else
    :class="cn('h-1.5 w-full rounded-full border border-border/60 bg-muted/40', props.class)"
    aria-hidden="true"
  />
</template>
