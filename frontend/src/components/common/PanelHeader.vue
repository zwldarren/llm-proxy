<script setup lang="ts">
import type { Component } from "vue";
import { cn } from "@/lib/utils";

/**
 * The header row of a telemetry panel: a tinted icon, the title, and whatever
 * controls the panel offers, over a hairline rule that separates the band from
 * the canvas below.
 *
 * Extracted because it was copied into four charts and the copies had already
 * drifted: two reserved the 56px band with `min-h-14` and two did not, so the
 * two canvases that sit side by side started 17px apart and the pair above
 * started on a different line again; one had switched to `items-baseline` to
 * line a monospace subtotal up with the title, which is a problem the slot
 * solves once for every caller.
 *
 * The header owns the band height and the title type scale. The caller owns
 * trailing controls, which is why they are a slot and not props: a segmented
 * control, a legend and a mono subtotal are all legitimate second columns.
 */
interface Props {
  title: string;
  /** Panel glyph, sat at the inline start of the title. */
  icon?: Component;
  /** Tint for the glyph — a semantic hue, so the panel reads as its subject. */
  iconClass?: string;
  /**
   * `band` reserves 56px so a row of panels shares one canvas baseline even
   * when only some of them carry controls. `inline` takes the height of its
   * content for a header that always matches its neighbour.
   */
  height?: "band" | "inline";
}

const props = withDefaults(defineProps<Props>(), {
  icon: undefined,
  iconClass: "text-muted-foreground",
  height: "band",
});
</script>

<template>
  <div
    :class="
      cn(
        'flex flex-wrap items-center justify-between gap-x-3 gap-y-2 border-b border-border/55 px-4 py-3 sm:px-5',
        props.height === 'band' ? 'min-h-14' : ''
      )
    "
  >
    <h2
      class="flex min-w-0 items-center gap-1.5 text-sm font-semibold text-foreground md:text-base"
    >
      <component
        :is="icon"
        v-if="icon"
        :class="cn('size-4 shrink-0', iconClass)"
        aria-hidden="true"
      />
      <span class="truncate">{{ title }}</span>
      <slot name="title" />
    </h2>

    <div v-if="$slots.default" class="flex min-w-0 flex-wrap items-center gap-2">
      <slot />
    </div>
  </div>
</template>
