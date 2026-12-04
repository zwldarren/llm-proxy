<script setup lang="ts">
import type { Component } from "vue";
import { cn } from "@/lib/utils";

/**
 * One of the one-click incident triage pills in the Logs tab row.
 *
 * Extracted from four near-duplicate blocks: the same pair rendered twice, once
 * for phones (`text-[11px]`) and once for desktop (`text-xs`), so the same
 * control was two different sizes depending on the viewport. Both copies also
 * pinned `h-7` inside an `h-10` tab row, so the pill sat 12px shorter than the
 * metric of the row it lives in — the exact drift DESIGN.md §Control metrics
 * calls an accident.
 *
 * The pill takes its row's metric (`h-9`), so a phone and a desktop show the
 * same control, and the type stays on the one Label scale rather than a second
 * 11px one. Its pressed state is semantic (error / corridor / neutral), because
 * these pills report a *condition*, not a selection — the cobalt selection
 * recipe would make a triage filter look like a chosen value.
 */
interface Props {
  /** Label text, always present: the tint is redundant, the word is the signal. */
  label: string;
  /** Leading glyph, sized to the row. */
  icon: Component;
  /** Whether the condition this pill reports is currently active. */
  active: boolean;
  /** Tint family for the pressed state. */
  tone: "error" | "corridor" | "neutral";
  /** Set the label in the mono voice for a technical token (e.g. `4xx/5xx`). */
  mono?: boolean;
  /** Extra classes for the root, merged onto the pill. */
  class?: string;
}

withDefaults(defineProps<Props>(), { class: undefined, mono: false });

const TONES = {
  error: "bg-status-error/15 text-status-error border-status-error/40",
  corridor: "bg-corridor-magenta/15 text-corridor-magenta border-corridor-magenta/40",
  neutral: "bg-primary/15 text-foreground border-primary/45",
} as const;

const BASE =
  "inline-flex shrink-0 cursor-pointer items-center gap-1.5 rounded-full border px-2.5 text-xs font-medium transition-colors focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-none";
</script>

<template>
  <button
    type="button"
    :class="
      cn(
        BASE,
        'touch-target h-9',
        active
          ? TONES[tone]
          : 'border-border/70 bg-transparent text-muted-foreground hover:bg-muted/40 hover:text-foreground',
        $props.class
      )
    "
    :aria-pressed="active"
  >
    <component :is="icon" class="size-3.5" aria-hidden="true" />
    <span :class="mono ? 'font-mono tabular-nums' : undefined">{{ label }}</span>
  </button>
</template>
