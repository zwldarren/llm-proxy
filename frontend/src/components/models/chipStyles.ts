import { SELECTED_CLASS } from "@/lib/controlMetric";

/**
 * Flight-Plate chip grammar for the model console and catalog.
 *
 * Interactive quick filters use the system selected-state recipe from
 * `lib/controlMetric.ts` (SELECTED_CLASS): cobalt tint plus cobalt border, the
 * label left in foreground ink. It used to carry a local workaround comment
 * about cobalt text at 11px; the shared `--primary-ink` token means a chip no
 * longer has to reach for foreground ink to stay legible.
 *
 * Static tier badges use the action tints instead, because a tier is
 * classification data rather than an interactive state.
 */
export const FILTER_CHIP_BASE =
  "inline-flex h-7 max-sm:h-11 shrink-0 touch-target items-center gap-1.5 rounded-full border px-2.5 text-[11px] font-medium transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50";

export function filterChipClass(active: boolean): string {
  return active
    ? SELECTED_CLASS
    : "border-border/60 bg-transparent text-muted-foreground hover:border-border/80 hover:bg-muted/35 hover:text-foreground";
}

/** Static quality-tier tints; labels stay in the sans voice, values do not. */
const TIER_CHIP_CLASSES: Record<string, string> = {
  PREMIUM: "border-action-violet/30 bg-action-violet/15 text-action-violet",
  BALANCED: "border-action-blue/30 bg-action-blue/15 text-action-blue",
  ECONOMY: "border-action-teal/30 bg-action-teal/15 text-action-teal",
};

export const TIER_CHIP_BASE =
  "inline-flex items-center rounded-full border px-1.5 py-0 text-[10px] font-medium uppercase tracking-wide";

export function tierChipClass(tier?: string | null): string {
  const tint =
    (tier && TIER_CHIP_CLASSES[tier]) || "border-border/60 bg-muted/35 text-muted-foreground";
  return `${TIER_CHIP_BASE} ${tint}`;
}
