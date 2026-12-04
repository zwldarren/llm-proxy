/**
 * Categorical color scale for data-viz surfaces (Usage trends chart series
 * and the hue dots in its model filter).
 *
 * Ten curated Flight-Plate slots cycle after the first ten ranked names, in
 * evenly spaced 27° steps across the arc 60°–305°. The arc is a deliberate
 * exclusion of the semantic hues: 0–60° carries `--status-error` (4°),
 * `--status-warning` / `--action-amber` (36°), and 308–352° carries
 * `--corridor-magenta` (330°). A chart series may never be mistaken for a
 * status signal or a fallback corridor, so magenta is absent from this scale.
 *
 * Each slot is tuned for the ground it draws on: the panel composite
 * (`--card/85` over `--background`), the bare `--background`, `--muted`, and
 * the solid `--card`. Marks clear WCAG 1.4.11 non-text 3:1 on every ground
 * (dark ≥5.06:1, light ≥4.10:1); axis labels and legends use ink tokens, not
 * the slot color, so no slot has to carry small-text AA.
 *
 * Adjacent slots are 27° apart and alternate saturation and lightness, so a
 * pair that reads similar in hue still separates in tone.
 */

/** Rank order hops roughly half the arc, so a Top-5 chart spreads instead of clustering. */
const RANK_ORDER = [2, 7, 4, 9, 0, 5, 3, 8, 1, 6] as const;

/** Hue positions: an even 27° ladder over the permitted 60°–305° arc. */
const HUES = [60, 87, 114, 141, 169, 196, 223, 250, 278, 305] as const;

const NAMES = {
  60: "Chartreuse",
  87: "Citron Lime",
  114: "Signal Green",
  141: "Field Green",
  169: "Telemetry Teal",
  196: "Sky Cyan",
  223: "Flight Cobalt",
  250: "Iris Violet",
  278: "Wisteria Violet",
  305: "Orchid",
} as const;

const SATURATIONS = {
  60: 62,
  87: 56,
  114: 60,
  141: 56,
  169: 60,
  196: 56,
  223: 84,
  250: 76,
  278: 58,
  305: 62,
} as const;

const LIGHTNESS_DARK = {
  60: 39.2,
  87: 41.8,
  114: 42.2,
  141: 42.8,
  169: 41.6,
  196: 65.9,
  223: 76.1,
  250: 79.8,
  278: 75.3,
  305: 70.7,
} as const;

const LIGHTNESS_LIGHT = {
  60: 28.5,
  87: 31.5,
  114: 31.9,
  141: 32.5,
  169: 31.2,
  196: 24.6,
  223: 34.9,
  250: 38,
  278: 34.4,
  305: 31.4,
} as const;

const buildSlots = (lightness: Record<number, number>): readonly string[] =>
  RANK_ORDER.map((rank) => {
    const hue = HUES[rank]!;
    return `hsl(${hue} ${SATURATIONS[hue]}% ${lightness[hue]}%)`;
  });

const FLIGHT_PLATE_SLOTS_DARK = buildSlots(LIGHTNESS_DARK);
const FLIGHT_PLATE_SLOTS_LIGHT = buildSlots(LIGHTNESS_LIGHT);

export const FLIGHT_PLATE_SLOT_NAMES = RANK_ORDER.map((rank) => NAMES[HUES[rank]!]);

/**
 * Fallback for names outside the scale's set — the `--status-unknown` Neutral
 * Slate token, resolved per theme so unknown series match the rest of the UI.
 */
const FALLBACK_DARK = "hsl(216 16% 62%)";
const FALLBACK_LIGHT = "hsl(220 14% 40%)";

type CategoricalColorScale = (name: string, isDark: boolean) => string;

/**
 * Build a color scale over a ranked set of category names.
 *
 * @param names Category names in priority order (e.g. ranked by usage) — the
 * first 10 receive the curated Flight-Plate slot colors.
 *
 * Stability contract: the same ranked list always yields the same name→color
 * mapping, so a category keeps its color across Top-5/Top-10/filter toggles
 * and page reloads, and chart series match the hue dots in the model filter.
 */
export function createCategoricalColorScale(names: readonly string[]): CategoricalColorScale {
  const indexByName = new Map(names.map((name, i) => [name, i]));

  return (name, isDark) => {
    const rank = indexByName.get(name);
    if (rank === undefined) return isDark ? FALLBACK_DARK : FALLBACK_LIGHT;

    const palette = isDark ? FLIGHT_PLATE_SLOTS_DARK : FLIGHT_PLATE_SLOTS_LIGHT;
    return palette[rank % palette.length]!;
  };
}

/** Add alpha to an `hsl(H S% L%)` color string for translucent area fills. */
export function withAlpha(hslColor: string, alpha: number): string {
  if (hslColor.endsWith(")")) {
    return `${hslColor.slice(0, -1)} / ${alpha})`;
  }
  return hslColor;
}
