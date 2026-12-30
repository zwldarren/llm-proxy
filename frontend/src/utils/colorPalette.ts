/**
 * Categorical color scale for data-viz surfaces (Usage trends chart series
 * and the hue dots in its model filter).
 *
 * Ten curated Flight-Plate slots cycle after the first ten ranked names, on a
 * 24°-spaced hue ladder over 66°–282°. The arc excludes the semantic hues
 * (0°–60° carries `--status-error` at 4° and `--status-warning` /
 * `--action-amber` at 36°) and the entire magenta/orchid neighborhood
 * (282°+ is the last slot, keeping ≥48° away from `--corridor-magenta` at 330°
 * and away from pink/orchid 295°–350°). A chart series may never be mistaken
 * for a status signal or a fallback corridor.
 *
 * Each slot is tuned for the ground it draws on: the panel composite
 * (`--card/85` over `--background`), the bare `--background`, `--muted`, and
 * the solid `--card`. Marks clear WCAG 1.4.11 non-text 3:1 on every ground
 * (dark ≥3.99:1, light ≥3.99:1); axis labels and legends use ink tokens, not
 * the slot color, so no slot has to carry small-text AA.
 *
 * Rank order takes every other ladder slot first, so the Top-5 prefix lands on
 * {66, 114, 162, 210, 258} — 48° apart instead of clustering in cyan/violet.
 * Neighboring ladder slots also alternate saturation and lightness.
 */

/** Rank order hops across the ladder so Top-5 spans 48°-spaced hue families. */
const RANK_ORDER = [0, 4, 8, 2, 6, 9, 1, 5, 3, 7] as const;

/** Hue positions: an even 24° ladder over the permitted 66°–282° arc. */
const HUES = [66, 90, 114, 138, 162, 186, 210, 234, 258, 282] as const;

const NAMES = {
  66: "Citron Lime",
  90: "Chartreuse",
  114: "Signal Green",
  138: "Field Green",
  162: "Telemetry Teal",
  186: "Sky Cyan",
  210: "Flight Azure",
  234: "Cobalt Iris",
  258: "Iris Violet",
  282: "Mauve Violet",
} as const;

const SATURATIONS = {
  66: 62,
  90: 54,
  114: 66,
  138: 52,
  162: 64,
  186: 56,
  210: 76,
  234: 60,
  258: 70,
  282: 58,
} as const;

const LIGHTNESS_DARK = {
  66: 62,
  90: 54,
  114: 60,
  138: 52,
  162: 58,
  186: 66,
  210: 60,
  234: 70,
  258: 68,
  282: 64,
} as const;

const LIGHTNESS_LIGHT = {
  66: 28,
  90: 32,
  114: 30,
  138: 32.5,
  162: 29.5,
  186: 30,
  210: 34,
  234: 30,
  258: 34,
  282: 32,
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
