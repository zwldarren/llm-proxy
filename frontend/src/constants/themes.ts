/**
 * Color palette presets, orthogonal to light/dark/system mode (`useTheme`).
 *
 * A palette overrides only surface, accent and navigation-rail tokens in
 * `main.css` via `data-theme` on `<html>`; `.dark` still selects the light or
 * dark variant of that palette, so Tailwind `dark:` utilities and `isDark`
 * keep working unchanged. Status, corridor-magenta, action and syntax tokens
 * stay shared across palettes so semantic colors never drift with a skin.
 */

export const THEME_PALETTE_IDS = ["flight", "ocean", "nebula", "graphite"] as const;

export type ThemePalette = (typeof THEME_PALETTE_IDS)[number];

export const DEFAULT_THEME_PALETTE: ThemePalette = "flight";

export function isThemePalette(value: unknown): value is ThemePalette {
  return typeof value === "string" && (THEME_PALETTE_IDS as readonly string[]).includes(value);
}

/** Fixed hex swatches so the card preview renders its own palette, not the active one. */
export interface PalettePreviewColors {
  bg: string;
  sidebar: string;
  card: string;
  border: string;
  foreground: string;
  muted: string;
  primary: string;
}

export interface ThemePaletteMeta {
  id: ThemePalette;
  nameKey: string;
  descriptionKey: string;
  preview: {
    light: PalettePreviewColors;
    dark: PalettePreviewColors;
  };
}

export const THEME_PALETTES: readonly ThemePaletteMeta[] = [
  {
    id: "flight",
    nameKey: "theme.palettes.flight.name",
    descriptionKey: "theme.palettes.flight.description",
    preview: {
      light: {
        bg: "#f7f8fa",
        sidebar: "#edeff5",
        card: "#ffffff",
        border: "#d1d6e0",
        foreground: "#0f1729",
        muted: "#e9ecf1",
        primary: "#1659e9",
      },
      dark: {
        bg: "#0f1524",
        sidebar: "#0b101e",
        card: "#161d2f",
        border: "#2a344b",
        foreground: "#eef2f6",
        muted: "#1e2638",
        primary: "#256bef",
      },
    },
  },
  {
    id: "ocean",
    nameKey: "theme.palettes.ocean.name",
    descriptionKey: "theme.palettes.ocean.description",
    preview: {
      light: {
        bg: "#f3f7f9",
        sidebar: "#e5edf2",
        card: "#ffffff",
        border: "#cad6dd",
        foreground: "#11202c",
        muted: "#e4ebef",
        primary: "#087191",
      },
      dark: {
        bg: "#0d1821",
        sidebar: "#091119",
        card: "#14212b",
        border: "#293742",
        foreground: "#ecf1f4",
        muted: "#1c2830",
        primary: "#1dcaed",
      },
    },
  },
  {
    id: "nebula",
    nameKey: "theme.palettes.nebula.name",
    descriptionKey: "theme.palettes.nebula.description",
    preview: {
      light: {
        bg: "#f7f5f9",
        sidebar: "#efebf4",
        card: "#ffffff",
        border: "#d8d1e0",
        foreground: "#1f142e",
        muted: "#ece8f0",
        primary: "#7820c5",
      },
      dark: {
        bg: "#191125",
        sidebar: "#140b1d",
        card: "#22182f",
        border: "#3b304b",
        foreground: "#f2eff5",
        muted: "#2a2136",
        primary: "#943ee0",
      },
    },
  },
  {
    id: "graphite",
    nameKey: "theme.palettes.graphite.name",
    descriptionKey: "theme.palettes.graphite.description",
    preview: {
      light: {
        bg: "#f6f6f7",
        sidebar: "#ebebed",
        card: "#ffffff",
        border: "#cfcfd3",
        foreground: "#17171c",
        muted: "#e6e6e8",
        primary: "#212127",
      },
      dark: {
        bg: "#131316",
        sidebar: "#0e0e10",
        card: "#1b1b1d",
        border: "#333338",
        foreground: "#f0f0f0",
        muted: "#252528",
        primary: "#ebebeb",
      },
    },
  },
];
