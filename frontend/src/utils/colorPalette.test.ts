// frontend/src/utils/colorPalette.test.ts
import { describe, expect, it } from "vitest";
import { withAlpha } from "@/utils/colorPalette";
import { createCategoricalColorScale, FLIGHT_PLATE_SLOT_NAMES } from "@/utils/colorPalette";

// Usage-ranked, as the chart passes them (allModels order).
const MODELS = [
  "claude-sonnet-4-5",
  "gpt-4o",
  "gemini-2.5-pro",
  "claude-opus-4-5",
  "deepseek-v3",
  "gpt-4o-mini",
  "llama-3.3-70b",
  "qwen-2.5-coder",
  "mistral-large",
  "grok-3",
];

const HSL_RE = /^hsl\((\d+) (\d+)% (\d+(?:\.\d+)?)%\)$/;

const parseHsl = (color: string): [number, number, number] => {
  const match = HSL_RE.exec(color);
  if (!match) throw new Error(`Not an hsl() color: ${color}`);
  return [Number(match[1]), Number(match[2]), Number(match[3])];
};

const hueDistance = (a: number, b: number): number => {
  const raw = Math.abs(a - b);
  return Math.min(raw, 360 - raw);
};

// Relative luminance per WCAG 2.x, so the contrast assertions are the real thing.
const relativeLuminance = ([r, g, b]: [number, number, number]): number => {
  const channel = (value: number): number => {
    const v = value / 255;
    return v <= 0.04045 ? v / 12.92 : ((v + 0.045) / 1.055) ** 2.4;
  };
  return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b);
};

const contrastRatio = (a: [number, number, number], b: [number, number, number]): number => {
  const [high, low] = [relativeLuminance(a), relativeLuminance(b)].sort((x, y) => y - x);
  return (high! + 0.05) / (low! + 0.05);
};

// The four grounds a chart series actually draws on, per theme.
const GROUNDS = {
  dark: [
    [15, 22, 36], // --background     hsl(222 41% 10%)
    [22, 32, 51], // --card/85 over --background (the .flight-card panel composite)
    [30, 44, 67], // --muted          hsl(222 30% 17%)
    [22, 32, 51], // --card           hsl(222 36% 13.5%)
  ],
  light: [
    [246, 248, 251], // --background    hsl(220 20% 97.5%)
    [253, 253, 254], // --card/85 over --background
    [229, 233, 240], // --muted         hsl(220 22% 93%)
    [255, 255, 255], // --card
  ],
} as const satisfies Record<string, readonly [number, number, number][]>;

/** WCAG 1.4.11 non-text contrast — the bar for a chart mark, not small-text AA. */
const MIN_MARK_CONTRAST = 3;

/** Even 24° slot spacing across the permitted 66°–282° arc. */
const ARC_START = 66;
const ARC_END = 282;
const MIN_HUE_GAP = 24;

describe("createCategoricalColorScale", () => {
  it("keeps every slot out of the semantic arc and off corridor magenta", () => {
    const scale = createCategoricalColorScale(MODELS);
    for (const isDark of [true, false]) {
      const hues = MODELS.map((model) => parseHsl(scale(model, isDark))[0]);

      // `--status-error` / `--http-delete` sit at 4°, `--status-warning` and
      // `--action-amber` at 36°. A chart series may never borrow those.
      const semanticArc = hues.filter((hue) => hue < ARC_START);
      expect(semanticArc).toEqual([]);

      // Orchid/pink (295°–350°) collides with corridor magenta and reads as an
      // error/fallback tint next to magenta fallback badges.
      const pinkBleed = hues.filter((hue) => hue > ARC_END);
      expect(pinkBleed).toEqual([]);

      // `--corridor-magenta` at 330° is reserved for fallback routing.
      const magentaBleed = hues.filter((hue) => hueDistance(hue, 330) < 18);
      expect(magentaBleed).toEqual([]);
    }
  });

  it("gives the top 10 ranks pairwise-distinct colors in both themes", () => {
    const scale = createCategoricalColorScale(MODELS);
    const dark = MODELS.map((model) => scale(model, true));
    const light = MODELS.map((model) => scale(model, false));
    expect(new Set(dark).size).toBe(MODELS.length);
    expect(new Set(light).size).toBe(MODELS.length);
  });

  it("spaces the ten slots on an even 24° ladder across the permitted arc", () => {
    const scale = createCategoricalColorScale(MODELS);
    for (const isDark of [true, false]) {
      const hues = MODELS.map((model) => parseHsl(scale(model, isDark))[0]);

      let minGap = Infinity;
      for (let i = 0; i < hues.length; i++) {
        for (let j = i + 1; j < hues.length; j++) {
          minGap = Math.min(minGap, hueDistance(hues[i]!, hues[j]!));
        }
      }
      expect(minGap).toBeGreaterThanOrEqual(MIN_HUE_GAP);

      // The ladder spans the whole legal arc rather than clustering in it.
      const span = Math.max(...hues) - Math.min(...hues);
      expect(span).toBeGreaterThanOrEqual(ARC_END - ARC_START - 1);

      for (const hue of hues) {
        expect(hue).toBeGreaterThanOrEqual(ARC_START);
        expect(hue).toBeLessThanOrEqual(ARC_END);
      }
    }
  });

  it("spreads a Top-5 prefix across the arc instead of clustering it", () => {
    const scale = createCategoricalColorScale(MODELS);
    const top5 = MODELS.slice(0, 5).map((model) => parseHsl(scale(model, true))[0]);
    const span = Math.max(...top5) - Math.min(...top5);
    expect(span).toBeGreaterThanOrEqual(120);
  });

  it("alternates tone so ladder-adjacent slots also differ in saturation and lightness", () => {
    const scale = createCategoricalColorScale(MODELS);
    for (const isDark of [true, false]) {
      const parsed = MODELS.map((model) => parseHsl(scale(model, isDark)));
      for (let i = 0; i < parsed.length; i++) {
        for (let j = i + 1; j < parsed.length; j++) {
          const [hi, si, li] = parsed[i]!;
          const [hj, sj, lj] = parsed[j]!;
          if (hueDistance(hi, hj) < 26) {
            expect(si).not.toBe(sj);
            expect(li).not.toBe(lj);
          }
        }
      }
    }
  });

  it("keeps every chart mark above the 3:1 non-text floor on all four grounds", () => {
    const scale = createCategoricalColorScale(MODELS);
    for (const isDark of [true, false]) {
      const grounds = GROUNDS[isDark ? "dark" : "light"];
      for (const model of MODELS) {
        const [h, s, l] = parseHsl(scale(model, isDark));
        const hslToRgb = (): [number, number, number] => {
          const sat = s / 100;
          const light = l / 100;
          const c = (1 - Math.abs(2 * light - 1)) * sat;
          const x = c * (1 - Math.abs(((h / 60) % 2) - 1));
          const m = light - c / 2;
          const [r, g, b] =
            h < 60
              ? [c, x, 0]
              : h < 120
                ? [x, c, 0]
                : h < 180
                  ? [0, c, x]
                  : h < 240
                    ? [0, x, c]
                    : h < 300
                      ? [x, 0, c]
                      : [c, 0, x];
          return [
            Math.round((r! + m) * 255),
            Math.round((g! + m) * 255),
            Math.round((b! + m) * 255),
          ];
        };
        const rgb = hslToRgb();
        for (const ground of grounds) {
          expect(contrastRatio(rgb, ground)).toBeGreaterThanOrEqual(MIN_MARK_CONTRAST);
        }
      }
    }
  });

  it("is stable across repeated builds with the same ranking", () => {
    const a = createCategoricalColorScale(MODELS);
    const b = createCategoricalColorScale([...MODELS]);
    for (const model of MODELS) {
      expect(a(model, true)).toBe(b(model, true));
      expect(a(model, false)).toBe(b(model, false));
    }
  });

  it("cycles the ten slots for ranks past 10 instead of inventing new colors", () => {
    const many = [...MODELS, ...MODELS.map((model) => `${model}-alt`)];
    const scale = createCategoricalColorScale(many);
    // Ranks 11+ wrap onto the same curated ten, so a 20-name list yields ten
    // distinct colors and each second-half name exactly echoes its prime slot.
    expect(new Set(many.map((model) => scale(model, true))).size).toBe(10);
    for (let i = 0; i < 10; i++) {
      expect(scale(`${MODELS[i]}-alt`, true)).toBe(scale(MODELS[i]!, true));
    }
  });

  it("returns a different theme variant for dark vs light mode", () => {
    const scale = createCategoricalColorScale(MODELS);
    for (const model of MODELS) {
      expect(scale(model, true)).not.toBe(scale(model, false));
    }
  });

  it("returns the --status-unknown fallback for names outside the set", () => {
    const scale = createCategoricalColorScale(MODELS);
    expect(scale("unknown-model", true)).toBe("hsl(216 16% 62%)");
    expect(scale("unknown-model", false)).toBe("hsl(220 14% 40%)");
  });

  it("names the ten slots in rank order for legends and the model filter", () => {
    expect(FLIGHT_PLATE_SLOT_NAMES).toHaveLength(10);
    expect(new Set(FLIGHT_PLATE_SLOT_NAMES).size).toBe(10);
  });
});

describe("withAlpha", () => {
  it("injects an alpha channel into an hsl() color", () => {
    expect(withAlpha("hsl(217 84% 64%)", 0.2)).toBe("hsl(217 84% 64% / 0.2)");
  });

  it("round-trips through the scale so area fills stay one hue with the series", () => {
    const scale = createCategoricalColorScale(MODELS);
    const series = scale(MODELS[0]!, true);
    const filled = withAlpha(series, 0.15);
    // The fill keeps the series' exact hsl() triple and only appends the alpha.
    expect(filled.startsWith(series.slice(0, -1))).toBe(true);
    expect(filled.endsWith(" / 0.15)")).toBe(true);
    expect(parseHsl(series)).toHaveLength(3);
  });

  it("leaves a non-hsl() value untouched rather than emitting broken CSS", () => {
    expect(withAlpha("#123456", 0.2)).toBe("#123456");
  });
});
