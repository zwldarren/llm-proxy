import { describe, expect, it } from "vitest";
import {
  localDatesToIsoWindow,
  presetToIsoWindow,
  toLocalIsoWithOffset,
  windowSpanHours,
} from "./usageTime";

describe("usageTime", () => {
  it("makes 24h a true rolling 24-hour window with offset-carrying ISO bounds", () => {
    const now = new Date("2026-12-29T18:30:00");
    const w = presetToIsoWindow("24h", now);
    expect(windowSpanHours(w.startIso, w.endIso)).toBeCloseTo(24, 5);
    expect(w.startIso).toBe(toLocalIsoWithOffset(new Date("2026-12-28T18:30:00")));
    expect(w.endIso).toMatch(/T\d{2}:\d{2}:\d{2}\.\d{3}[+-]\d{2}:\d{2}$/);
  });

  it("makes 7d/30d/90d span N local calendar days from midnight", () => {
    const now = new Date("2026-12-29T18:30:00");
    expect(presetToIsoWindow("7d", now).startIso.slice(0, 10)).toBe("2026-12-23");
    expect(presetToIsoWindow("30d", now).startIso.slice(0, 10)).toBe("2026-11-30");
    expect(presetToIsoWindow("90d", now).startIso.slice(0, 10)).toBe("2026-10-01");
  });

  it("converts custom calendar dates into local midnight bounds", () => {
    const w = localDatesToIsoWindow("2026-12-27", "2026-12-29");
    expect(new Date(w.startIso).getHours()).toBe(0);
    expect(windowSpanHours(w.startIso, w.endIso)).toBeCloseTo(72, 5);
  });
});
