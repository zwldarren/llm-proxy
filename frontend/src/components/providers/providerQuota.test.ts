import { describe, expect, it } from "vitest";
import type { ProviderQuotaRead, ProviderQuotaWindow } from "@/types/schemas";
import {
  compactQuotaLines,
  compactWindowLabel,
  formatQuotaMoney,
  formatResetCountdown,
  isQuotaExplanationOnly,
  quotaBarClass,
  supportsProviderQuota,
  windowLabel,
  windowRemainingPercent,
  windowUsedRatio,
} from "./providerQuota";

const t = (key: string, params?: Record<string, unknown>): string =>
  params ? `${key}(${Object.values(params).join(",")})` : key;

function windowOf(overrides: Partial<ProviderQuotaWindow> = {}): ProviderQuotaWindow {
  return { id: "five_hour", label: "5h", ...overrides };
}

function quotaOf(overrides: Partial<ProviderQuotaRead> = {}): ProviderQuotaRead {
  return {
    provider_name: "p",
    provider_type: "opencode-go",
    supported: true,
    kind: "subscription",
    status: "ok",
    windows: [],
    balances: [],
    companion_linked: false,
    fetched_at: "2026-12-30T00:00:00Z",
    cached: false,
    stale: false,
    ...overrides,
  };
}

describe("supportsProviderQuota", () => {
  it("matches the six supported upstreams and skips others", () => {
    for (const type of [
      "command-code",
      "opencode-go",
      "openai-chatgpt",
      "deepseek",
      "openrouter",
      "ollama-cloud",
    ]) {
      expect(supportsProviderQuota(type)).toBe(true);
    }
    expect(supportsProviderQuota("openai")).toBe(false);
    expect(supportsProviderQuota("anthropic")).toBe(false);
  });

  it("prefers adapter-declared catalog metadata when loaded", () => {
    const types = [{ type: "deepseek", supports_quota: false }];
    expect(supportsProviderQuota("deepseek", types)).toBe(false);
  });
});

describe("window formatting", () => {
  it("maps known window ids to localized labels and compact tags", () => {
    expect(windowLabel(windowOf(), t)).toBe("providers.quotaWindowFiveHour");
    expect(compactWindowLabel(windowOf(), t)).toBe("5h");
    expect(compactWindowLabel(windowOf({ id: "weekly" }), t)).toBe("7d");
    expect(windowLabel(windowOf({ id: "session", label: "Session" }), t)).toBe(
      "providers.quotaWindowSession"
    );
    expect(compactWindowLabel(windowOf({ id: "session" }), t)).toBe(
      "providers.quotaWindowSessionCompact"
    );
    expect(compactWindowLabel(windowOf({ id: "key_limit" }), t)).toBe(
      "providers.quotaKeyLimitCompact"
    );
  });

  it("falls back to window duration or upstream label for unknown windows", () => {
    expect(windowLabel(windowOf({ id: "window_10800", window_seconds: 10800 }), t)).toBe(
      "providers.quotaWindowHours(3)"
    );
    expect(compactWindowLabel(windowOf({ id: "window_10800", window_seconds: 10800 }), t)).toBe(
      "3h"
    );
  });

  it("derives used ratio and remaining percent from either field", () => {
    expect(windowUsedRatio(windowOf({ used_percent: 40 }))).toBeCloseTo(0.4);
    expect(windowRemainingPercent(windowOf({ used_percent: 40 }))).toBe(60);
    expect(windowRemainingPercent(windowOf({ used_percent: null, remaining_percent: 73 }))).toBe(
      73
    );
    expect(windowUsedRatio(windowOf({ used_percent: 180 }))).toBe(1);
  });

  it("colors the bar from usage thresholds", () => {
    expect(quotaBarClass(20)).toBe("bg-primary");
    expect(quotaBarClass(95)).toBe("bg-status-warning");
    expect(quotaBarClass(100)).toBe("bg-destructive");
  });
});

describe("formatQuotaMoney", () => {
  it("formats USD, CNY, and negative amounts with the sign first", () => {
    expect(formatQuotaMoney(12.3, "USD")).toBe("$12.30");
    expect(formatQuotaMoney(110, "CNY")).toBe("¥110.00");
    expect(formatQuotaMoney(-1.5, "USD")).toBe("-$1.50");
  });

  it("renders an em dash when missing", () => {
    expect(formatQuotaMoney(null, "USD")).toBe("—");
  });
});

describe("formatResetCountdown", () => {
  const now = Date.parse("2026-12-30T00:00:00Z");

  it("returns empty string for absent or invalid timestamps", () => {
    expect(formatResetCountdown(null, t, now)).toBe("");
    expect(formatResetCountdown("not-a-date", t, now)).toBe("");
  });

  it("formats hours and minutes, and days when far out", () => {
    const in2h30m = new Date(now + (2 * 3600 + 30 * 60) * 1000).toISOString();
    expect(formatResetCountdown(in2h30m, t, now)).toContain("2,30");
    const in3d = new Date(now + 3 * 86400 * 1000).toISOString();
    expect(formatResetCountdown(in3d, t, now)).toBe(
      "providers.quotaResetIn(providers.quotaDurationDays(3))"
    );
  });
});

describe("compactQuotaLines and explanation-only states", () => {
  it("summarizes balances and windows without mixing domains", () => {
    const lines = compactQuotaLines(
      quotaOf({
        kind: "mixed",
        balances: [
          { id: "monthly_credits", label: "Monthly credits", amount: 7.5, currency: "USD" },
        ],
        windows: [windowOf({ used_percent: 30 })],
      }),
      t
    );
    expect(lines).toHaveLength(2);
    expect(lines[0]!.text).toBe("$7.50");
    expect(lines[1]!.text).toBe("providers.quotaCompactWindow(5h,70)");
  });

  it("returns no numeric lines for explanation-only payloads", () => {
    const webOnly = quotaOf({ supported: false, status: "web_only", code: "companion_required" });
    expect(isQuotaExplanationOnly(webOnly)).toBe(true);
    expect(compactQuotaLines(webOnly, t)).toEqual([]);
  });
});
