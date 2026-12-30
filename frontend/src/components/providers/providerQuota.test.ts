import { describe, expect, it } from "vitest";
import type {
  ProviderQuotaEstimate,
  ProviderQuotaEstimateUsage,
  ProviderQuotaEstimateWindow,
  ProviderQuotaModelEquivalent,
  ProviderQuotaRead,
  ProviderQuotaWindow,
} from "@/types/schemas";
import {
  compactEstimateLines,
  compactQuotaLines,
  compactWindowLabel,
  estimateBasisLabel,
  estimateCostLabel,
  estimateModelLabel,
  estimateModelWeightLabel,
  estimateProjectionTiming,
  estimateUsageDetail,
  formatCompactTokens,
  formatExhaustionCountdown,
  formatPercentBurnPerDay,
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

function usageOf(overrides: Partial<ProviderQuotaEstimateUsage> = {}): ProviderQuotaEstimateUsage {
  return {
    requests: 12,
    input_tokens: 100_000,
    output_tokens: 50_000,
    total_tokens: 150_000,
    equivalent_api_cost_usd: 4.2,
    unpriced_requests: 0,
    ...overrides,
  };
}

function estimateWindowOf(
  overrides: Partial<ProviderQuotaEstimateWindow> = {}
): ProviderQuotaEstimateWindow {
  return {
    id: "five_hour",
    label: "5h",
    window_start: "2026-12-29T19:00:00Z",
    resets_at: "2026-12-30T05:00:00Z",
    usage: usageOf(),
    burn_rate_usd_per_day: 20,
    percent_burn_per_day: 12.5,
    estimated_limit_usd: 25,
    estimated_remaining_usd: 17.5,
    estimated_exhausted_at: "2026-12-30T03:00:00Z",
    exhausts_before_reset: true,
    confidence: "medium",
    basis: "model_calibrated",
    calibration_pairs: 6,
    models: [],
    ...overrides,
  };
}

function estimateOf(overrides: Partial<ProviderQuotaEstimate> = {}): ProviderQuotaEstimate {
  return {
    generated_at: "2026-12-30T00:00:00Z",
    usage_24h: usageOf(),
    usage_7d: usageOf({ equivalent_api_cost_usd: 21 }),
    usage_30d: usageOf({ equivalent_api_cost_usd: 80 }),
    burn_rate_24h_usd_per_day: 4.2,
    burn_rate_7d_usd_per_day: 3,
    burn_rate_usd_per_day: 3,
    projected_30d_usd: 90,
    windows: [],
    balances: [],
    ...overrides,
  };
}

describe("estimate formatting helpers", () => {
  const now = Date.parse("2026-12-30T00:00:00Z");

  it("formats compact tokens, equivalent cost, and unpriced usage", () => {
    expect(formatCompactTokens(1_234_567)).toMatch(/1\.2/);
    expect(formatCompactTokens(0)).toBe("0");
    expect(estimateCostLabel(usageOf(), t)).toBe("$4.20");
    expect(estimateCostLabel(usageOf({ equivalent_api_cost_usd: null }), t)).toBe(
      "providers.quotaEstimatePricingUnavailableShort"
    );
    expect(estimateUsageDetail(usageOf({ unpriced_requests: 3 }), t)).toContain("12");
    expect(estimateUsageDetail(usageOf(), t)).toContain("providers.quotaEstimateTokensShort");
  });

  it("formats basis, model, weight, and percent-burn helpers", () => {
    expect(estimateBasisLabel("model_calibrated", t)).toBe(
      "providers.quotaEstimateBasisModelCalibrated"
    );
    expect(estimateBasisLabel("blended_mix", t)).toBe("providers.quotaEstimateBasisBlendedMix");
    expect(estimateBasisLabel("insufficient_data", t)).toBe(
      "providers.quotaEstimateBasisInsufficientData"
    );
    expect(estimateModelLabel("gpt-5.2", t)).toBe("gpt-5.2");
    expect(estimateModelLabel(null, t)).toBe("providers.quotaEstimateUnattributedModel");
    expect(estimateModelLabel("   ", t)).toBe("providers.quotaEstimateUnattributedModel");
    expect(estimateModelWeightLabel({ calibrated: true }, t)).toBe(
      "providers.quotaEstimateWeightCalibrated"
    );
    expect(estimateModelWeightLabel({ calibrated: false }, t)).toBe(
      "providers.quotaEstimateWeightPrior"
    );
    expect(formatPercentBurnPerDay(12.5, t)).toBe("providers.quotaEstimatePercentPerDay(12.5)");
    expect(formatPercentBurnPerDay(null, t)).toBe("—");
  });

  it("formats exhaustion countdown and before/after reset comparisons", () => {
    const in3h = "2026-12-30T03:00:00Z";
    expect(formatExhaustionCountdown(in3h, t, now)).toContain("providers.quotaEstimateExhaustedIn");
    expect(formatExhaustionCountdown(null, t, now)).toBe("");

    const before = estimateProjectionTiming(
      estimateWindowOf({ estimated_exhausted_at: in3h, exhausts_before_reset: true }),
      t,
      now
    );
    expect(before?.tone).toBe("warning");
    expect(before?.text).toContain("providers.quotaEstimateBeforeReset");
    expect(before?.text).toContain("providers.quotaEstimateExhaustedIn");

    const after = estimateProjectionTiming(
      estimateWindowOf({
        estimated_exhausted_at: "2026-12-30T09:00:00Z",
        exhausts_before_reset: false,
        resets_at: "2026-12-30T05:00:00Z",
      }),
      t,
      now
    );
    expect(after?.tone).toBe("normal");
    expect(after?.text).toContain("providers.quotaEstimateAfterReset");

    const noData = estimateProjectionTiming(
      estimateWindowOf({ estimated_exhausted_at: null, exhausts_before_reset: null }),
      t,
      now
    );
    expect(noData).toEqual({
      text: "providers.quotaEstimateNotEnoughData",
      tone: "muted",
    });
  });
});

describe("compactQuotaLines with estimates", () => {
  it("keeps explicit lines first and appends at most one estimate line", () => {
    const lines = compactQuotaLines(
      quotaOf({
        windows: [windowOf({ used_percent: 30, remaining_percent: 70 })],
        estimate: estimateOf({ windows: [estimateWindowOf()] }),
      }),
      t
    );
    expect(lines[0]).toEqual({
      text: "providers.quotaCompactWindow(5h,70)",
      tone: "normal",
      kind: "explicit",
    });
    expect(lines).toHaveLength(2);
    expect(lines[1]!.kind).toBe("estimate");
  });

  it("adds compact estimate hints to explanation-only payloads", () => {
    const webOnly = quotaOf({
      supported: false,
      status: "web_only",
      code: "companion_required",
      windows: [],
      estimate: estimateOf(),
    });
    const lines = compactQuotaLines(webOnly, t);
    expect(lines.length).toBeGreaterThan(0);
    expect(lines[0]!.text).toContain("providers.quotaEstimateCompactBurn");
  });

  it("shows model range in compact lines when calibrated models disagree on allowance", () => {
    const model = (
      name: string | null,
      limit: number,
      remaining: number
    ): ProviderQuotaModelEquivalent => ({
      model: name,
      usage_cost_usd: 4,
      usage_requests: 10,
      usage_total_tokens: 1000,
      quota_percent_per_usd: 10 / limit,
      estimated_limit_usd: limit,
      estimated_remaining_usd: remaining,
      calibrated: true,
      confidence: "high",
    });
    const lines = compactEstimateLines(
      estimateOf({
        windows: [
          estimateWindowOf({
            exhausts_before_reset: false,
            estimated_remaining_usd: 1200,
            models: [model("model-a", 1000, 800), model("model-b", 1500, 1350)],
          }),
        ],
      }),
      t
    );
    expect(lines[0]!.text).toBe("providers.quotaEstimateCompactRemainingRange($800.00,$1,350.00)");
    expect(lines[0]!.kind).toBe("estimate");

    const blended = compactEstimateLines(
      estimateOf({
        windows: [
          estimateWindowOf({
            exhausts_before_reset: false,
            basis: "blended_mix",
            models: [model("model-a", 1000, 800), model("model-b", 1500, 1350)],
          }),
        ],
      }),
      t
    );
    expect(blended[0]!.text).toBe("providers.quotaEstimateCompactRemaining($17.50)");
  });

  it("never emits estimate amounts for non-USD balances", () => {
    const lines = compactQuotaLines(
      quotaOf({
        estimate: estimateOf({
          burn_rate_usd_per_day: null,
          usage_24h: usageOf({ equivalent_api_cost_usd: null }),
          usage_7d: usageOf({ equivalent_api_cost_usd: null }),
          balances: [
            {
              id: "balance",
              label: "Balance",
              amount: 110,
              currency: "CNY",
              resets_at: null,
              burn_rate_usd_per_day: null,
              estimated_exhausted_at: null,
              exhausts_before_reset: null,
            },
          ],
        }),
      }),
      t
    );
    expect(lines).toEqual([]);
  });
});
