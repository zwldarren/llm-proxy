import { describe, expect, it } from "vitest";
import type {
  ProviderBalanceItem,
  ProviderQuotaEstimateWindow,
  ProviderQuotaEstimateUsage,
  ProviderQuotaWindow,
} from "@/types/schemas";
import {
  balanceLabel,
  balanceTone,
  estimateBasisHint,
  estimateCostLabel,
  estimateModelLabel,
  estimateProjectionTiming,
  estimateUsageDetail,
  formatCompactTokens,
  formatQuotaMoney,
  formatResetCountdown,
  formatWindowResetLabel,
  isQuotaExplanationOnly,
  quotaBarClass,
  supportsProviderQuota,
  visibleQuotaBalances,
  windowLabel,
  windowRemainingPercent,
  windowUsedRatio,
} from "./providerQuota";

const t = (key: string, params?: Record<string, unknown>): string =>
  params ? `${key}(${Object.values(params).join(",")})` : key;

function windowOf(overrides: Partial<ProviderQuotaWindow> = {}): ProviderQuotaWindow {
  return { id: "five_hour", label: "5h", ...overrides };
}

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
  it("maps known window ids to localized labels", () => {
    expect(windowLabel(windowOf(), t)).toBe("providers.quotaWindowFiveHour");
    expect(windowLabel(windowOf({ id: "weekly" }), t)).toBe("providers.quotaWindowWeekly");
    expect(windowLabel(windowOf({ id: "session", label: "Session" }), t)).toBe(
      "providers.quotaWindowSession"
    );
  });

  it("falls back to window duration or upstream label for unknown windows", () => {
    expect(windowLabel(windowOf({ id: "window_10800", window_seconds: 10800 }), t)).toBe(
      "providers.quotaWindowHours(3)"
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

  it("formats credit points with a unit suffix instead of a dollar sign", () => {
    const positive = formatQuotaMoney(12.5, "credits");
    expect(positive).toContain("12.5");
    expect(positive).not.toContain("$");
    expect(formatQuotaMoney(-3, "credits").startsWith("-")).toBe(true);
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

describe("balance helpers and window reset labels", () => {
  const balance = (overrides: Partial<ProviderBalanceItem>): ProviderBalanceItem => ({
    id: "balance",
    label: "Balance",
    amount: 10,
    currency: "USD",
    ...overrides,
  });

  it("localizes built-in balance ids instead of leaking upstream English labels", () => {
    expect(balanceLabel(balance({ id: "balance", label: "Balance" }), t)).toBe(
      "providers.quotaBalance"
    );
    expect(balanceLabel(balance({ id: "purchased_credits", label: "Purchased credits" }), t)).toBe(
      "providers.quotaPurchasedCredits"
    );
    expect(balanceLabel(balance({ id: "credits", label: "Credits" }), t)).toBe(
      "providers.quotaCredits"
    );
    expect(balanceLabel(balance({ id: "unknown_pool", label: "Credits" }), t)).toBe("Credits");
  });

  it("treats empty add-on packs as muted and exhausted primary pools as errors", () => {
    expect(balanceTone(balance({ id: "purchased_credits", amount: 0 }))).toBe("muted");
    expect(balanceTone(balance({ id: "extra_credits", amount: 0 }))).toBe("muted");
    expect(balanceTone(balance({ id: "balance", amount: 0 }))).toBe("error");
    expect(balanceTone(balance({ amount: -3 }))).toBe("error");
    expect(balanceTone(balance({ amount: 50 }), false)).toBe("error");
    expect(balanceTone(balance({ amount: 50 }), true)).toBe("normal");
  });

  it("falls back to reset cadence when an allowance has no reset timestamp", () => {
    const now = Date.parse("2026-12-30T00:00:00Z");
    expect(formatWindowResetLabel({ resets_at: null, reset_interval: "monthly" }, t, now)).toBe(
      "providers.quotaResetMonthly"
    );
    expect(formatWindowResetLabel({ resets_at: null, reset_interval: null }, t, now)).toBe("");
  });

  it("deduplicates window-backed balances and drops zero currency wallets beside funded ones", () => {
    const items = [
      balance({ id: "key_limit", amount: 5 }),
      balance({ id: "balance", amount: 52.6, currency: "CNY" }),
      balance({ id: "balance", amount: 0, currency: "USD" }),
    ];
    const visible = visibleQuotaBalances(items, [{ id: "key_limit", label: "Key limit" }]);
    expect(visible.map((b) => b.currency)).toEqual(["CNY"]);
  });
});

describe("isQuotaExplanationOnly", () => {
  it("detects explanation-only payloads", () => {
    expect(
      isQuotaExplanationOnly({
        provider_name: "p",
        provider_type: "openai-chatgpt",
        supported: false,
        kind: "none",
        status: "web_only",
        windows: [],
        balances: [],
        companion_linked: false,
        fetched_at: "2026-12-30T00:00:00Z",
        cached: false,
        stale: false,
      })
    ).toBe(true);
    expect(isQuotaExplanationOnly(null)).toBe(false);
  });
});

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
  });

  it("formats model labels and plain-language basis hints without jargon", () => {
    expect(estimateModelLabel("gpt-5.2", t)).toBe("gpt-5.2");
    expect(estimateModelLabel(null, t)).toBe("providers.quotaEstimateUnattributedModel");
    expect(estimateBasisHint(estimateWindowOf(), t)).toBe(
      "providers.quotaEstimateHintCalibrated(6)"
    );
    expect(
      estimateBasisHint(estimateWindowOf({ basis: "blended_mix", calibration_pairs: 0 }), t)
    ).toBe("providers.quotaEstimateHintBlended");
  });

  it("formats plain-language exhaustion comparisons", () => {
    const before = estimateProjectionTiming(
      estimateWindowOf({
        estimated_exhausted_at: "2026-12-30T03:00:00Z",
        exhausts_before_reset: true,
      }),
      t,
      now
    );
    expect(before?.tone).toBe("warning");
    expect(before?.text).toBe(
      "providers.quotaEstimateBeforeReset(providers.quotaDurationHours(3))"
    );

    const after = estimateProjectionTiming(
      estimateWindowOf({
        estimated_exhausted_at: "2026-12-30T09:00:00Z",
        exhausts_before_reset: false,
      }),
      t,
      now
    );
    expect(after).toEqual({
      text: "providers.quotaEstimateAfterReset",
      tone: "normal",
    });

    const exhausted = estimateProjectionTiming(
      estimateWindowOf({ estimated_exhausted_at: "2026-12-29T23:00:00Z" }),
      t,
      now
    );
    expect(exhausted).toEqual({
      text: "providers.quotaEstimateExhaustedNow",
      tone: "error",
    });

    const noData = estimateProjectionTiming(
      estimateWindowOf({ estimated_exhausted_at: null, exhausts_before_reset: null }),
      t,
      now
    );
    expect(noData).toEqual({
      text: "providers.quotaEstimateNotEnoughDataShort",
      tone: "muted",
    });
  });
});
