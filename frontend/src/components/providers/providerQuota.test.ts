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
  formatCompactResetDuration,
  formatCompactTokens,
  formatQuotaMoney,
  formatResetCountdown,
  formatWindowResetLabel,
  isQuotaBadStatus,
  isQuotaExplanationOnly,
  primaryQuotaWindow,
  providerQuotaAttentionLevel,
  quotaBarClass,
  supportsProviderQuota,
  visibleQuotaBalances,
  windowLabel,
  windowPace,
  windowPaceMarkerRatio,
  windowRemainingPercent,
  windowShortName,
  windowStatusInfo,
  windowUsedRatio,
  windowUsedPercent,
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
  it("matches the seven supported upstreams and skips others", () => {
    for (const type of [
      "command-code",
      "kimi-code",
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
    expect(quotaBarClass(75)).toBe("bg-status-warning");
    expect(quotaBarClass(95)).toBe("bg-destructive");
  });
});

describe("window pace and status semantics", () => {
  const now = Date.parse("2026-12-30T12:00:00Z");

  it("derives used percent and compact window names", () => {
    expect(windowUsedPercent(windowOf({ remaining_percent: 70 }))).toBe(30);
    expect(windowShortName(windowOf({ id: "five_hour" }), t)).toBe("providers.quotaShortFiveHour");
    expect(windowShortName(windowOf({ id: "weekly" }), t)).toBe("providers.quotaShortWeekly");
    expect(
      windowShortName(windowOf({ id: "custom", label: "Custom", window_seconds: 7200 }), t)
    ).toBe("providers.quotaShortHours(2)");
  });

  it("places the time tick on the same scale as the fill in both modes", () => {
    const w = windowOf({
      used_percent: 39,
      remaining_percent: 61,
      window_seconds: 7 * 86400,
      resets_at: new Date(now + 2.625 * 86400_000).toISOString(),
    });
    const pace = windowPace(w, now);
    expect(pace?.elapsedRatio).toBeCloseTo(0.625);
    expect(pace?.remainingTimeRatio).toBeCloseTo(0.375);
    expect(windowPaceMarkerRatio(w, "used", now)).toBeCloseTo(0.625);
    expect(windowPaceMarkerRatio(w, "remaining", now)).toBeCloseTo(0.375);
  });

  it("draws a pace tick for monthly windows with explicit duration or reset_interval", () => {
    const resetsAt = new Date(now + 15 * 86400_000).toISOString();
    const explicit = windowOf({
      id: "monthly",
      used_percent: 25,
      window_seconds: 30 * 86400,
      resets_at: resetsAt,
    });
    const intervalOnly = windowOf({
      id: "monthly",
      used_percent: 25,
      window_seconds: null,
      reset_interval: "monthly",
      resets_at: resetsAt,
    });
    expect(windowPace(explicit, now)?.elapsedRatio).toBeCloseTo(0.5);
    expect(windowPace(intervalOnly, now)?.elapsedRatio).toBeCloseTo(0.5);
  });

  it("hides the tick for unstarted, exhausted, or barely-started windows", () => {
    expect(
      windowPaceMarkerRatio(
        windowOf({ used_percent: 0, remaining_percent: 100, resets_at: null }),
        "used",
        now
      )
    ).toBeNull();
    expect(
      windowPaceMarkerRatio(
        windowOf({
          used_percent: 100,
          remaining_percent: 0,
          window_seconds: 18000,
          resets_at: new Date(now + 3600_000).toISOString(),
        }),
        "used",
        now
      )
    ).toBeNull();
    expect(
      windowPaceMarkerRatio(
        windowOf({
          used_percent: 1,
          remaining_percent: 99,
          window_seconds: 18000,
          resets_at: new Date(now + 17900 * 1000).toISOString(),
        }),
        "used",
        now
      )
    ).toBeNull();
  });

  it("flags fast burn even at low used percent and keeps healthy pace cobalt", () => {
    // Screenshot analog: 25% left with ~30% time left -> runs out before reset.
    const tight = windowOf({
      used_percent: 75,
      remaining_percent: 25,
      window_seconds: 7 * 86400,
      resets_at: new Date(now + 2.1 * 86400_000).toISOString(),
    });
    const tightStatus = windowStatusInfo(tight, null, t, now);
    expect(tightStatus.tone).toBe("warning");
    expect(tightStatus.barClass).toBe("bg-status-warning");
    expect(tightStatus.text).toContain("providers.quotaRunsOutIn");

    const healthy = windowOf({
      used_percent: 39,
      remaining_percent: 61,
      window_seconds: 7 * 86400,
      resets_at: new Date(now + 2.625 * 86400_000).toISOString(),
    });
    const healthyStatus = windowStatusInfo(healthy, null, t, now);
    expect(healthyStatus.tone).toBe("normal");
    expect(healthyStatus.barClass).toBe("bg-primary");
  });

  it("prefers upstream estimate projection and never overrides a null estimate", () => {
    const w = windowOf({
      used_percent: 30,
      remaining_percent: 70,
      window_seconds: 18000,
      resets_at: new Date(now + 4 * 3600_000).toISOString(),
    });
    const projected = windowStatusInfo(
      w,
      estimateWindowOf({
        estimated_exhausted_at: new Date(now + 2 * 3600_000).toISOString(),
        exhausts_before_reset: true,
      }),
      t,
      now
    );
    expect(projected.fromProjection).toBe(true);
    expect(projected.tone).toBe("warning");
    expect(projected.text).toContain("providers.quotaRunsOutIn");

    // Estimate explicitly found no pre-reset exhaustion: do not second-guess with linear ETA.
    const noProjection = windowStatusInfo(
      w,
      estimateWindowOf({ exhausts_before_reset: null }),
      t,
      now
    );
    expect(noProjection.tone).toBe("normal");
    expect(noProjection.fromProjection).toBe(false);
  });

  it("handles exhausted and not-started windows explicitly", () => {
    const limited = windowStatusInfo(
      windowOf({ used_percent: 100, remaining_percent: 0, status: "rate-limited" }),
      null,
      t,
      now
    );
    expect(limited.tone).toBe("error");
    expect(limited.barClass).toBe("bg-destructive");

    const idle = windowStatusInfo(
      windowOf({ used_percent: 0, remaining_percent: 100 }),
      null,
      t,
      now
    );
    expect(idle.notStarted).toBe(true);
    expect(idle.tone).toBe("muted");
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

describe("primary window, compact reset, and attention helpers", () => {
  const now = Date.parse("2026-12-30T00:00:00Z");

  it("picks the most constrained window", () => {
    const pick = primaryQuotaWindow({
      provider_name: "go",
      provider_type: "opencode-go",
      supported: true,
      kind: "subscription",
      status: "ok",
      windows: [
        { id: "five_hour", label: "5h", remaining_percent: 80 },
        { id: "weekly", label: "Weekly", remaining_percent: 15 },
      ],
      balances: [],
      companion_linked: false,
      fetched_at: "2026-12-30T00:00:00Z",
      cached: false,
      stale: false,
    });
    expect(pick?.window.id).toBe("weekly");
    expect(pick?.remaining).toBe(15);
  });

  it("formats compact single-unit reset durations", () => {
    const in4h30m = new Date(now + (4 * 3600 + 30 * 60) * 1000).toISOString();
    expect(formatCompactResetDuration({ resets_at: in4h30m }, t, now)).toBe(
      "providers.quotaDurationHours(4)"
    );
    expect(formatCompactResetDuration({ resets_at: null, reset_interval: "weekly" }, t, now)).toBe(
      "7d"
    );
  });

  it("computes bad status and highest attention level", () => {
    const base = {
      provider_name: "go",
      provider_type: "opencode-go",
      supported: true,
      kind: "subscription" as const,
      status: "ok" as const,
      windows: [{ id: "five_hour", label: "5h", remaining_percent: 80 }],
      balances: [],
      companion_linked: false,
      fetched_at: "2026-12-30T00:00:00Z",
      cached: false,
      stale: false,
    };
    expect(isQuotaBadStatus(base)).toBe(false);
    expect(providerQuotaAttentionLevel(base)).toBe("normal");
    expect(providerQuotaAttentionLevel({ ...base, stale: true })).toBe("warning");
    expect(
      providerQuotaAttentionLevel({
        ...base,
        windows: [{ id: "five_hour", label: "5h", remaining_percent: 0 }],
      })
    ).toBe("error");
    expect(isQuotaBadStatus({ ...base, status: "error" })).toBe(true);
  });
});
