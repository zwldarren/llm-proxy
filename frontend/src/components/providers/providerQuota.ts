import type {
  ProviderBalanceItem,
  ProviderQuotaEstimateUsage,
  ProviderQuotaEstimateWindow,
  ProviderQuotaModelEquivalent,
  ProviderQuotaRead,
  ProviderQuotaWindow,
  ProviderTypeInfo,
} from "@/types/schemas";
import { formatNumberWithSuffix } from "@/utils/format";
import { getActiveLocale } from "@/utils/locale";
import type { QuotaDisplayMode } from "@/stores/providerQuota";

/** Provider types that expose subscription quota or balance upstream. */
export const QUOTA_PROVIDER_TYPES = new Set([
  "command-code",
  "kimi-code",
  "opencode-go",
  "openai-chatgpt",
  "deepseek",
  "openrouter",
  "ollama-cloud",
]);

export const OPENAI_CHATGPT_USAGE_URL = "https://chatgpt.com/settings/usage";

/**
 * Whether a provider row has an upstream quota/balance feed.
 *
 * Reads the adapter-declared `supports_quota` flag from the catalog when
 * available, and falls back to the known type set while the catalog is loading
 * (or when a test supplies only a provider record).
 */
export function supportsProviderQuota(
  providerType: string,
  types?: readonly Pick<ProviderTypeInfo, "type" | "supports_quota">[] | null
): boolean {
  if (types && types.length > 0) {
    const match = types.find((t) => t.type === providerType);
    if (match) return match.supports_quota === true;
  }
  return QUOTA_PROVIDER_TYPES.has(providerType);
}

export type QuotaTranslateFn = (key: string, params?: Record<string, unknown>) => string;

export function windowLabel(window: ProviderQuotaWindow, t: QuotaTranslateFn): string {
  switch (window.id) {
    case "session":
      return t("providers.quotaWindowSession");
    case "five_hour":
      return t("providers.quotaWindowFiveHour");
    case "weekly":
      return t("providers.quotaWindowWeekly");
    case "monthly":
      return t("providers.quotaWindowMonthly");
    case "key_limit":
      return t("providers.quotaKeyLimit");
    case "total_quota":
      return t("providers.quotaWindowTotalQuota");
  }
  if (window.window_seconds && window.window_seconds > 0) {
    const hours = Math.round(window.window_seconds / 3600);
    if (hours > 0 && hours < 48) return t("providers.quotaWindowHours", { hours });
    const days = Math.round(window.window_seconds / 86400);
    if (days >= 1) return t("providers.quotaWindowDays", { days });
  }
  if (window.reset_interval === "daily") return t("providers.quotaWindowDaily");
  if (window.reset_interval === "weekly") return t("providers.quotaWindowWeekly");
  if (window.reset_interval === "monthly") return t("providers.quotaWindowMonthly");
  return window.label || window.id;
}

/** Tight window name for aligned bar rows (`5 小时`, `7 天` / `5-hour`, `Weekly`). */
export function windowShortName(window: ProviderQuotaWindow, t: QuotaTranslateFn): string {
  switch (window.id) {
    case "five_hour":
      return t("providers.quotaShortFiveHour");
    case "weekly":
      return t("providers.quotaShortWeekly");
    case "monthly":
      return t("providers.quotaShortMonthly");
    case "daily":
      return t("providers.quotaShortDaily");
    case "session":
      return t("providers.quotaShortSession");
    case "key_limit":
      return t("providers.quotaKeyLimit");
    case "total_quota":
      return t("providers.quotaShortTotalQuota");
    default:
      break;
  }
  if (window.window_seconds && window.window_seconds > 0) {
    if (window.window_seconds % 86400 === 0) {
      return t("providers.quotaShortDays", { days: window.window_seconds / 86400 });
    }
    if (window.window_seconds % 3600 === 0 && window.window_seconds < 48 * 3600) {
      return t("providers.quotaShortHours", { hours: window.window_seconds / 3600 });
    }
  }
  return window.label || windowLabel(window, t);
}

export function balanceLabel(item: ProviderBalanceItem, t: QuotaTranslateFn): string {
  switch (item.id) {
    case "balance":
      return t("providers.quotaBalance");
    case "monthly_credits":
      return t("providers.quotaMonthlyCredits");
    case "purchased_credits":
      return t("providers.quotaPurchasedCredits");
    case "extra_credits":
      return t("providers.quotaExtraCredits");
    case "free_credits":
      return t("providers.quotaFreeCredits");
    case "credits":
      return t("providers.quotaCredits");
    case "key_limit":
      return t("providers.quotaKeyLimit");
    default:
      return item.label || t("providers.quotaBalance");
  }
}

const CURRENCY_SYMBOLS: Record<string, string> = {
  USD: "$",
  CNY: "¥",
  EUR: "€",
  GBP: "£",
  JPY: "¥",
};

/** Format a currency amount; negatives keep their sign (`-$1.23`, never `-$0.00`). */
export function formatQuotaMoney(
  amount: number | null | undefined,
  currency: string | null | undefined
): string {
  if (amount === null || amount === undefined || !Number.isFinite(amount)) return "—";
  const code = (currency || "USD").trim().toUpperCase();
  const abs = Math.abs(amount);
  if (code === "CREDITS") {
    // OpenAI Codex credit points, not dollars (25 credits ≈ $1 at the API rate card).
    const formatted = abs.toLocaleString(getActiveLocale(), {
      minimumFractionDigits: 0,
      maximumFractionDigits: 2,
    });
    const unit = getActiveLocale().toLowerCase().startsWith("zh") ? " 点" : " credits";
    return `${amount < 0 ? "-" : ""}${formatted}${unit}`;
  }
  const digits = abs > 0 && abs < 0.01 ? 4 : 2;
  const formatted = abs.toLocaleString(getActiveLocale(), {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
  const sign = amount < 0 ? "-" : "";
  const symbol = CURRENCY_SYMBOLS[code];
  return symbol ? `${sign}${symbol}${formatted}` : `${sign}${code} ${formatted}`;
}

export function windowUsedRatio(window: ProviderQuotaWindow): number | null {
  const used = window.used_percent;
  if (typeof used === "number" && Number.isFinite(used)) {
    return Math.min(1, Math.max(0, used / 100));
  }
  const remaining = window.remaining_percent;
  if (typeof remaining === "number" && Number.isFinite(remaining)) {
    return Math.min(1, Math.max(0, 1 - remaining / 100));
  }
  return null;
}

export function windowRemainingPercent(window: ProviderQuotaWindow): number | null {
  const remaining = window.remaining_percent;
  if (typeof remaining === "number" && Number.isFinite(remaining)) {
    return Math.min(100, Math.max(0, remaining));
  }
  const used = window.used_percent;
  if (typeof used === "number" && Number.isFinite(used)) {
    return Math.min(100, Math.max(0, 100 - used));
  }
  return null;
}

export function windowUsedPercent(window: ProviderQuotaWindow): number | null {
  const used = window.used_percent;
  if (typeof used === "number" && Number.isFinite(used)) {
    return Math.min(100, Math.max(0, used));
  }
  const remaining = window.remaining_percent;
  if (typeof remaining === "number" && Number.isFinite(remaining)) {
    return Math.min(100, Math.max(0, 100 - remaining));
  }
  return null;
}

/** Bar fill by consumed share: cobalt below 70%, amber at 70%, red at 90%. */
export function quotaBarClass(usedPercent: number | null | undefined): string {
  if (usedPercent === null || usedPercent === undefined) return "bg-primary";
  if (usedPercent >= 90) return "bg-destructive";
  if (usedPercent >= 70) return "bg-status-warning";
  return "bg-primary";
}

export type QuotaTone = "normal" | "warning" | "error" | "muted";

/** Shared threshold scale for remaining quota across Home strip and Providers cards. */
export function quotaRemainingTone(
  remainingPercent: number | null | undefined,
  status?: string | null
): QuotaTone {
  if (status === "rate-limited") return "error";
  if (typeof remainingPercent !== "number" || !Number.isFinite(remainingPercent)) return "muted";
  if (remainingPercent <= 0) return "error";
  if (remainingPercent <= 10) return "warning";
  return "normal";
}

export function windowTone(window: ProviderQuotaWindow): QuotaTone {
  return quotaRemainingTone(windowRemainingPercent(window), window.status);
}

/** Compact window tag for dense strips (`5h`, `7d`, `mo`, etc.). */
export function windowShortLabel(window: ProviderQuotaWindow, t: QuotaTranslateFn): string {
  switch (window.id) {
    case "five_hour":
      return "5h";
    case "weekly":
      return t("providers.quotaTagWeek");
    case "monthly":
      return t("providers.quotaTagMonth");
    case "daily":
      return "1d";
    case "session":
      return t("providers.quotaWindowSession");
    case "total_quota":
      return t("providers.quotaTagTotal");
    default:
      if (window.window_seconds && window.window_seconds > 0) {
        if (window.window_seconds % 86400 === 0) return `${window.window_seconds / 86400}d`;
        if (window.window_seconds % 3600 === 0) return `${window.window_seconds / 3600}h`;
      }
      return window.label || window.id;
  }
}

export function balanceTone(item: ProviderBalanceItem, isAvailable?: boolean | null): QuotaTone {
  if (isAvailable === false) return "error";
  if (typeof item.amount !== "number" || !Number.isFinite(item.amount)) return "muted";
  if (item.amount < 0) return "error";
  if (item.amount === 0) {
    // An unused top-up pack is normal; only primary pools signal exhaustion at zero.
    if (item.id === "purchased_credits" || item.id === "extra_credits") return "muted";
    return "error";
  }
  return "normal";
}

function formatDuration(timestamp: string, now: number, t: QuotaTranslateFn): string | null {
  const parsed = Date.parse(timestamp);
  if (!Number.isFinite(parsed)) return null;
  const diffSeconds = Math.floor((parsed - now) / 1000);
  if (diffSeconds <= 0) return "";
  const totalMinutes = Math.ceil(diffSeconds / 60);
  const days = Math.floor(totalMinutes / 1440);
  const hours = Math.floor((totalMinutes % 1440) / 60);
  const minutes = totalMinutes % 60;
  if (days > 0) {
    return hours > 0
      ? t("providers.quotaDurationDaysHours", { days, hours })
      : t("providers.quotaDurationDays", { days });
  }
  if (hours > 0) {
    return minutes > 0
      ? t("providers.quotaDurationHoursMinutes", { hours, minutes })
      : t("providers.quotaDurationHours", { hours });
  }
  return t("providers.quotaDurationMinutes", { minutes: Math.max(1, minutes) });
}

export function formatResetCountdown(
  resetsAt: string | null | undefined,
  t: QuotaTranslateFn,
  now: number = Date.now()
): string {
  if (!resetsAt) return "";
  const timestamp = Date.parse(resetsAt);
  if (!Number.isFinite(timestamp)) return "";
  if (timestamp <= now) return t("providers.quotaResetSoon");
  const duration = formatDuration(resetsAt, now, t);
  return duration ? t("providers.quotaResetIn", { duration }) : "";
}

/** Reset countdown when known, otherwise the reset cadence (`monthly` caps often omit `resets_at`). */
export function formatWindowResetLabel(
  window: Pick<ProviderQuotaWindow, "resets_at" | "reset_interval">,
  t: QuotaTranslateFn,
  now: number = Date.now()
): string {
  const countdown = formatResetCountdown(window.resets_at, t, now);
  if (countdown) return countdown;
  if (window.reset_interval === "daily") return t("providers.quotaResetDaily");
  if (window.reset_interval === "weekly") return t("providers.quotaResetWeekly");
  if (window.reset_interval === "monthly") return t("providers.quotaResetMonthly");
  return "";
}

/**
 * Balances to show beside the given windows without repeating the same allowance.
 * Drops balances already rendered as a window (OpenRouter emits `key_limit` in both)
 * and hides empty currency wallets when the same balance id has a funded wallet.
 */
export function visibleQuotaBalances(
  balances: readonly ProviderBalanceItem[],
  windows: readonly ProviderQuotaWindow[]
): ProviderBalanceItem[] {
  const windowIds = new Set(windows.map((w) => w.id));
  const deduped = balances.filter((b) => !windowIds.has(b.id));
  const nonZeroIds = new Set(
    deduped
      .filter((b) => b.amount !== null && b.amount !== undefined && b.amount !== 0)
      .map((b) => b.id)
  );
  return deduped.filter(
    (b) => !nonZeroIds.has(b.id) || (b.amount !== null && b.amount !== undefined && b.amount !== 0)
  );
}

/** True for the non-numerical states that explain themselves instead of showing bars. */
export function isQuotaExplanationOnly(quota: ProviderQuotaRead | null | undefined): boolean {
  if (!quota) return false;
  return !quota.supported && quota.windows.length === 0 && quota.balances.length === 0;
}

export function isQuotaBadStatus(q: ProviderQuotaRead): boolean {
  return (
    q.available === false ||
    q.status === "unavailable" ||
    q.status === "error" ||
    q.status === "not_configured"
  );
}

/** Most constrained window (lowest remaining %) for single-glance summaries. */
export function primaryQuotaWindow(
  q: ProviderQuotaRead
): { window: ProviderQuotaWindow; remaining: number } | null {
  let best: { window: ProviderQuotaWindow; remaining: number } | null = null;
  for (const w of q.windows ?? []) {
    const remaining = windowRemainingPercent(w);
    if (remaining !== null && (!best || remaining < best.remaining)) {
      best = { window: w, remaining };
    }
  }
  return best;
}

/** Compact single-unit reset label (`4h`, `2d`, `15m`) for dense table cells. */
export function formatCompactResetDuration(
  window: Pick<ProviderQuotaWindow, "resets_at" | "reset_interval">,
  t: QuotaTranslateFn,
  now: number = Date.now()
): string {
  if (window.resets_at) {
    const parsed = Date.parse(window.resets_at);
    if (Number.isFinite(parsed)) {
      const diffSeconds = Math.floor((parsed - now) / 1000);
      if (diffSeconds <= 0) return t("providers.quotaResetSoon");
      const totalMinutes = Math.ceil(diffSeconds / 60);
      const days = Math.floor(totalMinutes / 1440);
      if (days > 0) return t("providers.quotaDurationDays", { days });
      const hours = Math.floor(totalMinutes / 60);
      if (hours > 0) return t("providers.quotaDurationHours", { hours });
      return t("providers.quotaDurationMinutes", { minutes: Math.max(1, totalMinutes) });
    }
  }
  if (window.reset_interval === "daily") return "1d";
  if (window.reset_interval === "weekly") return "7d";
  if (window.reset_interval === "monthly") return "mo";
  return "";
}

/** Highest-severity attention level across a provider's quota state. */
export function providerQuotaAttentionLevel(
  q: ProviderQuotaRead | null | undefined,
  hasError = false
): "error" | "warning" | "normal" {
  if (!q) return hasError ? "warning" : "normal";
  if (q.available === false) return "error";
  for (const w of q.windows ?? []) {
    if (windowTone(w) === "error") return "error";
  }
  for (const b of visibleQuotaBalances(q.balances ?? [], q.windows ?? [])) {
    if (balanceTone(b, q.available) === "error") return "error";
  }
  if (
    hasError ||
    q.stale ||
    q.status === "error" ||
    q.status === "unavailable" ||
    q.status === "not_configured" ||
    q.status === "partial" ||
    q.code === "companion_required"
  ) {
    return "warning";
  }
  for (const w of q.windows ?? []) {
    if (windowTone(w) === "warning") return "warning";
  }
  return "normal";
}

export function formatCompactTokens(tokens: number | null | undefined): string {
  if (tokens === null || tokens === undefined || !Number.isFinite(tokens)) return "—";
  return formatNumberWithSuffix(Math.max(0, tokens), getActiveLocale());
}

/** Equivalent API cost, or null when every request in the period lacked a price. */
export function estimateCostLabel(
  usage: Pick<ProviderQuotaEstimateUsage, "equivalent_api_cost_usd">,
  t: QuotaTranslateFn
): string {
  if (usage.equivalent_api_cost_usd === null || usage.equivalent_api_cost_usd === undefined) {
    return t("providers.quotaEstimatePricingUnavailableShort");
  }
  return formatQuotaMoney(usage.equivalent_api_cost_usd, "USD");
}

export function estimateUsageDetail(
  usage: ProviderQuotaEstimateUsage,
  t: QuotaTranslateFn
): string {
  return [
    t("providers.quotaEstimateRequestsShort", { count: usage.requests }),
    t("providers.quotaEstimateTokensShort", { tokens: formatCompactTokens(usage.total_tokens) }),
  ].join(" · ");
}

export function estimateModelLabel(
  model: ProviderQuotaModelEquivalent["model"],
  t: QuotaTranslateFn
): string {
  return model && model.trim().length > 0 ? model : t("providers.quotaEstimateUnattributedModel");
}

export function formatPercentBurnPerDay(
  percentPerDay: number | null | undefined,
  t: QuotaTranslateFn
): string {
  if (percentPerDay === null || percentPerDay === undefined || !Number.isFinite(percentPerDay)) {
    return "—";
  }
  const percent = Math.max(0, percentPerDay).toLocaleString(getActiveLocale(), {
    maximumFractionDigits: 2,
  });
  return t("providers.quotaEstimatePercentPerDay", { percent });
}

/** Plain-language explanation of how a window's dollar figure was derived. */
export function estimateBasisHint(
  item: Pick<ProviderQuotaEstimateWindow, "basis" | "calibration_pairs">,
  t: QuotaTranslateFn
): string {
  switch (item.basis) {
    case "model_calibrated":
      return t("providers.quotaEstimateHintCalibrated", { count: item.calibration_pairs });
    case "blended_mix":
      return t("providers.quotaEstimateHintBlended");
    default:
      return t("providers.quotaEstimateHintInsufficient");
  }
}

export interface ProjectionTiming {
  text: string;
  tone: QuotaTone;
}

/**
 * Projected exhaustion vs. window reset comparison shared by estimated windows
 * and USD balances. `kind` selects the window or balance i18n phrasing.
 */
export function estimateProjectionTiming(
  item: Pick<ProviderQuotaEstimateWindow, "estimated_exhausted_at" | "exhausts_before_reset">,
  t: QuotaTranslateFn,
  now: number = Date.now(),
  subject: "window" | "balance" = "window"
): ProjectionTiming | null {
  if (!item.estimated_exhausted_at) {
    return { text: t("providers.quotaEstimateNotEnoughDataShort"), tone: "muted" };
  }
  const timestamp = Date.parse(item.estimated_exhausted_at);
  if (!Number.isFinite(timestamp)) {
    return { text: t("providers.quotaEstimateNotEnoughDataShort"), tone: "muted" };
  }
  if (timestamp <= now) {
    return { text: t("providers.quotaEstimateExhaustedNow"), tone: "error" };
  }
  const duration = formatDuration(item.estimated_exhausted_at, now, t) ?? "";
  if (item.exhausts_before_reset === true) {
    return {
      text: t("providers.quotaEstimateBeforeReset", { duration }),
      tone: "warning",
    };
  }
  if (item.exhausts_before_reset === false) {
    return {
      text: t(
        subject === "balance"
          ? "providers.quotaEstimateBalanceAfterReset"
          : "providers.quotaEstimateAfterReset"
      ),
      tone: "normal",
    };
  }
  const countdown = t("providers.quotaEstimateExhaustedIn", { duration });
  return { text: countdown, tone: "normal" };
}

export interface WindowPace {
  /** Fraction of the window's wall-clock time already elapsed, in [0, 1]. */
  elapsedRatio: number;
  /** Fraction of the window's wall-clock time still remaining, in [0, 1]. */
  remainingTimeRatio: number;
  resetAtMs: number;
  windowSeconds: number;
}

function inferredWindowSeconds(
  window: Pick<ProviderQuotaWindow, "window_seconds" | "reset_interval">
): number | null {
  if (
    typeof window.window_seconds === "number" &&
    Number.isFinite(window.window_seconds) &&
    window.window_seconds > 0
  ) {
    return window.window_seconds;
  }
  if (window.reset_interval === "daily") return 86400;
  if (window.reset_interval === "weekly") return 604800;
  return null;
}

/** Wall-clock progress of the current window; null when not running or not inferable. */
export function windowPace(
  window: Pick<ProviderQuotaWindow, "resets_at" | "window_seconds" | "reset_interval">,
  now: number = Date.now()
): WindowPace | null {
  if (!window.resets_at) return null;
  const resetAtMs = Date.parse(window.resets_at);
  if (!Number.isFinite(resetAtMs) || resetAtMs <= now) return null;
  const windowSeconds = inferredWindowSeconds(window);
  if (!windowSeconds) return null;
  const remainingSeconds = (resetAtMs - now) / 1000;
  if (remainingSeconds > windowSeconds) return null;
  const elapsedRatio = Math.min(1, Math.max(0, 1 - remainingSeconds / windowSeconds));
  return {
    elapsedRatio,
    remainingTimeRatio: 1 - elapsedRatio,
    resetAtMs,
    windowSeconds,
  };
}

/**
 * Position of the reference tick on a meter drawn on the same scale as the fill:
 * time gone in `used` mode, time left in `remaining` mode. Hidden for windows
 * that have not started, are exhausted, or have less than ~3% of time elapsed.
 */
export function windowPaceMarkerRatio(
  window: ProviderQuotaWindow,
  mode: QuotaDisplayMode,
  now: number = Date.now()
): number | null {
  const used = windowUsedPercent(window);
  if (used !== null && used >= 100) return null;
  if (window.status === "rate-limited") return null;
  const pace = windowPace(window, now);
  if (!pace || pace.elapsedRatio < 0.03 || pace.elapsedRatio > 0.995) return null;
  return mode === "used" ? pace.elapsedRatio : pace.remainingTimeRatio;
}

export interface WindowStatusInfo {
  tone: QuotaTone;
  barClass: string;
  text: string;
  detailText: string;
  fromProjection: boolean;
  notStarted: boolean;
}

/**
 * Right-hand status sentence and bar hue for a quota window. Thresholds and hues
 * are anchored to consumed quota and burn pace so they never invert with the
 * Used/Remaining display switch.
 */
export function windowStatusInfo(
  window: ProviderQuotaWindow,
  estimate: ProviderQuotaEstimateWindow | null | undefined,
  t: QuotaTranslateFn,
  now: number = Date.now()
): WindowStatusInfo {
  const used = windowUsedPercent(window);
  const remaining = windowRemainingPercent(window);
  const exhausted =
    window.status === "rate-limited" ||
    (remaining !== null && remaining <= 0) ||
    (used !== null && used >= 100);
  if (exhausted) {
    const resetText = formatWindowResetLabel(window, t, now) || t("providers.quotaRateLimited");
    return {
      tone: "error",
      barClass: "bg-destructive",
      text: resetText,
      detailText: resetText,
      fromProjection: false,
      notStarted: false,
    };
  }

  const barClass = quotaBarClass(used);
  if (used !== null && used <= 0 && !window.resets_at) {
    return {
      tone: "muted",
      barClass,
      text: t("providers.quotaNotStarted"),
      detailText: t("providers.quotaNotStarted"),
      fromProjection: false,
      notStarted: true,
    };
  }

  if (estimate?.exhausts_before_reset === true && estimate.estimated_exhausted_at) {
    const timing = estimateProjectionTiming(estimate, t, now);
    const exhaustMs = Date.parse(estimate.estimated_exhausted_at);
    if (timing && timing.tone !== "muted" && Number.isFinite(exhaustMs) && exhaustMs > now) {
      const duration = formatDuration(estimate.estimated_exhausted_at, now, t);
      const text = duration ? t("providers.quotaRunsOutIn", { duration }) : timing.text;
      return {
        tone: used !== null && used >= 90 ? "error" : "warning",
        barClass: used !== null && used >= 90 ? "bg-destructive" : "bg-status-warning",
        text,
        detailText: timing.text,
        fromProjection: true,
        notStarted: false,
      };
    }
  }

  // Only fall back to a linear pace ETA when upstream/local estimate made no projection.
  if (!estimate) {
    const pace = windowPace(window, now);
    if (pace && pace.elapsedRatio >= 0.03 && used !== null && used > 0 && used < 100) {
      const projectedUsed = used / pace.elapsedRatio;
      if (projectedUsed > 105) {
        const elapsedSeconds = pace.windowSeconds * pace.elapsedRatio;
        const secondsToExhaust = elapsedSeconds * ((100 - used) / used);
        const etaMs = now + secondsToExhaust * 1000;
        if (secondsToExhaust >= 60 && etaMs < pace.resetAtMs) {
          const duration = formatDuration(new Date(etaMs).toISOString(), now, t);
          if (duration) {
            const text = t("providers.quotaRunsOutIn", { duration });
            return {
              tone: used >= 90 ? "error" : "warning",
              barClass: used >= 90 ? "bg-destructive" : "bg-status-warning",
              text,
              detailText: text,
              fromProjection: false,
              notStarted: false,
            };
          }
        }
      }
    }
  }

  const resetText = formatWindowResetLabel(window, t, now);
  return {
    tone: "normal",
    barClass,
    text: resetText || "—",
    detailText: resetText,
    fromProjection: false,
    notStarted: false,
  };
}
