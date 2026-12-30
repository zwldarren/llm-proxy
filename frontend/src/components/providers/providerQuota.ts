import type {
  ProviderBalanceItem,
  ProviderQuotaRead,
  ProviderQuotaWindow,
  ProviderTypeInfo,
} from "@/types/schemas";
import { getActiveLocale } from "@/utils/locale";

/** Provider types that expose subscription quota or balance upstream. */
export const QUOTA_PROVIDER_TYPES = new Set([
  "command-code",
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

/** Compact window label for the table cell, e.g. `5h`, `1w`, `1mo`. */
export function compactWindowLabel(window: ProviderQuotaWindow, t: QuotaTranslateFn): string {
  switch (window.id) {
    case "session":
      return t("providers.quotaWindowSessionCompact");
    case "five_hour":
      return "5h";
    case "weekly":
      return "7d";
    case "monthly":
      return "1mo";
    case "key_limit":
      return t("providers.quotaKeyLimitCompact");
  }
  if (window.window_seconds && window.window_seconds > 0) {
    const s = window.window_seconds;
    if (s % 86400 === 0) return `${s / 86400}d`;
    if (s % 3600 === 0) return `${s / 3600}h`;
    return `${Math.max(1, Math.round(s / 60))}m`;
  }
  return window.label || window.id;
}

export function balanceLabel(item: ProviderBalanceItem, t: QuotaTranslateFn): string {
  switch (item.id) {
    case "monthly_credits":
      return t("providers.quotaMonthlyCredits");
    case "extra_credits":
    case "purchased_credits":
      return t("providers.quotaExtraCredits");
    case "free_credits":
      return t("providers.quotaFreeCredits");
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
  const code = (currency || "USD").toUpperCase();
  const abs = Math.abs(amount);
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

/** Bar fill matching BudgetMeter's convention: cobalt, amber at 90%, red at 100%. */
export function quotaBarClass(usedPercent: number | null | undefined): string {
  if (usedPercent === null || usedPercent === undefined) return "bg-primary";
  if (usedPercent >= 100) return "bg-destructive";
  if (usedPercent >= 90) return "bg-status-warning";
  return "bg-primary";
}

export type QuotaTone = "normal" | "warning" | "error" | "muted";

export function windowTone(window: ProviderQuotaWindow): QuotaTone {
  const used = window.used_percent;
  if (window.status === "rate-limited" || (typeof used === "number" && used >= 100)) return "error";
  if (typeof used === "number" && used >= 90) return "warning";
  return "normal";
}

export function balanceTone(item: ProviderBalanceItem, isAvailable?: boolean | null): QuotaTone {
  if (isAvailable === false || (typeof item.amount === "number" && item.amount <= 0)) {
    return "error";
  }
  return "normal";
}

export function formatResetCountdown(
  resetsAt: string | null | undefined,
  t: QuotaTranslateFn,
  now: number = Date.now()
): string {
  if (!resetsAt) return "";
  const timestamp = Date.parse(resetsAt);
  if (!Number.isFinite(timestamp)) return "";
  const diffSeconds = Math.floor((timestamp - now) / 1000);
  if (diffSeconds <= 0) return t("providers.quotaResetSoon");

  const totalMinutes = Math.ceil(diffSeconds / 60);
  const days = Math.floor(totalMinutes / 1440);
  const hours = Math.floor((totalMinutes % 1440) / 60);
  const minutes = totalMinutes % 60;

  if (days > 0) {
    return t("providers.quotaResetIn", {
      duration:
        hours > 0
          ? t("providers.quotaDurationDaysHours", { days, hours })
          : t("providers.quotaDurationDays", { days }),
    });
  }
  if (hours > 0) {
    return t("providers.quotaResetIn", {
      duration:
        minutes > 0
          ? t("providers.quotaDurationHoursMinutes", { hours, minutes })
          : t("providers.quotaDurationHours", { hours }),
    });
  }
  return t("providers.quotaResetIn", {
    duration: t("providers.quotaDurationMinutes", { minutes: Math.max(1, minutes) }),
  });
}

/** True for the non-numerical states that explain themselves instead of showing bars. */
export function isQuotaExplanationOnly(quota: ProviderQuotaRead | null | undefined): boolean {
  if (!quota) return false;
  return !quota.supported && quota.windows.length === 0 && quota.balances.length === 0;
}

export interface CompactQuotaLine {
  text: string;
  tone: QuotaTone;
}

/**
 * One- or two-line summary for the Providers table "Quota / Balance" column.
 * Windows show remaining percentage explicitly ("5h 70% left"); balances show
 * their currency amount. Nothing is rendered without data.
 */
export function compactQuotaLines(
  quota: ProviderQuotaRead | null | undefined,
  t: QuotaTranslateFn
): CompactQuotaLine[] {
  if (!quota || !quota.supported) return [];
  const lines: CompactQuotaLine[] = [];

  if (quota.balances.length > 0) {
    // Prefer the account-level balance / monthly credits as the lead line.
    const lead =
      quota.balances.find((b) => b.id === "balance") ??
      quota.balances.find((b) => b.id === "monthly_credits") ??
      quota.balances[0];
    if (lead) {
      lines.push({
        text: formatQuotaMoney(lead.amount, lead.currency),
        tone: balanceTone(lead, quota.available),
      });
    }
  }

  for (const window of quota.windows) {
    const remaining = windowRemainingPercent(window);
    if (remaining === null) continue;
    lines.push({
      text: t("providers.quotaCompactWindow", {
        label: compactWindowLabel(window, t),
        percent: Math.round(remaining),
      }),
      tone: windowTone(window),
    });
  }

  // Keep table rows scannable: at most two lines in the summary.
  return lines.slice(0, 2);
}
