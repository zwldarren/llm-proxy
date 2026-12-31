<script setup lang="ts">
import {
  ChevronDown,
  ChevronRight,
  Copy,
  ExternalLink,
  Info,
  RefreshCw,
  TriangleAlert,
} from "@lucide/vue";
import { computed, onMounted, ref } from "vue";
import { useI18n } from "vue-i18n";
import { toast } from "vue-sonner";
import BrandMark from "@/components/common/BrandMark.vue";
import BudgetMeter from "@/components/common/BudgetMeter.vue";
import StatusBadge from "@/components/common/StatusBadge.vue";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { OPENAI_CHATGPT_PROVIDER_TYPE } from "@/constants/providers";
import { useProviderQuotaStore, type QuotaDisplayMode } from "@/stores/providerQuota";
import type { ProviderBalanceItem, ProviderQuotaWindow, ProviderRead } from "@/types/schemas";
import { getActiveLocale } from "@/utils/locale";
import { formatDate } from "@/utils/format";
import { providerIcon } from "@/utils/icons";
import { safeHttpUrl } from "@/utils/safeUrl";
import {
  OPENAI_CHATGPT_USAGE_URL,
  balanceLabel,
  balanceTone,
  estimateCostLabel,
  estimateProjectionTiming,
  estimateUsageDetail,
  formatQuotaMoney,
  isQuotaExplanationOnly,
  quotaBarClass,
  visibleQuotaBalances,
  windowLabel,
  type ProjectionTiming,
  type QuotaTone,
} from "./providerQuota";
import ProviderQuotaCompanionSection from "./ProviderQuotaCompanionSection.vue";
import ProviderQuotaWindowRow from "./ProviderQuotaWindowRow.vue";

const props = withDefaults(
  defineProps<{
    provider: ProviderRead;
    autoLoad?: boolean;
    showRefresh?: boolean;
    displayMode?: QuotaDisplayMode;
  }>(),
  { autoLoad: true, showRefresh: false, displayMode: undefined }
);

const emit = defineEmits<{
  companionChanged: [];
}>();

const { t } = useI18n();
const quotaStore = useProviderQuotaStore();
const effectiveMode = computed<QuotaDisplayMode>(() => props.displayMode ?? quotaStore.displayMode);

const quota = computed(() => quotaStore.getQuota(props.provider.name));
const loading = computed(() => quotaStore.isLoading(props.provider.name));
const loadError = computed(() => quotaStore.errorByProvider[props.provider.name] || "");

const brandIcon = computed(() =>
  providerIcon({
    type: props.provider.type,
    name: props.provider.name,
    iconUrl: props.provider.icon_url,
  })
);

const safeManagementUrl = computed(() => {
  const direct = safeHttpUrl(quota.value?.management_url);
  if (direct) return direct;
  if (props.provider.type === OPENAI_CHATGPT_PROVIDER_TYPE) return OPENAI_CHATGPT_USAGE_URL;
  return undefined;
});

const isOpenAIOAuth = computed(() => props.provider.type === OPENAI_CHATGPT_PROVIDER_TYPE);

const showCompanionSection = computed(() => {
  if (!isOpenAIOAuth.value) return false;
  if (!quota.value) return true;
  return (
    quota.value.companion_linked ||
    quota.value.status === "web_only" ||
    quota.value.code === "companion_required" ||
    quota.value.code === "companion_mismatch" ||
    quota.value.code === "companion_auth_failed"
  );
});

interface StatusChip {
  status: "success" | "warning" | "error" | "unknown";
  label: string;
}

// Routine "Healthy" on every provider is noise; only non-OK states earn a badge.
const statusChip = computed<StatusChip | null>(() => {
  const q = quota.value;
  if (!q) return null;
  if (q.stale) return { status: "warning", label: t("providers.quotaStateStale") };
  if (q.available === false)
    return { status: "error", label: t("providers.quotaStateUnavailable") };
  if (q.status === "ok") return null;
  if (q.status === "partial") return { status: "warning", label: t("providers.quotaStatePartial") };
  if (q.status === "web_only") return null;
  if (q.status === "not_configured") {
    return { status: "warning", label: t("providers.quotaStateNotConfigured") };
  }
  return { status: "error", label: t("providers.quotaStateUnavailable") };
});

const EXPLANATION_KEYS: Record<string, { title: string; body: string }> = {
  companion_required: {
    title: "providers.quotaExplainWebOnlyTitle",
    body: "providers.quotaExplainWebOnlyBody",
  },
  no_subscription: {
    title: "providers.quotaExplainNoSubscriptionTitle",
    body: "providers.quotaExplainNoSubscriptionBody",
  },
  credits_requires_management_key: {
    title: "providers.quotaExplainOpenRouterKeyTitle",
    body: "providers.quotaExplainOpenRouterKeyBody",
  },
  companion_mismatch: {
    title: "providers.quotaExplainCompanionMismatchTitle",
    body: "providers.quotaExplainCompanionMismatchBody",
  },
  companion_auth_failed: {
    title: "providers.quotaExplainCompanionAuthTitle",
    body: "providers.quotaExplainCompanionAuthBody",
  },
  oauth_not_connected: {
    title: "providers.quotaExplainOauthNotConnectedTitle",
    body: "providers.quotaExplainOauthNotConnectedBody",
  },
  no_windows: {
    title: "providers.quotaExplainNoWindowsTitle",
    body: "providers.quotaExplainNoWindowsBody",
  },
};

const explanationTitle = computed(() => {
  const q = quota.value;
  if (!q || !isQuotaExplanationOnly(q)) return "";
  const entry = q.code ? EXPLANATION_KEYS[q.code] : undefined;
  return t(entry ? entry.title : "providers.quotaExplainErrorTitle");
});

const explanationBody = computed(() => {
  const q = quota.value;
  if (!q || !isQuotaExplanationOnly(q)) return "";
  const entry = q.code ? EXPLANATION_KEYS[q.code] : undefined;
  return entry ? t(entry.body) : q.message || t("providers.quotaExplainErrorBody");
});

function isAuthRejection(raw: string): boolean {
  return /\b(401|403)\b/.test(raw) || /rejected the (credential|api key)/i.test(raw);
}

// Upstream messages arrive untranslated; localize common failures and keep raw detail in tooltips.
function localizedErrorMessage(raw: string): { text: string; raw: string } {
  return {
    text: isAuthRejection(raw)
      ? t("providers.quotaErrorAuthLocalized")
      : t("providers.quotaErrorGenericLocalized"),
    raw,
  };
}

const loadErrorInfo = computed(() =>
  loadError.value ? localizedErrorMessage(loadError.value) : null
);

const upstreamErrorInfo = computed(() => {
  const q = quota.value;
  if (!q || !isQuotaExplanationOnly(q)) return null;
  const raw = q.message || loadError.value;
  if (q.code && EXPLANATION_KEYS[q.code]) return null;
  if (!raw && q.status !== "error") return null;
  return localizedErrorMessage(raw || q.message || q.code || "error");
});

const explanationDetailRaw = computed(() => {
  if (upstreamErrorInfo.value?.raw) return upstreamErrorInfo.value.raw;
  const q = quota.value;
  if (!q || !isQuotaExplanationOnly(q)) return "";
  return (q.message || "").trim();
});

const partialNote = computed(() => {
  const q = quota.value;
  if (!q || isQuotaExplanationOnly(q)) return "";
  if (q.stale) return t("providers.quotaStaleNote");
  if (q.code === "credits_requires_management_key") {
    return t("providers.quotaExplainOpenRouterKeyPartialBody");
  }
  if (q.status === "partial") {
    return q.code === "partial_subscription_info"
      ? t("providers.quotaPartialPlanNote")
      : t("providers.quotaPartialGenericNote");
  }
  return "";
});

function toneTextClass(tone: QuotaTone): string {
  switch (tone) {
    case "error":
      return "text-status-error";
    case "warning":
      return "text-status-warning";
    case "muted":
      return "text-muted-foreground";
    default:
      return "text-foreground";
  }
}

function moneyToneClass(item: ProviderBalanceItem): string {
  return toneTextClass(balanceTone(item, quota.value?.available));
}

function balanceDisplayLabel(item: ProviderBalanceItem): string {
  const label = balanceLabel(item, t);
  const peers = displayBalances.value.filter((b) => balanceLabel(b, t) === label);
  return peers.length > 1 ? `${label} (${item.currency})` : label;
}

function balanceSubline(item: ProviderBalanceItem): string {
  const parts: string[] = [];
  if (item.granted !== null && item.granted !== undefined && item.granted > 0) {
    parts.push(`${t("providers.quotaGranted")} ${formatQuotaMoney(item.granted, item.currency)}`);
    if (item.topped_up !== null && item.topped_up !== undefined && item.topped_up > 0) {
      parts.push(
        `${t("providers.quotaToppedUp")} ${formatQuotaMoney(item.topped_up, item.currency)}`
      );
    }
  }
  if (parts.length === 0 && item.used !== null && item.used !== undefined) {
    parts.push(`${t("providers.quotaUsedTotal")} ${formatQuotaMoney(item.used, item.currency)}`);
  }
  if (
    balanceRemainingRatio(item) === null &&
    item.limit !== null &&
    item.limit !== undefined &&
    item.limit > 0
  ) {
    parts.push(
      t("providers.quotaLimitShort", { limit: formatQuotaMoney(item.limit, item.currency) })
    );
  }
  return parts.join(" · ");
}

const showLoadErrorDetail = ref(false);
const showUpstreamErrorDetail = ref(false);

async function copyErrorDetail(raw: string) {
  try {
    await navigator.clipboard.writeText(raw);
    toast.success(t("providers.quotaErrorCopied"));
  } catch {
    // Clipboard unavailable; raw detail remains selectable inside the disclosure.
  }
}

function balanceRemainingRatio(item: ProviderBalanceItem): number | null {
  if (
    item.limit === null ||
    item.limit === undefined ||
    item.limit <= 0 ||
    item.amount === null ||
    item.amount === undefined
  ) {
    return null;
  }
  return Math.min(1, Math.max(0, item.amount / item.limit));
}

function balanceBarClass(item: ProviderBalanceItem): string {
  const remainingRatio = balanceRemainingRatio(item);
  return remainingRatio === null ? "bg-primary" : quotaBarClass((1 - remainingRatio) * 100);
}

function balanceDisplayAmount(item: ProviderBalanceItem): number | null {
  if (effectiveMode.value !== "used" || balanceRemainingRatio(item) === null) {
    return item.amount ?? null;
  }
  if (typeof item.used === "number" && Number.isFinite(item.used)) return item.used;
  if (item.limit != null && item.amount != null) return item.limit - item.amount;
  return null;
}

function balanceMeterRatio(item: ProviderBalanceItem): number | null {
  const remainingRatio = balanceRemainingRatio(item);
  if (remainingRatio === null) return null;
  return effectiveMode.value === "used" ? 1 - remainingRatio : remainingRatio;
}

const estimate = computed(() => quota.value?.estimate ?? null);

const estimateWindowById = computed(
  () => new Map((estimate.value?.windows ?? []).map((w) => [w.id, w]))
);

function windowEstimate(window: ProviderQuotaWindow) {
  return estimateWindowById.value.get(window.id) ?? null;
}

function balanceEstimateFor(item: ProviderBalanceItem): ProjectionTiming | null {
  if (item.currency.toUpperCase() !== "USD") return null;
  const found = estimate.value?.balances.find(
    (b) => b.id === item.id && b.currency.toUpperCase() === "USD"
  );
  if (!found?.estimated_exhausted_at) return null;
  const at = Date.parse(found.estimated_exhausted_at);
  if (!Number.isFinite(at) || at <= Date.now()) return null;
  return estimateProjectionTiming(found, t, Date.now(), "balance");
}

const allWindows = computed(() => quota.value?.windows ?? []);
const displayBalances = computed(() =>
  visibleQuotaBalances(quota.value?.balances ?? [], allWindows.value)
);
const balanceById = computed(() => {
  const map = new Map<string, ProviderBalanceItem>();
  for (const item of quota.value?.balances ?? []) {
    if (!map.has(item.id)) map.set(item.id, item);
  }
  return map;
});

type AllowanceRow =
  | {
      kind: "window";
      key: string;
      window: ProviderQuotaWindow;
      balance: ProviderBalanceItem | null;
    }
  | { kind: "balance"; key: string; item: ProviderBalanceItem };

const allowanceRows = computed<AllowanceRow[]>(() => {
  if (!quota.value) return [];
  const windows = allWindows.value;
  const balances = displayBalances.value;
  const toWindowRow = (window: ProviderQuotaWindow): AllowanceRow => ({
    kind: "window",
    key: `window-${window.id}`,
    window,
    balance: balanceById.value.get(window.id) ?? null,
  });
  const toBalanceRow = (item: ProviderBalanceItem): AllowanceRow => ({
    kind: "balance",
    key: `balance-${item.id}-${item.currency}`,
    item,
  });
  if (windows.length === 0) {
    return balances.map((item) => toBalanceRow(item));
  }
  const primaryBalances = balances.filter((b) => b.id === "balance");
  const secondaryBalances = balances.filter((b) => b.id !== "balance");
  return [
    ...primaryBalances.map(toBalanceRow),
    ...windows.map(toWindowRow),
    ...secondaryBalances.map(toBalanceRow),
  ];
});

const orphanEstimateWindows = computed(() => {
  const explicitIds = new Set((quota.value?.windows ?? []).map((w) => w.id));
  return (estimate.value?.windows ?? []).filter((w) => !explicitIds.has(w.id));
});

const estimatePeriods = computed(() => {
  const est = estimate.value;
  if (!est) return [];
  return [
    { id: "24h", label: t("providers.quotaEstimateLast24h"), usage: est.usage_24h },
    { id: "7d", label: t("providers.quotaEstimateLast7d"), usage: est.usage_7d },
    { id: "30d", label: t("providers.quotaEstimateLast30d"), usage: est.usage_30d },
  ];
});

const hasPricedPeriodUsage = computed(() =>
  estimatePeriods.value.some((p) => p.usage.equivalent_api_cost_usd !== null)
);

function orphanTiming(item: (typeof orphanEstimateWindows.value)[number]): ProjectionTiming {
  return estimateProjectionTiming(item, t, Date.now()) ?? { text: "", tone: "muted" };
}

const fetchedTimeLabel = computed(() => {
  const raw = quota.value?.fetched_at;
  if (!raw) return "";
  const date = new Date(raw);
  if (Number.isNaN(date.getTime())) return "";
  try {
    return new Intl.DateTimeFormat(getActiveLocale(), {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
      hour12: false,
    }).format(date);
  } catch {
    return date.toLocaleTimeString();
  }
});

async function refresh(force = true) {
  await quotaStore.fetchQuota(props.provider.name, { force });
}

async function onCompanionChanged() {
  await quotaStore.fetchQuota(props.provider.name, { force: true });
  emit("companionChanged");
}

onMounted(() => {
  if (props.autoLoad && !quota.value) {
    void quotaStore.fetchQuota(props.provider.name);
  }
});
</script>

<template>
  <article
    class="flex min-w-0 flex-col space-y-5"
    :aria-busy="loading || undefined"
    :data-provider-quota="provider.name"
  >
    <!-- Provider identity bar -->
    <div class="flex flex-wrap items-center justify-between gap-3">
      <div class="flex min-w-0 items-center gap-2.5">
        <BrandMark :icon="brandIcon" :label="provider.name" size="md" class="shrink-0" />
        <div class="min-w-0">
          <div class="flex flex-wrap items-center gap-2">
            <h3 class="truncate text-base font-semibold text-foreground" :title="provider.name">
              {{ provider.name }}
            </h3>
            <Badge
              v-if="quota?.plan_name"
              variant="secondary"
              class="shrink-0 px-1.5 py-0 text-[11px] font-medium"
            >
              {{ quota.plan_name }}
            </Badge>
            <StatusBadge
              v-if="statusChip"
              variant="status"
              :status="statusChip.status"
              class="shrink-0"
            >
              {{ statusChip.label }}
            </StatusBadge>
          </div>
          <p
            v-if="!loading && fetchedTimeLabel && !isQuotaExplanationOnly(quota)"
            class="mt-0.5 font-mono text-[11px] tabular-nums text-muted-foreground"
            :title="quota?.fetched_at ? formatDate(quota.fetched_at) : undefined"
          >
            {{ t("providers.quotaUpdatedAt", { time: fetchedTimeLabel }) }}
          </p>
        </div>
      </div>

      <div class="flex shrink-0 items-center gap-1.5">
        <Button
          v-if="showRefresh"
          variant="ghost"
          size="sm"
          class="h-8 gap-1.5 px-2.5 text-xs text-muted-foreground hover:text-foreground"
          :disabled="loading"
          :aria-label="t('providers.quotaRefresh')"
          data-test="provider-quota-refresh"
          @click="refresh(true)"
        >
          <RefreshCw class="size-3.5" :class="{ 'animate-spin': loading }" aria-hidden="true" />
          {{ t("common.refresh") }}
        </Button>

        <a
          v-if="safeManagementUrl"
          :href="safeManagementUrl"
          target="_blank"
          rel="noopener noreferrer"
          class="inline-flex h-8 shrink-0 items-center gap-1 rounded-md border border-border/60 px-2.5 text-xs font-medium whitespace-nowrap text-muted-foreground transition-colors hover:border-border hover:bg-muted/40 hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring max-sm:min-h-11"
        >
          {{
            isOpenAIOAuth ? t("providers.quotaOpenChatGptUsage") : t("providers.quotaOpenConsole")
          }}
          <ExternalLink class="size-3" aria-hidden="true" />
        </a>
      </div>
    </div>

    <!-- Request-level failure -->
    <div
      v-if="loadError"
      role="alert"
      class="rounded-lg bg-status-warning/10 px-3.5 py-3 text-xs text-foreground"
    >
      <div class="flex items-start gap-2.5">
        <TriangleAlert class="mt-0.5 size-4 shrink-0 text-status-warning" aria-hidden="true" />
        <div class="min-w-0 flex-1 space-y-1.5">
          <p class="font-medium">{{ t("providers.quotaLoadFailed") }}</p>
          <p
            v-if="loadErrorInfo"
            class="leading-relaxed text-pretty text-muted-foreground wrap-break-word"
            :title="loadErrorInfo.raw"
          >
            {{ loadErrorInfo.text }}
          </p>
          <div class="flex flex-wrap items-center gap-2.5 pt-0.5">
            <Button
              variant="outline"
              size="sm"
              class="h-7 text-xs max-sm:h-11"
              :disabled="loading"
              @click="refresh(true)"
            >
              {{ t("common.retry") }}
            </Button>
            <button
              v-if="loadErrorInfo?.raw"
              type="button"
              class="inline-flex cursor-pointer items-center gap-1 rounded px-1 py-1 text-xs text-muted-foreground underline decoration-border underline-offset-4 hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring max-sm:min-h-11"
              :aria-expanded="showLoadErrorDetail"
              @click="showLoadErrorDetail = !showLoadErrorDetail"
            >
              <ChevronDown v-if="showLoadErrorDetail" class="size-3" aria-hidden="true" />
              <ChevronRight v-else class="size-3" aria-hidden="true" />
              <span>{{ t("providers.quotaErrorDetails") }}</span>
            </button>
          </div>
          <div
            v-if="showLoadErrorDetail && loadErrorInfo?.raw"
            class="flex items-start justify-between gap-2 rounded-md bg-background/80 p-2"
          >
            <code class="min-w-0 font-mono text-[11px] break-words text-foreground">{{
              loadErrorInfo.raw
            }}</code>
            <button
              type="button"
              class="shrink-0 cursor-pointer rounded p-1 text-muted-foreground hover:bg-muted hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              :aria-label="t('providers.quotaErrorCopy')"
              @click="copyErrorDetail(loadErrorInfo.raw)"
            >
              <Copy class="size-3" aria-hidden="true" />
            </button>
          </div>
        </div>
      </div>
    </div>

    <!-- First-load skeleton -->
    <div
      v-if="loading && !quota"
      class="space-y-4 py-1"
      role="status"
      :aria-label="t('common.loading')"
    >
      <div v-for="i in 2" :key="i" class="space-y-2">
        <div class="flex justify-between">
          <Skeleton class="h-4 w-28" />
          <Skeleton class="h-4 w-16" />
        </div>
        <Skeleton class="h-2 w-full rounded-full" />
        <Skeleton class="h-3 w-40" />
      </div>
    </div>

    <template v-else-if="quota">
      <!-- Explanation-only states -->
      <div
        v-if="isQuotaExplanationOnly(quota)"
        class="flex items-start gap-2.5 rounded-lg bg-muted/30 px-3.5 py-3"
      >
        <TriangleAlert
          v-if="upstreamErrorInfo || quota.status === 'error' || quota.code?.includes('auth')"
          class="mt-0.5 size-4 shrink-0 text-status-warning"
          aria-hidden="true"
        />
        <Info v-else class="mt-0.5 size-4 shrink-0 text-muted-foreground" aria-hidden="true" />
        <div class="min-w-0 flex-1 space-y-2.5">
          <div class="space-y-1">
            <p class="text-xs font-semibold text-foreground">{{ explanationTitle }}</p>
            <p
              class="text-xs leading-relaxed text-pretty text-muted-foreground"
              :title="upstreamErrorInfo?.raw"
            >
              {{ upstreamErrorInfo ? upstreamErrorInfo.text : explanationBody }}
            </p>
          </div>

          <div class="flex flex-wrap items-center gap-x-3 gap-y-1.5 pt-0.5">
            <a
              v-if="quota.code === 'companion_required' && safeManagementUrl"
              :href="safeManagementUrl"
              target="_blank"
              rel="noopener noreferrer"
              class="inline-flex h-7 items-center gap-1.5 rounded-md bg-primary px-2.5 text-xs font-medium text-primary-foreground transition-colors hover:bg-primary/90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring max-sm:min-h-11"
            >
              {{ t("providers.quotaOpenChatGptUsage") }}
              <ExternalLink class="size-3" aria-hidden="true" />
            </a>
            <Button
              v-if="quota.code !== 'companion_required' && quota.code !== 'oauth_not_connected'"
              variant="outline"
              size="sm"
              class="h-7 text-xs max-sm:h-11"
              :disabled="loading"
              @click="refresh(true)"
            >
              {{ t("common.retry") }}
            </Button>
            <button
              v-if="explanationDetailRaw"
              type="button"
              class="inline-flex cursor-pointer items-center gap-1 rounded text-xs text-muted-foreground underline decoration-border underline-offset-4 hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring max-sm:min-h-11"
              :aria-expanded="showUpstreamErrorDetail"
              @click="showUpstreamErrorDetail = !showUpstreamErrorDetail"
            >
              <ChevronDown v-if="showUpstreamErrorDetail" class="size-3" aria-hidden="true" />
              <ChevronRight v-else class="size-3" aria-hidden="true" />
              <span>{{ t("providers.quotaErrorDetails") }}</span>
            </button>
          </div>

          <div
            v-if="showUpstreamErrorDetail && explanationDetailRaw"
            class="flex items-start justify-between gap-2 rounded-md bg-background p-2 text-xs"
          >
            <code class="min-w-0 font-mono text-[11px] break-words text-foreground">{{
              explanationDetailRaw
            }}</code>
            <button
              type="button"
              class="shrink-0 cursor-pointer rounded p-1 text-muted-foreground hover:bg-muted hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              :aria-label="t('providers.quotaErrorCopy')"
              @click="copyErrorDetail(explanationDetailRaw)"
            >
              <Copy class="size-3" aria-hidden="true" />
            </button>
          </div>
        </div>
      </div>

      <!-- Tier 1: Live upstream allowances (balances + subscription windows) -->
      <section v-if="allowanceRows.length > 0" class="space-y-3 border-t border-border/50 pt-4">
        <h4 class="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
          {{ t("providers.quotaLiveAllowances") }}
        </h4>

        <div class="divide-y divide-border/50">
          <template v-for="row in allowanceRows" :key="row.key">
            <ProviderQuotaWindowRow
              v-if="row.kind === 'window'"
              :provider-name="provider.name"
              :window="row.window"
              :estimate="windowEstimate(row.window)"
              :balance="row.balance"
              :display-mode="effectiveMode"
            />
            <div
              v-else
              class="space-y-2 py-3 first:pt-1 last:pb-1"
              :data-quota-balance="row.item.id"
              :data-quota-balance-currency="row.item.currency"
            >
              <div class="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-0.5">
                <span class="text-xs font-medium text-muted-foreground">
                  {{ balanceDisplayLabel(row.item) }}
                </span>
                <div class="flex items-baseline gap-1.5 tabular-nums">
                  <span class="font-mono text-base font-semibold" :class="moneyToneClass(row.item)">
                    {{ formatQuotaMoney(balanceDisplayAmount(row.item), row.item.currency) }}
                  </span>
                  <span
                    v-if="balanceRemainingRatio(row.item) !== null"
                    class="font-mono text-xs text-muted-foreground"
                  >
                    / {{ formatQuotaMoney(row.item.limit, row.item.currency) }}
                  </span>
                  <span
                    v-if="balanceRemainingRatio(row.item) !== null"
                    class="text-[11px] text-muted-foreground"
                  >
                    {{
                      effectiveMode === "used"
                        ? t("providers.quotaUsedTag")
                        : t("providers.quotaLeftTag")
                    }}
                  </span>
                </div>
              </div>

              <BudgetMeter
                v-if="balanceRemainingRatio(row.item) !== null"
                class="h-2"
                :ratio="balanceMeterRatio(row.item)"
                :label="balanceDisplayLabel(row.item)"
                :value-text="formatQuotaMoney(balanceDisplayAmount(row.item), row.item.currency)"
                :mode="effectiveMode"
                :bar-class="balanceBarClass(row.item)"
              />

              <div
                v-if="balanceSubline(row.item) || balanceEstimateFor(row.item)"
                class="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 text-xs text-muted-foreground"
              >
                <span v-if="balanceSubline(row.item)" class="font-mono text-[11px] tabular-nums">{{
                  balanceSubline(row.item)
                }}</span>
                <span
                  v-if="balanceEstimateFor(row.item)"
                  class="ml-auto whitespace-nowrap font-medium"
                  :class="toneTextClass(balanceEstimateFor(row.item)!.tone)"
                  :data-balance-estimate="row.item.id"
                >
                  {{ balanceEstimateFor(row.item)!.text }}
                </span>
              </div>
            </div>
          </template>
        </div>
      </section>

      <p v-if="partialNote" class="flex items-start gap-1.5 text-xs text-muted-foreground">
        <Info
          v-if="quota.code === 'credits_requires_management_key' && !quota.stale"
          class="mt-0.5 size-3.5 shrink-0 text-muted-foreground"
          aria-hidden="true"
        />
        <TriangleAlert
          v-else
          class="mt-0.5 size-3.5 shrink-0 text-status-warning"
          aria-hidden="true"
        />
        <span>{{ partialNote }}</span>
      </p>
    </template>

    <!-- Tier 2: Proxy-tracked API-equivalent usage & burn estimates -->
    <section
      v-if="estimate"
      class="space-y-3 border-t border-border/50 pt-4"
      data-quota-estimate
      :aria-label="t('providers.quotaEstimateWindowDetailLabel')"
    >
      <div class="flex items-center justify-between gap-2">
        <div class="flex items-center gap-1.5">
          <h4 class="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
            {{ t("providers.quotaUsageEstimates") }}
          </h4>
          <Tooltip>
            <TooltipTrigger as-child>
              <button
                type="button"
                class="inline-flex cursor-pointer items-center rounded p-0.5 text-muted-foreground/75 transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                :aria-label="t('providers.quotaEstimateWindowMetaTooltipTitle')"
              >
                <Info class="size-3.5" aria-hidden="true" />
              </button>
            </TooltipTrigger>
            <TooltipContent class="max-w-xs text-xs leading-relaxed">
              {{ t("providers.quotaEstimateDisclaimer") }}
            </TooltipContent>
          </Tooltip>
        </div>
      </div>

      <div class="rounded-lg border border-border/60 bg-muted/20 divide-y divide-border/50">
        <dl class="grid grid-cols-3 divide-x divide-border/50">
          <div
            v-for="period in estimatePeriods"
            :key="period.id"
            :data-estimate-period="period.id"
            class="px-3 py-2.5"
          >
            <dt class="truncate text-[11px] whitespace-nowrap text-muted-foreground">
              {{ period.label }}
            </dt>
            <dd
              class="mt-1 font-mono text-sm font-semibold whitespace-nowrap tabular-nums text-foreground"
            >
              {{ estimateCostLabel(period.usage, t) }}
            </dd>
            <p
              v-if="period.usage.requests > 0 || period.usage.total_tokens > 0"
              class="mt-0.5 truncate font-mono text-[11px] tabular-nums text-muted-foreground"
              :title="estimateUsageDetail(period.usage, t)"
            >
              {{ estimateUsageDetail(period.usage, t) }}
            </p>
          </div>
        </dl>

        <div
          v-if="estimate.burn_rate_usd_per_day !== null || estimate.projected_30d_usd !== null"
          class="grid grid-cols-2 divide-x divide-border/50 bg-muted/10"
        >
          <div
            v-if="estimate.burn_rate_usd_per_day !== null"
            class="flex flex-col gap-0.5 px-3 py-2"
          >
            <span class="text-[11px] text-muted-foreground">
              {{ t("providers.quotaEstimateBurnRate") }}
            </span>
            <span class="font-mono text-xs font-semibold tabular-nums text-foreground">
              {{
                t("providers.quotaEstimatePerDay", {
                  amount: formatQuotaMoney(estimate.burn_rate_usd_per_day, "USD"),
                })
              }}
            </span>
          </div>
          <div v-if="estimate.projected_30d_usd !== null" class="flex flex-col gap-0.5 px-3 py-2">
            <span class="text-[11px] text-muted-foreground">
              {{ t("providers.quotaEstimateProjected30d") }}
            </span>
            <span class="font-mono text-xs font-semibold tabular-nums text-foreground">
              {{ formatQuotaMoney(estimate.projected_30d_usd, "USD") }}
            </span>
          </div>
        </div>
      </div>

      <p
        v-if="!hasPricedPeriodUsage || estimate.usage_30d.unpriced_requests > 0"
        class="text-xs leading-relaxed text-pretty text-muted-foreground"
      >
        <span v-if="!hasPricedPeriodUsage">{{ t("providers.quotaEstimateNoPricedUsage") }}</span>
        <span v-if="estimate.usage_30d.unpriced_requests > 0" class="text-status-warning">
          {{
            t("providers.quotaEstimateUnpricedNote", {
              count: estimate.usage_30d.unpriced_requests,
            })
          }}
        </span>
      </p>

      <!-- Estimate-only windows with no upstream window row -->
      <div
        v-for="item in orphanEstimateWindows"
        :key="`orphan-${item.id}`"
        class="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 text-xs"
        :data-estimate-window="item.id"
      >
        <span class="font-medium text-foreground">{{
          windowLabel({ id: item.id, label: item.label }, t)
        }}</span>
        <span :class="toneTextClass(orphanTiming(item).tone)">{{ orphanTiming(item).text }}</span>
        <span class="whitespace-nowrap text-muted-foreground">
          {{ t("providers.quotaEstimateWindowSpend") }}
          <span class="ml-1 font-mono tabular-nums text-foreground">
            {{ estimateCostLabel(item.usage, t) }}
          </span>
        </span>
      </div>
    </section>

    <!-- Tier 3: OpenAI Codex companion management -->
    <ProviderQuotaCompanionSection
      v-if="showCompanionSection"
      :provider="provider"
      @changed="onCompanionChanged"
    />
  </article>
</template>
