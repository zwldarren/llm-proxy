<script setup lang="ts">
import { ExternalLink, Info, RefreshCw, TriangleAlert } from "@lucide/vue";
import { computed, onMounted } from "vue";
import { useI18n } from "vue-i18n";
import BudgetMeter from "@/components/common/BudgetMeter.vue";
import StatusBadge from "@/components/common/StatusBadge.vue";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { OPENAI_CHATGPT_PROVIDER_TYPE } from "@/constants/providers";
import { useProviderQuotaStore } from "@/stores/providerQuota";
import type {
  ProviderBalanceItem,
  ProviderQuotaEstimateUsage,
  ProviderQuotaEstimateWindow,
  ProviderQuotaModelEquivalent,
  ProviderQuotaRead,
  ProviderQuotaWindow,
  ProviderRead,
} from "@/types/schemas";
import { formatDate } from "@/utils/format";
import { safeHttpUrl } from "@/utils/safeUrl";
import {
  OPENAI_CHATGPT_USAGE_URL,
  balanceLabel,
  balanceTone,
  estimateConfidenceLabel,
  estimateCostLabel,
  estimateBasisLabel,
  estimateModelLabel,
  estimateModelWeightLabel,
  estimateProjectionTiming,
  estimateUsageDetail,
  formatPercentBurnPerDay,
  formatQuotaMoney,
  formatResetCountdown,
  isQuotaExplanationOnly,
  quotaBarClass,
  windowLabel,
  windowRemainingPercent,
  windowTone,
  windowUsedRatio,
  type ProjectionTiming,
} from "./providerQuota";
import ProviderQuotaCompanionSection from "./ProviderQuotaCompanionSection.vue";

const props = withDefaults(
  defineProps<{
    provider: ProviderRead;
    autoLoad?: boolean;
  }>(),
  { autoLoad: true }
);

const { t } = useI18n();
const quotaStore = useProviderQuotaStore();

const quota = computed(() => quotaStore.getQuota(props.provider.name));
const loading = computed(() => quotaStore.isLoading(props.provider.name));
const loadError = computed(() => quotaStore.errorByProvider[props.provider.name] || "");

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
    quota.value.code === "companion_mismatch" ||
    quota.value.code === "companion_auth_failed"
  );
});

interface StatusChip {
  status: "success" | "warning" | "error" | "unknown";
  label: string;
}

const statusChip = computed<StatusChip | null>(() => {
  const q = quota.value;
  if (!q) return null;
  if (q.stale) return { status: "warning", label: t("providers.quotaStateStale") };
  if (q.available === false)
    return { status: "error", label: t("providers.quotaStateUnavailable") };
  if (q.status === "ok") return { status: "success", label: t("providers.quotaStateOk") };
  if (q.status === "partial") return { status: "warning", label: t("providers.quotaStatePartial") };
  if (q.status === "web_only")
    return { status: "unknown", label: t("providers.quotaStateWebOnly") };
  if (q.status === "not_configured") {
    return { status: "warning", label: t("providers.quotaStateNotConfigured") };
  }
  return { status: "warning", label: t("providers.quotaStateUnavailable") };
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
      : q.message || t("providers.quotaPartialGenericNote");
  }
  return "";
});

function moneyToneClass(item: ProviderBalanceItem): string {
  const tone = balanceTone(item, quota.value?.available);
  if (tone === "error") return "text-status-error";
  return "text-foreground";
}

function windowToneClass(window: ProviderQuotaWindow): string {
  switch (windowTone(window)) {
    case "error":
      return "text-status-error";
    case "warning":
      return "text-status-warning";
    default:
      return "text-foreground";
  }
}

function windowRemainingLabel(window: ProviderQuotaWindow): string {
  const remaining = windowRemainingPercent(window);
  if (remaining === null) return "—";
  return t("providers.quotaRemainingPercent", { percent: Math.round(remaining) });
}

function windowRatioLabel(window: ProviderQuotaWindow): string {
  return `${windowLabel(window, t)} — ${windowRemainingLabel(window)}`;
}

function balanceSubline(item: ProviderBalanceItem): string {
  const parts: string[] = [];
  if (item.granted !== null && item.granted !== undefined) {
    parts.push(`${t("providers.quotaGranted")} ${formatQuotaMoney(item.granted, item.currency)}`);
  }
  if (item.topped_up !== null && item.topped_up !== undefined) {
    parts.push(
      `${t("providers.quotaToppedUp")} ${formatQuotaMoney(item.topped_up, item.currency)}`
    );
  }
  if (
    item.id === "balance" &&
    item.used !== null &&
    item.used !== undefined &&
    item.granted === null &&
    item.topped_up === null
  ) {
    parts.push(`${t("providers.quotaUsedTotal")} ${formatQuotaMoney(item.used, item.currency)}`);
  }
  if (item.limit !== null && item.limit !== undefined && item.amount !== null) {
    parts.push(t("providers.quotaOfLimit", { limit: formatQuotaMoney(item.limit, item.currency) }));
  }
  return parts.join(" · ");
}

function balanceBarRatio(item: ProviderBalanceItem): number | null {
  // Only draw a consumption bar for grant/limit allowances, not for OpenRouter's
  // cumulative all-time purchased-credit counter.
  if (item.id !== "monthly_credits" && item.id !== "key_limit") return null;
  if (
    item.limit === null ||
    item.limit === undefined ||
    item.limit <= 0 ||
    item.amount === null ||
    item.amount === undefined
  ) {
    return null;
  }
  return (item.limit - item.amount) / item.limit;
}

function balanceBarClass(item: ProviderBalanceItem): string {
  const ratio = balanceBarRatio(item);
  if (ratio === null) return "bg-primary";
  return quotaBarClass(ratio * 100);
}

const estimate = computed(() => quota.value?.estimate ?? null);

const estimateUsagePeriods = computed(() => {
  const est = estimate.value;
  if (!est) return [];
  return [
    { id: "24h", label: t("providers.quotaEstimateLast24h"), usage: est.usage_24h },
    { id: "7d", label: t("providers.quotaEstimateLast7d"), usage: est.usage_7d },
    { id: "30d", label: t("providers.quotaEstimateLast30d"), usage: est.usage_30d },
  ];
});

function windowEstimateLabel(item: ProviderQuotaEstimateWindow): string {
  const upstream = quota.value?.windows.find((w) => w.id === item.id);
  return windowLabel(upstream ?? { id: item.id, label: item.label }, t);
}

function estimateWindowTiming(item: ProviderQuotaEstimateWindow): ProjectionTiming {
  return (
    estimateProjectionTiming(item, t) ?? {
      text: t("providers.quotaEstimateNotEnoughData"),
      tone: "muted",
    }
  );
}

function estimateTimingClass(timing: ProjectionTiming): string {
  switch (timing.tone) {
    case "warning":
      return "text-status-warning";
    case "error":
      return "text-status-error";
    case "muted":
      return "text-muted-foreground";
    default:
      return "text-foreground";
  }
}

function balanceEstimateFor(item: ProviderBalanceItem) {
  if (item.currency.toUpperCase() !== "USD") return null;
  const found = estimate.value?.balances.find(
    (b) => b.id === item.id && b.currency.toUpperCase() === "USD"
  );
  if (!found || !found.estimated_exhausted_at) return null;
  return estimateProjectionTiming(found, t, Date.now(), "balance");
}

function unpricedNote(usage: ProviderQuotaEstimateUsage): string {
  return t("providers.quotaEstimateUnpricedNote", { count: usage.unpriced_requests });
}

function basisTitle(item: ProviderQuotaEstimateWindow): string | undefined {
  if (item.basis !== "model_calibrated") return undefined;
  return t("providers.quotaEstimateCalibrationPairs", { count: item.calibration_pairs });
}

function modelRateHint(model: ProviderQuotaModelEquivalent): string | undefined {
  if (model.quota_percent_per_usd === null || model.quota_percent_per_usd === undefined) {
    return undefined;
  }
  return `${model.quota_percent_per_usd}%/$`;
}

async function refresh(force = true) {
  await quotaStore.fetchQuota(props.provider.name, { force });
}

async function onCompanionChanged() {
  await quotaStore.fetchQuota(props.provider.name, { force: true });
}

onMounted(() => {
  if (props.autoLoad && !quota.value) {
    void quotaStore.fetchQuota(props.provider.name);
  }
});
</script>

<template>
  <div class="space-y-4" :aria-busy="loading || undefined">
    <!-- Header strip -->
    <div class="flex flex-wrap items-center justify-between gap-2">
      <div class="flex flex-wrap items-center gap-2">
        <Badge v-if="quota?.plan_name" variant="secondary" class="font-medium">
          {{ quota.plan_name }}
        </Badge>
        <StatusBadge v-if="statusChip" variant="status" :status="statusChip.status">
          {{ statusChip.label }}
        </StatusBadge>
        <span v-if="quota?.fetched_at" class="text-xs text-muted-foreground">
          {{ t("providers.quotaUpdatedAt", { time: formatDate(quota.fetched_at) }) }}
        </span>
      </div>
      <div class="flex items-center gap-1.5">
        <a
          v-if="safeManagementUrl"
          :href="safeManagementUrl"
          target="_blank"
          rel="noopener noreferrer"
          class="inline-flex h-8 items-center gap-1.5 rounded-md border border-border bg-background px-2.5 text-xs font-medium text-foreground transition-colors hover:bg-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          {{ t("providers.quotaOpenConsole") }}
          <ExternalLink class="h-3.5 w-3.5" aria-hidden="true" />
        </a>
        <Button
          variant="outline"
          size="sm"
          class="h-8"
          :disabled="loading"
          :aria-label="t('providers.quotaRefresh')"
          @click="refresh(true)"
        >
          <RefreshCw class="h-3.5 w-3.5" :class="{ 'animate-spin': loading }" aria-hidden="true" />
          {{ t("common.refresh") }}
        </Button>
      </div>
    </div>

    <!-- Request-level network/server failure -->
    <div
      v-if="loadError"
      role="alert"
      class="flex items-start gap-2 rounded-lg border border-status-warning/30 bg-status-warning/15 p-3 text-xs text-foreground"
    >
      <TriangleAlert class="mt-0.5 h-3.5 w-3.5 shrink-0 text-status-warning" aria-hidden="true" />
      <div class="min-w-0 space-y-1">
        <p class="font-medium">{{ t("providers.quotaLoadFailed") }}</p>
        <p class="text-muted-foreground wrap-break-word">{{ loadError }}</p>
      </div>
    </div>

    <!-- First-load skeleton -->
    <div
      v-if="loading && !quota"
      class="space-y-4 py-2"
      role="status"
      :aria-label="t('common.loading')"
    >
      <div v-for="i in 2" :key="i" class="space-y-2">
        <div class="flex justify-between">
          <Skeleton class="h-4 w-24" />
          <Skeleton class="h-4 w-16" />
        </div>
        <Skeleton class="h-1.5 w-full rounded-full" />
      </div>
    </div>

    <template v-else-if="quota">
      <!-- Explanation-only states -->
      <div
        v-if="isQuotaExplanationOnly(quota)"
        class="space-y-3 rounded-lg border border-border/60 bg-muted/20 p-4"
      >
        <div class="flex items-start gap-2.5">
          <Info
            class="mt-0.5 h-4 w-4 shrink-0"
            :class="
              quota.status === 'error' || quota.code?.includes('auth')
                ? 'text-status-warning'
                : 'text-muted-foreground'
            "
            aria-hidden="true"
          />
          <div class="min-w-0 space-y-1.5">
            <p class="text-sm font-medium text-foreground">{{ explanationTitle }}</p>
            <p class="text-xs leading-relaxed text-muted-foreground">{{ explanationBody }}</p>
            <p
              v-if="quota.message && explanationBody !== quota.message"
              class="text-[11px] leading-relaxed text-muted-foreground/80"
            >
              {{ quota.message }}
            </p>
          </div>
        </div>
        <div class="flex flex-wrap items-center gap-2 pl-6">
          <a
            v-if="quota.code === 'companion_required' && safeManagementUrl"
            :href="safeManagementUrl"
            target="_blank"
            rel="noopener noreferrer"
            class="inline-flex h-8 items-center gap-1.5 rounded-md bg-primary px-3 text-xs font-medium text-primary-foreground transition-colors hover:bg-primary/90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          >
            {{ t("providers.quotaOpenChatGptUsage") }}
            <ExternalLink class="h-3.5 w-3.5" aria-hidden="true" />
          </a>
          <Button
            v-if="quota.code !== 'companion_required' && quota.code !== 'oauth_not_connected'"
            variant="outline"
            size="sm"
            class="h-8"
            :disabled="loading"
            @click="refresh(true)"
          >
            {{ t("common.retry") }}
          </Button>
        </div>
      </div>

      <template v-else>
        <!-- Balances -->
        <div v-if="quota.balances.length > 0" class="space-y-3">
          <div
            v-for="item in quota.balances"
            :key="item.id"
            class="space-y-1.5"
            :data-quota-balance="item.id"
          >
            <div class="flex items-baseline justify-between gap-3">
              <span class="text-xs font-medium text-muted-foreground">
                {{ balanceLabel(item, t) }}
              </span>
              <span class="text-data" :class="moneyToneClass(item)">
                {{ formatQuotaMoney(item.amount, item.currency) }}
              </span>
            </div>
            <BudgetMeter
              v-if="balanceBarRatio(item) !== null"
              :ratio="balanceBarRatio(item)"
              :label="balanceLabel(item, t)"
              :bar-class="balanceBarClass(item)"
            />
            <div
              class="flex flex-wrap items-center justify-between gap-x-3 gap-y-0.5 text-[11px] text-muted-foreground"
            >
              <span v-if="balanceSubline(item)">{{ balanceSubline(item) }}</span>
              <span v-else />
              <span v-if="item.reset_interval" class="font-mono">
                {{ item.reset_interval }}
              </span>
            </div>
            <p
              v-if="balanceEstimateFor(item)"
              class="text-[11px]"
              :class="estimateTimingClass(balanceEstimateFor(item)!)"
              :data-balance-estimate="item.id"
            >
              {{ balanceEstimateFor(item)!.text }}
            </p>
          </div>
        </div>

        <!-- Quota windows -->
        <div v-if="quota.windows.length > 0" class="space-y-3.5">
          <div
            v-for="window in quota.windows"
            :key="window.id"
            class="space-y-1.5"
            :data-quota-window="window.id"
          >
            <div class="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-0.5">
              <div class="flex items-center gap-2">
                <span class="text-xs font-medium text-foreground">
                  {{ windowLabel(window, t) }}
                </span>
              </div>
              <div class="flex items-center gap-2 text-data-xs">
                <span
                  v-if="windowTone(window) !== 'normal'"
                  class="rounded border px-1.5 py-0 text-[10px]"
                  :class="
                    windowTone(window) === 'error'
                      ? 'border-status-error/30 bg-status-error/15 text-status-error'
                      : 'border-status-warning/30 bg-status-warning/15 text-status-warning'
                  "
                >
                  {{
                    window.status === "rate-limited"
                      ? t("providers.quotaRateLimited")
                      : t("providers.quotaNearLimit")
                  }}
                </span>
                <span :class="windowToneClass(window)">{{ windowRemainingLabel(window) }}</span>
              </div>
            </div>
            <BudgetMeter
              :ratio="windowUsedRatio(window)"
              :label="windowRatioLabel(window)"
              :bar-class="quotaBarClass(window.used_percent)"
            />
            <div
              class="flex flex-wrap items-center justify-between gap-x-3 text-[11px] text-muted-foreground"
            >
              <span
                v-if="window.used_percent !== null && window.used_percent !== undefined"
                class="text-data-xs text-[11px]"
              >
                {{ t("providers.quotaUsedPercent", { percent: Math.round(window.used_percent) }) }}
              </span>
              <span
                v-if="window.resets_at"
                class="ml-auto text-data-xs text-[11px]"
                :title="formatDate(window.resets_at)"
              >
                {{ formatResetCountdown(window.resets_at, t) }}
              </span>
            </div>
          </div>
        </div>

        <!-- Partial / stale note -->
        <p v-if="partialNote" class="flex items-start gap-1.5 text-xs text-muted-foreground">
          <TriangleAlert
            class="mt-0.5 h-3.5 w-3.5 shrink-0 text-status-warning"
            aria-hidden="true"
          />
          <span>{{ partialNote }}</span>
        </p>
      </template>

      <!-- Usage-derived estimate: shown for every quota state, including web_only. -->
      <section
        v-if="estimate"
        class="space-y-4 rounded-lg border border-border/60 bg-muted/15 p-3.5"
        data-quota-estimate
        :aria-label="t('providers.quotaEstimateTitle')"
      >
        <div class="flex flex-wrap items-center justify-between gap-2">
          <h4 class="text-xs font-semibold text-foreground">
            {{ t("providers.quotaEstimateTitle") }}
          </h4>
          <span class="text-[11px] text-muted-foreground">
            {{ t("providers.quotaEstimateSubtitle") }}
          </span>
        </div>

        <div class="grid gap-2.5 sm:grid-cols-3">
          <div
            v-for="period in estimateUsagePeriods"
            :key="period.id"
            class="rounded-md border border-border/50 bg-background/40 p-2.5"
            :data-estimate-period="period.id"
          >
            <div class="flex items-baseline justify-between gap-2">
              <span class="text-[11px] font-medium text-muted-foreground">
                {{ period.label }}
              </span>
              <span class="text-data-xs text-foreground">
                {{ estimateCostLabel(period.usage, t) }}
              </span>
            </div>
            <p class="mt-1 text-[11px] text-muted-foreground">
              {{ estimateUsageDetail(period.usage, t) }}
            </p>
            <p
              v-if="period.usage.unpriced_requests > 0"
              class="mt-1 text-[11px] text-status-warning"
            >
              {{ unpricedNote(period.usage) }}
            </p>
          </div>
        </div>

        <div class="flex flex-wrap items-baseline gap-x-6 gap-y-1 text-xs">
          <div>
            <span class="text-muted-foreground">
              {{ t("providers.quotaEstimateBurnRate") }}
            </span>
            <span class="ml-1.5 text-data-xs text-foreground">
              {{
                estimate.burn_rate_usd_per_day !== null
                  ? t("providers.quotaEstimatePerDay", {
                      amount: formatQuotaMoney(estimate.burn_rate_usd_per_day, "USD"),
                    })
                  : "—"
              }}
            </span>
          </div>
          <div>
            <span class="text-muted-foreground">
              {{ t("providers.quotaEstimateProjected30d") }}
            </span>
            <span class="ml-1.5 text-data-xs text-foreground">
              {{ formatQuotaMoney(estimate.projected_30d_usd, "USD") }}
            </span>
          </div>
        </div>

        <div v-if="estimate.windows.length > 0" class="space-y-3 border-t border-border/50 pt-3">
          <div
            v-for="item in estimate.windows"
            :key="item.id"
            class="space-y-1.5"
            :data-estimate-window="item.id"
          >
            <div class="flex flex-wrap items-center justify-between gap-2">
              <div class="flex flex-wrap items-center gap-2">
                <span class="text-xs font-medium text-foreground">
                  {{ windowEstimateLabel(item) }}
                </span>
                <span class="text-[11px] text-muted-foreground" :title="basisTitle(item)">
                  {{ estimateBasisLabel(item.basis, t) }}
                  <span
                    v-if="item.basis === 'model_calibrated' && item.calibration_pairs > 0"
                    class="text-data-xs ml-1"
                  >
                    ({{ item.calibration_pairs }})
                  </span>
                </span>
                <Badge
                  variant="outline"
                  class="px-1.5 py-0 text-[10px] font-normal text-muted-foreground"
                >
                  {{ estimateConfidenceLabel(item.confidence, t) }}
                </Badge>
              </div>
              <div class="flex flex-wrap items-baseline gap-x-3 gap-y-0.5 text-xs">
                <span class="text-muted-foreground">
                  {{ t("providers.quotaEstimateRemainingLabel") }}
                  <span class="ml-1 text-data-xs text-foreground">
                    {{
                      item.estimated_remaining_usd !== null
                        ? formatQuotaMoney(item.estimated_remaining_usd, "USD")
                        : t("providers.quotaEstimateNotEnoughDataShort")
                    }}
                  </span>
                </span>
                <span class="text-muted-foreground">
                  {{ t("providers.quotaEstimateAllowanceLabel") }}
                  <span class="ml-1 text-data-xs text-foreground">
                    {{
                      item.estimated_limit_usd !== null
                        ? formatQuotaMoney(item.estimated_limit_usd, "USD")
                        : "—"
                    }}
                  </span>
                </span>
              </div>
            </div>
            <div
              class="flex flex-wrap items-center justify-between gap-x-3 gap-y-0.5 text-[11px] text-muted-foreground"
            >
              <div class="flex flex-wrap items-center gap-x-3 gap-y-0.5">
                <span>
                  {{ t("providers.quotaEstimateWindowSpendLabel") }}
                  <span class="ml-1 text-data-xs text-foreground">
                    {{ estimateCostLabel(item.usage, t) }}
                  </span>
                  <span class="ml-1.5">({{ estimateUsageDetail(item.usage, t) }})</span>
                </span>
                <span
                  v-if="item.burn_rate_usd_per_day !== null || item.percent_burn_per_day !== null"
                >
                  {{ t("providers.quotaEstimateBurnRate") }}
                  <span
                    v-if="item.burn_rate_usd_per_day !== null"
                    class="ml-1 text-data-xs text-foreground"
                  >
                    {{
                      t("providers.quotaEstimatePerDay", {
                        amount: formatQuotaMoney(item.burn_rate_usd_per_day, "USD"),
                      })
                    }}
                  </span>
                  <span
                    v-if="item.percent_burn_per_day !== null"
                    class="text-data-xs text-foreground"
                    :class="item.burn_rate_usd_per_day !== null ? 'ml-1.5' : 'ml-1'"
                  >
                    {{ formatPercentBurnPerDay(item.percent_burn_per_day, t) }}
                  </span>
                </span>
              </div>
              <span
                class="text-[11px]"
                :class="
                  item.estimated_exhausted_at
                    ? estimateTimingClass(estimateWindowTiming(item))
                    : 'text-muted-foreground'
                "
                :title="item.resets_at ? formatDate(item.resets_at) : undefined"
              >
                {{ estimateWindowTiming(item).text }}
              </span>
            </div>
            <div
              v-if="item.models.length > 0"
              class="overflow-x-auto rounded-md border border-border/40 bg-background/30"
              :aria-label="t('providers.quotaEstimateModelBreakdown')"
            >
              <table class="w-full text-left text-[11px]">
                <thead class="border-b border-border/40 text-[10px] text-muted-foreground">
                  <tr>
                    <th scope="col" class="px-2 py-1 font-medium">
                      {{ t("providers.quotaEstimateModelColumn") }}
                    </th>
                    <th scope="col" class="px-2 py-1 font-medium">
                      {{ t("providers.quotaEstimateModelRateColumn") }}
                    </th>
                    <th scope="col" class="px-2 py-1 text-right font-medium">
                      {{ t("providers.quotaEstimateModelRemainingColumn") }}
                    </th>
                    <th scope="col" class="px-2 py-1 text-right font-medium">
                      {{ t("providers.quotaEstimateModelLimitColumn") }}
                    </th>
                    <th scope="col" class="px-2 py-1 text-right font-medium">
                      {{ t("providers.quotaEstimateWindowSpendLabel") }}
                    </th>
                  </tr>
                </thead>
                <tbody class="divide-y divide-border/30">
                  <tr
                    v-for="(model, mIndex) in item.models"
                    :key="model.model ?? `unattributed-${mIndex}`"
                    :data-estimate-model="model.model ?? undefined"
                  >
                    <td class="max-w-[14rem] truncate px-2 py-1.5 font-mono text-foreground">
                      {{ estimateModelLabel(model.model, t) }}
                    </td>
                    <td class="px-2 py-1.5">
                      <span
                        class="mr-1.5"
                        :class="model.calibrated ? 'text-foreground' : 'text-muted-foreground'"
                        :title="modelRateHint(model)"
                      >
                        {{ estimateModelWeightLabel(model, t) }}
                      </span>
                      <span class="text-muted-foreground">
                        {{ estimateConfidenceLabel(model.confidence, t) }}
                      </span>
                    </td>
                    <td class="text-data-xs px-2 py-1.5 text-right text-foreground">
                      {{
                        model.estimated_remaining_usd !== null
                          ? formatQuotaMoney(model.estimated_remaining_usd, "USD")
                          : "—"
                      }}
                    </td>
                    <td class="text-data-xs px-2 py-1.5 text-right text-foreground">
                      {{
                        model.estimated_limit_usd !== null
                          ? formatQuotaMoney(model.estimated_limit_usd, "USD")
                          : "—"
                      }}
                    </td>
                    <td
                      class="px-2 py-1.5 text-right text-muted-foreground"
                      :title="
                        t('providers.quotaEstimateRequestsShort', {
                          count: model.usage_requests,
                        })
                      "
                    >
                      {{
                        model.usage_cost_usd !== null
                          ? formatQuotaMoney(model.usage_cost_usd, "USD")
                          : t("providers.quotaEstimatePricingUnavailableShort")
                      }}
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
            <p v-if="item.usage.unpriced_requests > 0" class="text-[11px] text-status-warning">
              {{ unpricedNote(item.usage) }}
            </p>
            <p v-if="!item.estimated_exhausted_at" class="text-[11px] text-muted-foreground/80">
              {{ t("providers.quotaEstimateNotEnoughDataHint") }}
            </p>
          </div>
        </div>

        <p class="text-[11px] leading-relaxed text-muted-foreground">
          {{ t("providers.quotaEstimateDisclaimer") }}
        </p>
      </section>
    </template>

    <!-- OpenAI Codex companion management -->
    <ProviderQuotaCompanionSection
      v-if="showCompanionSection"
      :provider="provider"
      @changed="onCompanionChanged"
    />
  </div>
</template>
