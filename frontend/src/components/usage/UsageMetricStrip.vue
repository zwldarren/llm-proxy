<script setup lang="ts">
import { CheckCircle2, Clock, Cpu, DollarSign, Package, Activity, Zap } from "@lucide/vue";
import { computed } from "vue";
import { useI18n } from "vue-i18n";
import { RouterLink } from "vue-router";
import {
  ABSENT_METRIC,
  formatCost,
  formatCostWithPrecision,
  formatDuration,
  formatNumberWithSuffix,
  formatPercentage,
  rowCacheHitTokens,
} from "@/utils/format";
import FlightCard from "@/components/common/FlightCard.vue";
import ValueSwap from "@/components/common/ValueSwap.vue";
import type { UsageByProvider, UsageSummary } from "@/types/schemas";

const props = defineProps<{
  summary: UsageSummary;
  byProvider: UsageByProvider[];
  startDate?: string;
  endDate?: string;
  model?: string | null;
}>();
const { t } = useI18n();

const totalTokens = computed(
  () => props.summary.total_input_tokens + props.summary.total_output_tokens
);

const avgCostPerRequest = computed(() => {
  if (props.summary.total_requests === 0) return "$0.00";
  return formatCostWithPrecision(props.summary.total_cost / props.summary.total_requests, 4);
});

const avgTokensPerRequest = computed(() => {
  if (props.summary.total_requests === 0) return 0;
  return totalTokens.value / props.summary.total_requests;
});

// Token split
const inputPercentage = computed(() =>
  totalTokens.value === 0 ? 0 : (props.summary.total_input_tokens / totalTokens.value) * 100
);
const outputPercentage = computed(() =>
  totalTokens.value === 0 ? 0 : (props.summary.total_output_tokens / totalTokens.value) * 100
);

const isCacheReporter = (p: UsageByProvider) =>
  p.cache_read_tokens > 0 || p.cached_prompt_tokens > 0 || p.cache_creation_tokens > 0;

const cacheReporters = computed(() => {
  const byProvider = props.byProvider ?? [];
  const names = new Set(byProvider.filter(isCacheReporter).map((p) => p.provider));
  return byProvider.filter((p) => names.has(p.provider));
});

const totalCacheHitTokens = computed(() =>
  cacheReporters.value.reduce((sum, p) => sum + rowCacheHitTokens(p), 0)
);
const cacheEligibleInputTokens = computed(() =>
  cacheReporters.value.reduce((sum, p) => sum + p.input_tokens, 0)
);
const cacheHitRate = computed(() => {
  if (cacheEligibleInputTokens.value === 0) return 0;
  // Corrupted rows can still push a cached share past 100%; never overstate it.
  return Math.min(100, (totalCacheHitTokens.value / cacheEligibleInputTokens.value) * 100);
});

// Success tier → semantic status tokens. Color is never the sole signal:
// the percentage, the tier label and the meter carry the same tier.
// A range with no requests, or only cancelled (499) ones, has no success rate
// to judge, so it gets a neutral tier instead of the "0% ⇒ critical" reading.
type SuccessTier = "success" | "warning" | "error" | "noTraffic" | "cancelledOnly";

const hasTraffic = computed(() => props.summary.total_requests > 0);
const hasRate = computed(() => hasTraffic.value && props.summary.success_rate !== null);
const cancelledRequests = computed(() => props.summary.cancelled_requests ?? 0);
const hasErrors = computed(() => hasRate.value && (props.summary.success_rate ?? 100) < 100);

const successActionLabel = computed(() =>
  hasErrors.value ? t("home.viewErrors") : t("home.viewRequests")
);
const successActionAriaLabel = computed(() => {
  const rate = props.summary.success_rate;
  if (rate === null) return "";
  return hasErrors.value
    ? t("home.viewErrorsForRate", { rate: formatPercentage(rate) })
    : t("home.viewRequestsForRate", { rate: formatPercentage(rate) });
});

const successLinkTo = computed(() => {
  const query: Record<string, string> = { tab: "proxy" };
  if (hasErrors.value) {
    query.status_code_from = "400";
    query.status_code_to = "599";
  }
  if (props.startDate) query.start_date = props.startDate;
  if (props.endDate) query.end_date = props.endDate;
  if (props.model) query.model = props.model;
  return { path: "/logs", query };
});

const successTier = computed<SuccessTier>(() => {
  if (!hasTraffic.value) return "noTraffic";
  const r = props.summary.success_rate;
  if (r === null) return "cancelledOnly";
  if (r >= 99) return "success";
  if (r >= 95) return "warning";
  return "error";
});

const tierStyles: Record<
  SuccessTier,
  {
    text: string;
    meter: string;
    badge: string;
    label: string;
  }
> = {
  success: {
    text: "text-status-success",
    meter: "bg-status-success",
    badge: "bg-status-success/15 text-status-success border-status-success/30",
    label: "home.statusOptimal",
  },
  warning: {
    text: "text-status-warning",
    meter: "bg-status-warning",
    badge: "bg-status-warning/15 text-status-warning border-status-warning/30",
    label: "home.statusDegraded",
  },
  error: {
    text: "text-status-error",
    meter: "bg-status-error",
    badge: "bg-status-error/15 text-status-error border-status-error/30",
    label: "home.statusCritical",
  },
  noTraffic: {
    text: "text-status-unknown",
    meter: "bg-status-unknown",
    badge: "bg-status-unknown/15 text-status-unknown border-status-unknown/30",
    label: "home.statusNoTraffic",
  },
  cancelledOnly: {
    text: "text-status-unknown",
    meter: "bg-status-unknown",
    badge: "bg-status-unknown/15 text-status-unknown border-status-unknown/30",
    label: "home.statusCancelledOnly",
  },
};

const tier = computed(() => tierStyles[successTier.value]);
</script>

<template>
  <section
    class="@container flex flex-col gap-3 px-4 sm:px-6 pt-5"
    :aria-label="t('home.usageTitle')"
  >
    <!-- Tier 1: Primary Flight-Plate Bento KPI Cards -->
    <div class="grid grid-cols-1 @[24rem]:grid-cols-2 @[54rem]:grid-cols-4 gap-3.5">
      <!-- Requests -->
      <div class="flight-card p-4 transition-colors hover:border-border">
        <div class="flex items-center justify-between gap-2">
          <span class="text-xs font-medium text-muted-foreground">
            {{ t("home.totalRequests") }}
          </span>
          <span
            class="flex size-7 shrink-0 items-center justify-center rounded-lg bg-muted/50 text-muted-foreground"
            aria-hidden="true"
          >
            <Package class="size-3.5" />
          </span>
        </div>
        <div class="text-metric-hero text-foreground mt-2.5">
          <ValueSwap :value="formatNumberWithSuffix(summary.total_requests)" />
        </div>
        <div class="text-xs text-muted-foreground mt-2.5 font-mono tabular-nums">
          {{ t("home.avgAbbr") }}:
          <span class="text-foreground/85">{{
            hasTraffic ? formatNumberWithSuffix(Math.round(avgTokensPerRequest)) : ABSENT_METRIC
          }}</span>
          <template v-if="hasTraffic">
            <span class="ml-1">{{ t("home.tokensPerRequestSuffix") }}</span>
          </template>
        </div>
      </div>

      <!-- Cost -->
      <div class="flight-card p-4 transition-colors hover:border-border">
        <div class="flex items-center justify-between gap-2">
          <span class="text-xs font-medium text-muted-foreground">
            {{ t("home.totalCost") }}
          </span>
          <span
            class="flex size-7 shrink-0 items-center justify-center rounded-lg bg-muted/50 text-muted-foreground"
            aria-hidden="true"
          >
            <DollarSign class="size-3.5" />
          </span>
        </div>
        <div class="text-metric-hero text-foreground mt-2.5">
          <ValueSwap :value="formatCostWithPrecision(summary.total_cost, 2)" />
        </div>
        <div class="text-xs text-muted-foreground mt-2.5 font-mono tabular-nums">
          {{ t("home.avgAbbr") }}:
          <span class="text-foreground/85">{{
            hasTraffic ? avgCostPerRequest : ABSENT_METRIC
          }}</span>
          <template v-if="hasTraffic">{{ t("home.perRequestSuffix") }}</template>
        </div>
      </div>

      <!-- Tokens -->
      <div class="flight-card p-4 transition-colors hover:border-border">
        <div class="flex items-center justify-between gap-2">
          <span class="text-xs font-medium text-muted-foreground">
            {{ t("home.totalTokens") }}
          </span>
          <span
            class="flex size-7 shrink-0 items-center justify-center rounded-lg bg-muted/50 text-muted-foreground"
            aria-hidden="true"
          >
            <Activity class="size-3.5" />
          </span>
        </div>
        <div class="text-metric-hero text-foreground mt-2.5">
          <ValueSwap :value="formatNumberWithSuffix(totalTokens)" />
        </div>
        <div class="text-xs text-muted-foreground mt-2.5 font-mono tabular-nums truncate">
          {{ t("home.inAbbr") }}:
          <span class="text-foreground/85">{{
            formatNumberWithSuffix(summary.total_input_tokens)
          }}</span>
          · {{ t("home.outAbbr") }}:
          <span class="text-foreground/85">{{
            formatNumberWithSuffix(summary.total_output_tokens)
          }}</span>
        </div>
      </div>

      <!-- Success Rate (clickable card into Proxy Logs — filtered to errors when degraded/critical) -->
      <component
        :is="hasRate ? RouterLink : 'div'"
        :to="hasRate ? successLinkTo : undefined"
        class="flight-card block p-4 transition-colors"
        :class="
          hasRate
            ? 'hover:border-border hover:bg-card focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50'
            : ''
        "
        :aria-label="hasRate ? successActionAriaLabel : undefined"
        :title="hasRate ? successActionLabel : undefined"
      >
        <div class="flex items-center justify-between gap-2">
          <div class="flex items-center gap-1.5 text-xs text-muted-foreground font-medium">
            <CheckCircle2 class="size-3.5" :class="hasRate ? tier.text : 'text-status-unknown'" />
            {{ t("home.successRate") }}
          </div>
          <span
            class="text-[11px] px-2 py-0.5 rounded-full border font-medium leading-tight"
            :class="tier.badge"
          >
            {{ t(tier.label) }}
          </span>
        </div>
        <div class="mt-2.5 flex items-baseline justify-between gap-2">
          <span class="text-metric-hero" :class="tier.text">
            <ValueSwap
              :value="
                hasRate
                  ? formatPercentage(summary.success_rate ?? 0)
                  : hasTraffic
                    ? t('home.notAvailable')
                    : ABSENT_METRIC
              "
            />
          </span>
          <span v-if="hasRate" class="text-xs text-muted-foreground font-medium">
            {{ successActionLabel }} →
          </span>
        </div>
        <div
          aria-hidden="true"
          class="relative h-1.5 w-full bg-muted rounded-full overflow-hidden mt-3"
        >
          <div
            class="h-full w-full origin-left rounded-full transition-transform duration-500"
            :class="tier.meter"
            :style="{
              transform: `scaleX(${hasRate ? (summary.success_rate ?? 0) / 100 : 0})`,
            }"
          />
        </div>
        <div v-if="!hasTraffic" class="mt-2 text-xs text-muted-foreground">
          {{ t("home.noTrafficInRange") }}
        </div>
        <div v-else-if="!hasRate" class="mt-2 text-xs text-muted-foreground">
          {{ t("home.allCancelled", { count: cancelledRequests }) }}
        </div>
        <div v-else-if="cancelledRequests > 0" class="mt-2 text-xs text-muted-foreground">
          {{ t("home.cancelledExcluded", { count: cancelledRequests }) }}
        </div>
      </component>
    </div>

    <!-- Tier 2: Compact Secondary Instrument Rail -->
    <FlightCard
      as="div"
      variant="rail"
      class="grid grid-cols-1 @[26rem]:grid-cols-2 @[64rem]:grid-cols-4 divide-y @[26rem]:divide-y-0 @[26rem]:divide-x divide-border/55"
    >
      <!-- Latency -->
      <div class="px-4 py-3">
        <div class="flex items-center gap-1.5 text-xs text-muted-foreground font-medium">
          <Clock class="size-3.5 text-muted-foreground" />
          {{ t("logs.latency") }}
        </div>
        <div class="flex items-baseline justify-between gap-2 mt-1.5">
          <span class="font-mono text-base font-semibold text-foreground tabular-nums">
            <ValueSwap :value="formatDuration(summary.avg_response_time_ms)" />
          </span>
          <span
            class="text-xs font-mono text-muted-foreground tabular-nums"
            :title="t('home.ttftHint')"
          >
            TTFT {{ formatDuration(summary.avg_ttft_ms) }}
          </span>
        </div>
      </div>

      <!-- Throughput (tps) -->
      <div class="px-4 py-3">
        <div class="flex items-center gap-1.5 text-xs text-muted-foreground font-medium">
          <Cpu class="size-3.5 text-muted-foreground" />
          {{ t("home.avgThroughput") }}
        </div>
        <div class="flex items-baseline justify-between gap-2 mt-1.5">
          <span class="font-mono text-base font-semibold text-foreground tabular-nums">
            <ValueSwap :value="summary.avg_tokens_per_second.toFixed(1)" />
            <span class="text-xs font-normal text-muted-foreground ml-1">{{
              t("home.tokensPerSecondSuffix")
            }}</span>
          </span>
        </div>
      </div>

      <!-- Token distribution -->
      <div class="px-4 py-3">
        <div class="flex items-center justify-between gap-2 text-xs">
          <span
            class="flex items-center gap-1.5 text-muted-foreground font-medium"
            :title="t('home.splitRatioHint')"
          >
            <Activity class="size-3.5 text-muted-foreground" />
            {{ t("home.tokenDistribution") }}
          </span>
          <span class="font-mono text-xs text-muted-foreground tabular-nums">
            <span class="text-foreground font-semibold">{{ inputPercentage.toFixed(0) }}%</span>
            {{ t("home.inAbbr") }} /
            <span class="text-foreground font-semibold">{{ outputPercentage.toFixed(0) }}%</span>
            {{ t("home.outAbbr") }}
          </span>
        </div>
        <div
          aria-hidden="true"
          class="h-1.5 w-full rounded-full bg-muted overflow-hidden flex mt-2.5"
        >
          <div
            class="h-full bg-primary transition-all duration-500"
            :style="{ width: `${inputPercentage}%` }"
          />
          <div
            class="h-full bg-action-teal transition-all duration-500"
            :style="{ width: `${outputPercentage}%` }"
          />
        </div>
      </div>

      <!-- Cache efficiency -->
      <div class="px-4 py-3">
        <div class="flex items-center justify-between gap-2 text-xs">
          <span
            class="flex items-center gap-1.5 text-muted-foreground font-medium"
            :title="t('home.cacheRateHint')"
          >
            <Zap class="size-3.5 text-muted-foreground" />
            {{ t("home.cacheEfficiency") }}
          </span>
          <span
            class="font-mono text-xs font-semibold tabular-nums"
            :class="cacheHitRate > 0 ? 'text-status-success' : 'text-muted-foreground'"
            >{{ cacheHitRate.toFixed(1) }}%</span
          >
        </div>
        <div
          aria-hidden="true"
          class="h-1.5 w-full rounded-full bg-muted overflow-hidden flex mt-2"
        >
          <div
            class="h-full bg-status-success transition-all duration-500"
            :style="{ width: `${cacheHitRate}%` }"
          />
        </div>
        <div
          class="flex items-center justify-between text-xs text-muted-foreground mt-1.5 font-mono tabular-nums"
        >
          <span class="whitespace-nowrap"
            >{{ t("home.cacheHitsShort") }} {{ formatNumberWithSuffix(totalCacheHitTokens) }}</span
          >
          <span class="whitespace-nowrap"
            >{{ t("home.estimatedSavingsShort") }}
            <span
              class="font-semibold"
              :class="summary.cache_savings_usd > 0 ? 'text-status-success' : 'text-foreground'"
              >{{ formatCost(summary.cache_savings_usd) }}</span
            ></span
          >
        </div>
      </div>
    </FlightCard>
  </section>
</template>
