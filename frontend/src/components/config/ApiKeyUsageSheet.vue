<script setup lang="ts">
import { AlertTriangle, BarChart3, Gauge, Inbox } from "@lucide/vue";
import { computed, defineAsyncComponent, defineComponent, h, ref, watch } from "vue";
import { useI18n } from "vue-i18n";
import { formatBudgetAmount, useBudgetDisplay } from "@/composables/useBudgetDisplay";
import { useRequestSequence } from "@/composables/useRequestSequence";
import BudgetMeter from "@/components/common/BudgetMeter.vue";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control";
import { Sheet, SheetContent, SheetHeader } from "@/components/ui/sheet";
import { Skeleton } from "@/components/ui/skeleton";
import { apiKeysApi, type ApiKeyRead, type ApiKeyUsageResponse } from "@/services/api/apiKeys";
import { useApiKeyStore } from "@/stores/apiKeys";
import {
  formatCost,
  formatCostWithPrecision,
  formatDate,
  formatDuration,
  formatNumberWithSuffix,
  formatPercentage,
} from "@/utils/format";

interface Props {
  apiKey: ApiKeyRead | null;
}

const props = defineProps<Props>();
const open = defineModel<boolean>("open", { default: false });

const { t, locale } = useI18n();
const apiKeyStore = useApiKeyStore();

// The trend chart pulls chart.js into the bundle; loading it only when the
// sheet renders a chart keeps it out of the API keys page's first load. The
// skeleton matches the chart panel height so the sheet does not jump while
// the chunk loads on first open.
const UsageTrendsChart = defineAsyncComponent({
  loader: () => import("@/components/usage/UsageTrendsChart.vue"),
  loadingComponent: defineComponent({
    name: "UsageTrendsChartSkeleton",
    render: () => h(Skeleton, { class: "h-72 md:h-85 rounded-lg" }),
  }),
});

const loading = ref(false);
const usage = ref<ApiKeyUsageResponse | null>(null);
const loadError = ref(false);
const rangeDays = ref(30);
const rangeOptions = [7, 30, 90] as const;

// Rapid range-preset switches overlap; only the latest response may commit.
const usageRequests = useRequestSequence();
// The key whose numbers are on screen. A different key is a different dataset:
// its predecessor's totals must never sit under the new key's name while the
// response is in flight.
let loadedKeyName: string | null = null;

const loadUsage = async () => {
  if (!props.apiKey) return;
  if (props.apiKey.name !== loadedKeyName) {
    usage.value = null;
    loadedKeyName = props.apiKey.name;
  }
  const requestId = usageRequests.begin();
  loading.value = true;
  loadError.value = false;
  try {
    const end = new Date();
    const start = new Date(end.getTime() - rangeDays.value * 24 * 60 * 60 * 1000);
    const result = await apiKeysApi.getKeyUsage(props.apiKey.name, {
      start_date: start.toISOString(),
      end_date: end.toISOString(),
    });
    if (!usageRequests.isLatest(requestId)) return;
    usage.value = result;
  } catch (e) {
    if (!usageRequests.isLatest(requestId)) return;
    loadError.value = true;
    console.error("Failed to load API key usage:", e);
  } finally {
    if (usageRequests.isLatest(requestId)) loading.value = false;
  }
};

watch(
  [open, rangeDays, () => props.apiKey?.name],
  ([isOpen]) => {
    if (isOpen) loadUsage();
  },
  { immediate: true }
);

const summary = computed(() => usage.value?.summary ?? null);
const hasData = computed(() => (summary.value?.total_requests ?? 0) > 0);
const cancelledRequests = computed(() => summary.value?.cancelled_requests ?? 0);
// Only the very first load shows skeletons; a range change keeps the previous
// numbers on screen (dimmed) so the layout does not jump.
const showSkeleton = computed(() => loading.value && !usage.value);

const statCards = computed(() => {
  const cards = [
    {
      key: "spend",
      label: t("apiKeys.totalSpend"),
      value: formatCost(summary.value?.total_cost),
      // The short form reads at a glance; the exact figure is one hover away.
      title:
        summary.value?.total_cost != null
          ? formatCostWithPrecision(summary.value.total_cost, 6)
          : undefined,
    },
    {
      key: "requests",
      label: t("apiKeys.requests"),
      value: formatNumberWithSuffix(summary.value?.total_requests ?? 0),
    },
    {
      key: "input",
      label: t("apiKeys.inputTokens"),
      value: formatNumberWithSuffix(summary.value?.total_input_tokens ?? 0),
    },
    {
      key: "output",
      label: t("apiKeys.outputTokens"),
      value: formatNumberWithSuffix(summary.value?.total_output_tokens ?? 0),
    },
    {
      key: "success",
      label: t("apiKeys.successRate"),
      value:
        summary.value && summary.value.total_requests > 0
          ? summary.value.success_rate !== null
            ? formatPercentage(summary.value.success_rate)
            : t("apiKeys.notAvailable")
          : "—",
    },
    {
      key: "latency",
      label: t("apiKeys.avgLatency"),
      value:
        summary.value && summary.value.total_requests > 0
          ? formatDuration(summary.value.avg_response_time_ms)
          : "—",
    },
  ];
  if (cancelledRequests.value > 0) {
    cards.push({
      key: "cancelled",
      label: t("apiKeys.cancelled"),
      value: formatNumberWithSuffix(cancelledRequests.value),
      title: undefined,
    });
  }
  return cards;
});

// --- Budget window ----------------------------------------------------------
// The enforced budget is the spend inside the current UTC window (tracked by
// the spend summary), NOT the selected chart range — keep the two separate so
// the bar always reads as the number the backend rejects requests on.

const spend = computed(() =>
  props.apiKey ? apiKeyStore.spendByKey[props.apiKey.name] : undefined
);

const { hasBudget, budgetSpend, budgetRatio, budgetPeriodLabel, barClass } = useBudgetDisplay(
  {
    budgetUsd: computed(() => props.apiKey?.budget_usd ?? null),
    budgetPeriod: computed(() => props.apiKey?.budget_period ?? spend.value?.budget_period ?? null),
    budgetResetDay: computed(
      () => props.apiKey?.budget_reset_day ?? spend.value?.budget_reset_day ?? null
    ),
    periodSpendUsd: computed(() => spend.value?.period_spend_usd ?? null),
    fallbackSpendUsd: computed(() => summary.value?.total_cost ?? null),
  },
  t
);

// Authoritative window spend when the summary is available; otherwise fall
// back to the selected-range spend (flagged with a note below the bar).
const usingRangeFallback = computed(
  () => hasBudget.value && (spend.value?.period_spend_usd ?? null) === null
);

// The note under the budget bar: window start for periodic budgets, reset
// point for lifetime budgets (a lifetime window opens at the epoch until the
// first manual reset, so only mention the date once it is meaningful).
const isLifetimeBudget = computed(
  () => hasBudget.value && !(props.apiKey?.budget_period ?? spend.value?.budget_period)
);

const windowNote = computed(() => {
  if (usingRangeFallback.value) return t("apiKeys.budgetRangeNote");
  const start = spend.value?.period_start;
  if (isLifetimeBudget.value) {
    return start && new Date(start).getTime() > 0
      ? t("apiKeys.budgetLifetimeNoteReset", { date: formatDate(start) })
      : t("apiKeys.budgetLifetimeNote");
  }
  return t("apiKeys.budgetWindowNote", { date: start ? formatDate(start) : "—" });
});

// --- By-model breakdown -----------------------------------------------------

const modelRows = computed(() => {
  const rows = usage.value?.by_model ?? [];
  const totalCost = rows.reduce((acc, row) => acc + row.cost, 0);
  return rows.map((row) => ({
    ...row,
    share: totalCost > 0 ? (row.cost / totalCost) * 100 : 0,
  }));
});
</script>

<template>
  <Sheet v-model:open="open">
    <SheetContent side="right" size="xl">
      <SheetHeader
        :icon="BarChart3"
        :title="t('apiKeys.usageTitle')"
        :description="apiKey?.name ?? ''"
      />

      <div class="flex-1 overflow-y-auto px-4 sm:px-6 py-4 space-y-5">
        <!-- Range selector (matches dashboard preset controls) -->
        <SegmentedControl fill :aria-label="t('apiKeys.usageTitle')">
          <SegmentedControlItem
            v-for="days in rangeOptions"
            :key="days"
            :active="rangeDays === days"
            class="text-xs"
            @click="rangeDays = days"
          >
            {{ t("apiKeys.lastNDays", { n: days }) }}
          </SegmentedControlItem>
        </SegmentedControl>

        <!-- First-load skeleton -->
        <div v-if="showSkeleton" class="space-y-4" aria-busy="true">
          <!-- Mirrors the summary panel's row geometry so the first paint does
               not jump from a six-card grid into a labelled row group. -->
          <div class="rounded-lg border border-border/60 bg-muted/30 divide-y divide-border/40">
            <div
              v-for="i in 6"
              :key="i"
              class="flex items-baseline justify-between gap-3 px-3 py-1.5"
            >
              <Skeleton class="h-2.5 w-24 rounded" />
              <Skeleton class="h-3 w-16 rounded" />
            </div>
          </div>
          <!-- Bare chart: header row over the plot, with no card shell. -->
          <div class="space-y-3">
            <div class="flex items-center justify-between gap-3 border-b border-border/55 pb-3">
              <Skeleton class="h-3 w-32 rounded" />
              <Skeleton class="h-7 w-44 rounded-md" />
            </div>
            <Skeleton class="h-72 md:h-85 rounded-xl" />
          </div>
        </div>

        <!-- Load failure: explicit error with a retry path (never a silent
             blank body). Stale data from a previous range stays visible. -->
        <div
          v-else-if="loadError && !usage"
          class="flex flex-col items-center justify-center gap-3 rounded-lg border border-dashed border-border/60 py-14 text-center"
        >
          <AlertTriangle class="w-6 h-6 text-status-warning" aria-hidden="true" />
          <p class="text-sm text-muted-foreground">{{ t("apiKeys.usageLoadError") }}</p>
          <Button variant="outline" size="sm" class="text-xs" @click="loadUsage">
            {{ t("common.retry") }}
          </Button>
        </div>

        <template v-else-if="usage">
          <div
            class="space-y-5 transition-opacity duration-150"
            :class="{ 'opacity-50 pointer-events-none': loading }"
            :aria-busy="loading"
          >
            <!-- Summary: one panel of labelled rows. Six identical cards in a
                 grid is the template this console deliberately does not use,
                 and it spent a card's worth of chrome on one number; the rows
                 below (budget window, rate limit) already read this way. -->
            <div class="rounded-lg border border-border/60 bg-muted/30 divide-y divide-border/40">
              <div
                v-for="card in statCards"
                :key="card.key"
                class="flex items-baseline justify-between gap-3 px-3 py-1.5"
              >
                <span class="text-[11px] uppercase tracking-wide text-muted-foreground">
                  {{ card.label }}
                </span>
                <span class="text-data shrink-0 font-semibold" :title="card.title">
                  {{ card.value }}
                </span>
              </div>
            </div>

            <!-- Budget window indicator -->
            <div
              v-if="hasBudget && apiKey"
              class="rounded-lg border border-border/60 bg-muted/30 px-3 py-2.5 space-y-1.5"
            >
              <div class="flex items-center justify-between gap-2 text-xs">
                <span class="flex items-center gap-1.5 text-muted-foreground">
                  <Gauge class="w-3.5 h-3.5" aria-hidden="true" />
                  {{ t("apiKeys.budgetWindow") }}
                  <Badge
                    v-if="budgetPeriodLabel"
                    variant="secondary"
                    class="font-normal text-[11px] px-1.5 py-0"
                  >
                    {{ budgetPeriodLabel }}
                  </Badge>
                </span>
                <span class="text-data">
                  {{ formatBudgetAmount(budgetSpend, locale) }} /
                  {{ formatBudgetAmount(apiKey.budget_usd, locale) }}
                </span>
              </div>
              <BudgetMeter
                :ratio="budgetRatio"
                :label="t('apiKeys.budgetWindow')"
                :bar-class="barClass"
              />
              <p class="text-[11px] text-muted-foreground">
                {{ windowNote }}
              </p>
            </div>

            <!-- Per-key rate limit indicator -->
            <div
              v-if="apiKey?.rate_limit_rpm != null"
              class="rounded-lg border border-border/60 bg-muted/30 px-3 py-2.5 flex items-center justify-between gap-2 text-xs"
            >
              <span class="flex items-center gap-1.5 text-muted-foreground">
                <Gauge class="w-3.5 h-3.5" aria-hidden="true" />
                {{ t("apiKeys.rateLimit") }}
              </span>
              <span class="text-data">
                <span class="font-mono tabular-nums">{{ apiKey.rate_limit_rpm }}</span>
                <span class="ml-1 font-sans">{{ t("apiKeys.rateLimitUnit") }}</span>
              </span>
            </div>

            <!-- Empty state -->
            <div
              v-if="!hasData"
              class="flex flex-col items-center justify-center gap-2 rounded-lg border border-dashed border-border/60 py-14 text-center"
            >
              <Inbox class="w-6 h-6 text-muted-foreground/60" aria-hidden="true" />
              <p class="text-sm text-muted-foreground">{{ t("apiKeys.noUsageData") }}</p>
              <p class="text-xs text-muted-foreground">{{ t("apiKeys.noUsageDataHint") }}</p>
            </div>

            <template v-else>
              <!-- Daily trend chart. Bare drops the chart's own card chrome:
                   the sheet is already the surface, and nesting one card in
                   another doubled the border. -->
              <UsageTrendsChart :daily-usage="usage.daily_usage" bare />

              <!-- By-model breakdown -->
              <div v-if="modelRows.length > 0" class="space-y-2">
                <h3 class="text-sm font-medium">{{ t("apiKeys.byModel") }}</h3>
                <div class="rounded-lg border border-border/60 divide-y divide-border/60">
                  <div
                    v-for="row in modelRows"
                    :key="`${row.model}/${row.provider}`"
                    class="flex items-center justify-between gap-3 px-3 py-2 text-sm"
                  >
                    <div class="min-w-0 flex items-center gap-2">
                      <span class="font-mono text-xs truncate">{{ row.model }}</span>
                      <Badge variant="outline" class="font-normal text-[11px] shrink-0">
                        {{ row.provider }}
                      </Badge>
                    </div>
                    <div class="flex items-center gap-3 sm:gap-4 shrink-0 text-data text-xs">
                      <span class="text-muted-foreground hidden sm:inline">
                        {{ formatNumberWithSuffix(row.requests) }} {{ t("apiKeys.requestsShort") }}
                      </span>
                      <span class="text-muted-foreground tabular-nums w-12 text-right">
                        {{ formatPercentage(row.share) }}
                      </span>
                      <span class="tabular-nums w-16 text-right">{{ formatCost(row.cost) }}</span>
                    </div>
                  </div>
                </div>
              </div>
            </template>
          </div>
        </template>
      </div>
    </SheetContent>
  </Sheet>
</template>
