<script setup lang="ts">
import { BarChart3 } from "@lucide/vue";
import { computed } from "vue";
import { useI18n } from "vue-i18n";
import { Bar } from "vue-chartjs";
import type { TooltipItem } from "chart.js";
import { Button } from "@/components/ui/button";
import FlightCard from "@/components/common/FlightCard.vue";
import PanelHeader from "@/components/common/PanelHeader.vue";
import { baseBarChartOptions, cssColor, useChartTheme } from "@/composables/useChartTheme";
import {
  formatChartDate,
  formatFullDate,
  formatNumberWithSuffix,
  formatTokens,
  parseBucketDate,
  rowCacheHitTokens,
} from "@/utils/format";
import { formatBucketHour } from "@/utils/usageTime";
import ChartDataTable, { type ChartDataTableRow } from "./ChartDataTable.vue";
import type { HourlyUsageBucket } from "@/types/schemas";
import { registerBarChart } from "@/lib/charts";

registerBarChart();

/** Bucket width — drives the axis labels and the tooltip range header. */
type Granularity = "hour" | "day";

interface Props {
  buckets: HourlyUsageBucket[];
  granularity: Granularity;
  loadError?: boolean;
}

const props = withDefaults(defineProps<Props>(), { loadError: false });
const emit = defineEmits<{ retry: [] }>();
const { t, locale } = useI18n();
const { themeColors } = useChartTheme();

const isHourly = computed(() => props.granularity === "hour");

/** Exact UTC instant when the backend supplies one, else local wall time. */
const bucketDate = (b: Pick<HourlyUsageBucket, "bucket" | "bucket_start">): Date =>
  b.bucket_start ? new Date(b.bucket_start) : parseBucketDate(b.bucket);

const localDay = (d: Date): number =>
  d.getFullYear() * 10000 + (d.getMonth() + 1) * 100 + d.getDate();

const spansMultipleDays = computed(() => {
  if (!isHourly.value || props.buckets.length < 2) return false;
  const first = bucketDate(props.buckets[0]!);
  const last = bucketDate(props.buckets[props.buckets.length - 1]!);
  return localDay(first) !== localDay(last);
});

const showHourDate = computed(() => spansMultipleDays.value || props.buckets.length > 24);

const pad2 = (n: number): string => String(n).padStart(2, "0");
const hourMinute = (d: Date): string => `${pad2(d.getHours())}:${pad2(d.getMinutes())}`;

interface BreakdownRow {
  key: string;
  bucket: string;
  bucketStart?: string;
  source: HourlyUsageBucket;
  cacheHit: number;
  cacheWrite: number;
  otherInput: number;
  output: number;
  total: number;
}

const rows = computed<BreakdownRow[]>(() =>
  (props.buckets ?? []).map((b) => {
    const cacheHit = rowCacheHitTokens(b);
    const cacheWrite = Math.max(b.cache_creation_tokens, 0);
    const otherInput = Math.max(b.input_tokens - cacheHit - cacheWrite, 0);
    const output = Math.max(b.output_tokens, 0);
    return {
      key: b.bucket_start ?? b.bucket,
      bucket: b.bucket,
      bucketStart: b.bucket_start,
      source: b,
      cacheHit,
      cacheWrite,
      otherInput,
      output,
      total: cacheHit + cacheWrite + otherInput + output,
    };
  })
);

const totalTokens = computed(() => rows.value.reduce((sum, r) => sum + r.total, 0));
const totalCacheHit = computed(() => rows.value.reduce((sum, r) => sum + r.cacheHit, 0));
const totalInput = computed(() =>
  rows.value.reduce((sum, r) => sum + r.cacheHit + r.cacheWrite + r.otherInput, 0)
);
const windowCacheShare = computed(() =>
  totalInput.value > 0 ? Math.min(100, (totalCacheHit.value / totalInput.value) * 100) : null
);

/** Whether the range carries any token usage at all. */
const hasData = computed(() => totalTokens.value > 0);

/** Short axis label: local "20:00" (date-qualified when spanning days) or "Mar 1". */
const axisLabel = (row: BreakdownRow): string => {
  if (isHourly.value) {
    return formatBucketHour(row.bucketStart ?? row.bucket, showHourDate.value, locale.value);
  }
  return formatChartDate(row.bucket);
};

/** Half-open local range "13:00–14:00" (date-prefixed across days) or full date. */
const rangeLabel = (row: BreakdownRow): string => {
  if (isHourly.value) {
    const start = bucketDate(row.source);
    const end = new Date(start.getTime() + 3_600_000);
    const timeRange = `${hourMinute(start)}–${hourMinute(end)}`;
    if (showHourDate.value) {
      return `${start.toLocaleDateString(locale.value, { month: "short", day: "numeric" })} ${timeRange}`;
    }
    return timeRange;
  }
  return formatFullDate(row.bucket);
};

const nonWrappingLegend = () => {};

// Cache read, cache write, uncached input and output are four distinct billing
// components; canonical input_tokens already includes both cache components.
const chartData = computed(() => {
  void themeColors.value;
  return {
    labels: rows.value.map((r) => axisLabel(r)),
    datasets: [
      {
        label: t("home.inputCached"),
        data: rows.value.map((r) => r.cacheHit),
        backgroundColor: themeColors.value.actionBlue,
        borderRadius: 2,
        barPercentage: 0.72,
        categoryPercentage: 0.82,
      },
      {
        label: t("home.inputCacheWrite"),
        data: rows.value.map((r) => r.cacheWrite),
        backgroundColor: cssColor("--action-teal"),
        borderRadius: 2,
        barPercentage: 0.72,
        categoryPercentage: 0.82,
      },
      {
        label: t("home.inputUncached"),
        data: rows.value.map((r) => r.otherInput),
        backgroundColor: themeColors.value.actionViolet,
        borderRadius: 2,
        barPercentage: 0.72,
        categoryPercentage: 0.82,
      },
      {
        label: t("home.outputTokensShort"),
        data: rows.value.map((r) => r.output),
        backgroundColor: themeColors.value.actionAmber,
        borderRadius: { topLeft: 3, topRight: 3, bottomLeft: 0, bottomRight: 0 },
        barPercentage: 0.72,
        categoryPercentage: 0.82,
      },
    ],
  };
});

const chartOptions = computed(() => {
  const base = baseBarChartOptions(themeColors.value, {
    interactionMode: "index",
    xMaxTicksLimit: isHourly.value ? 8 : 10,
    yPrecision: 0,
    yTickLabel: formatNumberWithSuffix,
    tooltip: {
      // Header mirrors the reference design: bucket range + bucket total.
      title: (items: TooltipItem<"bar">[]) => {
        const first = items[0];
        if (!first) return "";
        const row = rows.value[first.dataIndex];
        if (!row) return "";
        return `${rangeLabel(row)}    ${formatNumberWithSuffix(row.total)}`;
      },
      label: (context: TooltipItem<"bar">) => {
        const value = context.raw as number;
        const label = context.dataset?.label ?? "";
        return ` ${label}: ${formatTokens(value)}`;
      },
    },
  });
  // Canvas totals and a11y table always include every series; hiding one via
  // the legend would desynchronize the bars from both.
  return {
    ...base,
    plugins: {
      ...base.plugins,
      legend: { ...base.plugins.legend, onClick: nonWrappingLegend },
    },
  };
});

const chartAriaLabel = computed(() => t("home.tokenBreakdownAria"));
const breakdownColumns = computed(() => [
  t("home.inputCached"),
  t("home.inputCacheWrite"),
  t("home.inputUncached"),
  t("home.outputTokensShort"),
]);

/** Non-visual twin of the stacked bars, with the same number formatting. */
const chartA11yRows = computed<ChartDataTableRow[]>(() =>
  rows.value.map((row) => ({
    key: row.key,
    label: rangeLabel(row),
    values: [
      formatTokens(row.cacheHit),
      formatTokens(row.cacheWrite),
      formatTokens(row.otherInput),
      formatTokens(row.output),
    ],
  }))
);
</script>

<template>
  <FlightCard class="flex flex-col overflow-hidden">
    <PanelHeader
      :icon="BarChart3"
      icon-class="text-muted-foreground"
      :title="t('home.tokenBreakdownTitle')"
      class="h-14 min-h-14 py-2"
    >
      <template #title>
        <span
          class="font-mono text-xs font-normal text-muted-foreground tabular-nums"
          :title="formatTokens(totalTokens)"
        >
          {{ formatNumberWithSuffix(totalTokens) }}
        </span>
      </template>
    </PanelHeader>

    <div
      class="flex h-12 min-h-12 flex-nowrap items-center justify-between gap-2 overflow-x-auto scrollbar-none border-b border-border/40 px-4 text-xs text-muted-foreground sm:px-5"
    >
      <span class="whitespace-nowrap">
        {{ isHourly ? t("home.hourlyBucketsNote") : t("home.dailyBucketsNote") }}
      </span>
      <span
        v-if="windowCacheShare !== null"
        class="hidden whitespace-nowrap font-mono tabular-nums sm:inline"
      >
        {{ t("home.hitRate") }}: {{ windowCacheShare.toFixed(1) }}%
      </span>
    </div>

    <div class="px-4 sm:px-5 pb-4 pt-3">
      <!-- Buckets exist for every hour of the range even when nothing happened
           in them. An axis with no bars reads as a broken chart, so the empty
           state is keyed on the data, not on the bucket count. -->
      <div
        v-if="loadError"
        class="flex h-72 flex-col items-center justify-center gap-3 text-center text-sm text-muted-foreground md:h-85"
      >
        <span>{{ t("home.chartLoadFailed") }}</span>
        <Button variant="outline" size="sm" @click="emit('retry')">
          {{ t("common.retry") }}
        </Button>
      </div>
      <div v-else-if="hasData" class="relative w-full h-72 md:h-85">
        <Bar role="img" :data="chartData" :options="chartOptions" :aria-label="chartAriaLabel" />
        <!-- The canvas is one image with a name; this table is what carries the
             per-bucket values to a non-visual reader. -->
        <ChartDataTable
          :caption="chartAriaLabel"
          :row-header="t('logs.timestamp')"
          :columns="breakdownColumns"
          :rows="chartA11yRows"
        />
      </div>
      <div
        v-else
        class="flex h-72 items-center justify-center py-12 text-center text-sm text-muted-foreground md:h-85"
      >
        {{ t("home.tokenBreakdownEmpty") }}
      </div>
    </div>
  </FlightCard>
</template>
