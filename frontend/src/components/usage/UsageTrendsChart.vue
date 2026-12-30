<script setup lang="ts">
import { Filter, TrendingUp, X } from "@lucide/vue";
import { computed, ref } from "vue";
import { useI18n } from "vue-i18n";
import { Bar, Line } from "vue-chartjs";
import type { TooltipItem } from "chart.js";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control";
import ChartDataTable, { type ChartDataTableRow } from "./ChartDataTable.vue";
import {
  baseAreaChartOptions,
  baseBarChartOptions,
  useChartTheme,
} from "@/composables/useChartTheme";
import {
  formatChartDate,
  formatCostWithPrecision,
  formatFullDate,
  formatNumberWithSuffix,
  parseBucketDate,
  truncateModelIdMiddle,
} from "@/utils/format";
import { formatBucketHour } from "@/utils/usageTime";
import { createCategoricalColorScale, withAlpha } from "@/utils/colorPalette";
import type { HourlyUsageBucket } from "@/types/schemas";
import { registerBarChart } from "@/lib/charts";

registerBarChart();

interface DailyModelUsage {
  model: string;
  requests: number;
  cost: number;
  input_tokens: number;
  output_tokens: number;
  cache_creation_tokens: number;
  cache_read_tokens: number;
  cached_prompt_tokens: number;
}

interface Props {
  dailyUsage: Array<{
    date: string;
    requests: number;
    cost: number;
    input_tokens: number;
    output_tokens: number;
    cache_creation_tokens: number;
    cache_read_tokens: number;
    cached_prompt_tokens: number;
    by_model: DailyModelUsage[];
  }>;
  /** Hour buckets for short ranges; empty or absent falls back to dailyUsage. */
  hourlyBuckets?: HourlyUsageBucket[];
  granularity?: "hour" | "day";
  /** True when the hourly fetch failed, so the chart shows an explicit error + retry. */
  loadError?: boolean;
  /** Drop the chart's own card chrome when it is embedded in another surface. */
  bare?: boolean;
}

const props = defineProps<Props>();
const emit = defineEmits<{ retry: [] }>();
const { t, locale } = useI18n();

const { isDark, themeColors } = useChartTheme();

// Chart type state (Requests, Cost, Tokens) & visual mode (Area vs Bar)
const chartType = ref<"requests" | "cost" | "tokens">("requests");
const chartStyle = ref<"area" | "bar">("area");

/** One x-axis bucket — daily or hourly — with its per-model rows. */
interface UsageSeries {
  key: string;
  bucketStart?: string;
  by_model: DailyModelUsage[];
}

const isHourly = computed(
  () => props.granularity === "hour" && (props.hourlyBuckets?.length ?? 0) > 0
);

// The chart's single data pipeline. Short ranges render hour buckets so the
// default "last 24 hours" view shows a real per-hour trend instead of one
// fat daily bar; longer ranges (or a failed hourly fetch) fall back to days.
const series = computed<UsageSeries[]>(() => {
  if (isHourly.value) {
    return (props.hourlyBuckets ?? []).map((bucket) => ({
      key: bucket.bucket,
      bucketStart: bucket.bucket_start,
      by_model: bucket.by_model ?? [],
    }));
  }
  // The stats payload is assembled server-side; a field missing from it must
  // degrade to an empty chart rather than take the console down with a
  // `Cannot read properties of undefined (reading 'map')`.
  return (props.dailyUsage ?? []).map((day) => ({
    key: day.date,
    by_model: day.by_model ?? [],
  }));
});

const bucketDate = (item: UsageSeries): Date =>
  item.bucketStart ? new Date(item.bucketStart) : parseBucketDate(item.key);

const localDay = (d: Date): number =>
  d.getFullYear() * 10000 + (d.getMonth() + 1) * 100 + d.getDate();

const spansMultipleDays = computed(() => {
  if (!isHourly.value || series.value.length < 2) return false;
  return (
    localDay(bucketDate(series.value[0]!)) !==
    localDay(bucketDate(series.value[series.value.length - 1]!))
  );
});

const showHourDate = computed(() => spansMultipleDays.value || series.value.length > 24);
const pad2 = (n: number): string => String(n).padStart(2, "0");
const hourMinute = (d: Date): string => `${pad2(d.getHours())}:${pad2(d.getMinutes())}`;

// Human label for a chart-type value, shared by the aria label and the toggle
// buttons so the two never drift apart.
const chartTypeLabel = (type: (typeof chartType)["value"]): string => {
  switch (type) {
    case "requests":
      return t("home.totalRequests");
    case "cost":
      return t("home.costUsd");
    default:
      return t("home.totalTokens");
  }
};

// Selected models filter (empty = all or Top-N per showTopN)
const selectedModels = ref<Set<string>>(new Set());

// Show top N models toggle
const showTopN = ref<number | null>(5);

// Categorical series colors come from the shared scale in @/utils/colorPalette.
// The scale ranks models by usage (allModels order) and hands its 10 prime,
// maximally separated slot colors to the top 10 — matching the chart's hard
// 10-series cap below. A model keeps its color across Top-5/Top-10/filter
// toggles and reloads, and chart series match the hue dots in the filter.
const colorScale = computed(() => createCategoricalColorScale(allModels.value));

// When ranking by cost or tokens pulls a model ranked #11+ by requests into
// displayModels, assign it an unused palette slot so it never collides with #1.
const displayedColors = computed(() => {
  const rankByName = new Map(allModels.value.map((m, i) => [m, i]));
  const slotNames = allModels.value.slice(0, MAX_DISPLAY_MODELS);
  const usedSlots = new Set<number>();
  const resolved = new Map<string, string>();
  const fallbackScale = createCategoricalColorScale(slotNames);

  for (const model of displayModels.value) {
    const rank = rankByName.get(model);
    if (rank !== undefined && rank < MAX_DISPLAY_MODELS && !usedSlots.has(rank)) {
      usedSlots.add(rank);
      resolved.set(model, fallbackScale(model, isDark.value));
    }
  }
  const slotLookup = allModels.value.slice(0, MAX_DISPLAY_MODELS);
  for (const model of displayModels.value) {
    if (resolved.has(model)) continue;
    let free = -1;
    for (let s = 0; s < MAX_DISPLAY_MODELS; s++) {
      if (!usedSlots.has(s)) {
        free = s;
        break;
      }
    }
    if (free !== -1 && slotLookup[free] !== undefined) {
      usedSlots.add(free);
      resolved.set(model, fallbackScale(slotLookup[free]!, isDark.value));
    } else {
      resolved.set(model, colorScale.value(model, isDark.value));
    }
  }
  return resolved;
});

const seriesColor = (modelName: string): string =>
  displayedColors.value.get(modelName) ?? colorScale.value(modelName, isDark.value);

// Get total usage for each model (for ranking)
const modelTotals = computed(() => {
  const totals = new Map<string, number>();
  series.value.forEach((bucket) => {
    bucket.by_model.forEach((modelData) => {
      const current = totals.get(modelData.model) || 0;
      totals.set(modelData.model, current + modelData.requests);
    });
  });
  return totals;
});

// Get all unique models from the data, sorted by total usage
const allModels = computed(() => {
  const models = Array.from(modelTotals.value.entries());
  models.sort((a, b) => b[1] - a[1]);
  return models.map(([name]) => name);
});

/** The value of the currently charted metric for one model row. */
const metricValue = (row: DailyModelUsage): number => {
  switch (chartType.value) {
    case "cost":
      return row.cost;
    case "tokens":
      return row.input_tokens + row.output_tokens;
    default:
      return row.requests;
  }
};

/**
 * Models ordered by the metric on screen. "Top 5" has to rank by what the chart
 * plots: ranking by requests while displaying cost silently left the most
 * expensive model out of the picture that exists to find it. Kept apart from
 * `allModels`, whose request order also assigns the series colors.
 */
const rankedModels = computed(() => {
  const totals = new Map<string, number>();
  series.value.forEach((bucket) => {
    bucket.by_model.forEach((row) => {
      totals.set(row.model, (totals.get(row.model) ?? 0) + metricValue(row));
    });
  });
  return [...totals.entries()].sort((a, b) => b[1] - a[1]).map(([name]) => name);
});

// Top N models
const topNModels = computed(() => {
  if (!showTopN.value) return allModels.value;
  return rankedModels.value.slice(0, showTopN.value);
});

// Hard cap: the chart never renders more than 10 series, which is exactly
// what the color scale's prime hue slots guarantee distinct colors for.
const MAX_DISPLAY_MODELS = 10;

// Explicit selection contract: selectedModels wins when non-empty; otherwise
// showTopN = n plots Top-N and showTopN = null plots All (capped at 10 series).
const displayModels = computed(() => {
  if (selectedModels.value.size > 0) {
    return allModels.value.filter((m) => selectedModels.value.has(m)).slice(0, MAX_DISPLAY_MODELS);
  }
  if (showTopN.value !== null) {
    return topNModels.value.slice(0, MAX_DISPLAY_MODELS);
  }
  return allModels.value.slice(0, MAX_DISPLAY_MODELS);
});

const displayedModelSet = computed(() => new Set(displayModels.value));

// True when the manual selection hit the cap — unchecked rows in the filter
// popover become disabled until the user deselects something.
const selectionAtCap = computed(() => selectedModels.value.size >= MAX_DISPLAY_MODELS);

const modelFilterButtonLabel = computed(() =>
  selectedModels.value.size === 1
    ? t("home.modelFilterCountOne", { n: selectedModels.value.size })
    : t("home.modelFilterCountMany", { n: selectedModels.value.size })
);

const filterTriggerLabel = computed(() => {
  if (selectedModels.value.size > 0) return modelFilterButtonLabel.value;
  if (showTopN.value && allModels.value.length > showTopN.value) {
    return t("home.topNForMetric", {
      n: showTopN.value,
      metric: chartTypeLabel(chartType.value),
    });
  }
  return t("home.allModels");
});

/**
 * Whether the range carries any traffic.
 *
 * The backend returns a bucket for every hour of the range, so the bucket
 * count is never zero even when nothing happened. An axis with no bars reads
 * as a broken chart, so the empty state is keyed on the data itself.
 */
const hasData = computed(() =>
  series.value.some((bucket) =>
    bucket.by_model.some((model) => model.requests > 0 || model.cost > 0)
  )
);

// Accessible label for screen readers: the chart's name in the a11y tree. The
// date range and series count are deliberately left out — the page header
// carries the range, and the data table below carries the numbers.
const chartAriaLabel = computed(() =>
  t("home.trendsChartSummary", { type: chartTypeLabel(chartType.value) })
);

/** One number formatted the way the active metric is read. */
const formatMetric = (value: number): string =>
  chartType.value === "cost" ? formatCostWithPrecision(value) : formatNumberWithSuffix(value);

/**
 * Bucket total across the plotted series (the displayed models, after any
 * filter). The tooltip title reports it alongside the per-model split.
 */
const bucketTotal = (index: number): number =>
  chartData.value.datasets.reduce((sum, dataset) => sum + (Number(dataset.data[index]) || 0), 0);

const a11yColumns = computed(() => displayModels.value);

const chartA11yRows = computed<ChartDataTableRow[]>(() =>
  series.value.map((bucket) => ({
    key: bucket.key,
    label: fullBucketLabel(bucket),
    values: displayModels.value.map((model) => {
      const row = bucket.by_model.find((m) => m.model === model);
      return formatMetric(row ? metricValue(row) : 0);
    }),
  }))
);

/** Short axis label: local "14:00" (date-qualified across days) or "Sep 27". */
const axisLabel = (item: UsageSeries): string => {
  if (isHourly.value) {
    return formatBucketHour(item.bucketStart ?? item.key, showHourDate.value, locale.value);
  }
  return formatChartDate(item.key);
};

/** Unambiguous label for non-visual contexts: local day stays attached. */
const fullBucketLabel = (item: UsageSeries): string => {
  if (isHourly.value) {
    const d = bucketDate(item);
    return `${d.toLocaleDateString(locale.value, { year: "numeric", month: "short", day: "numeric" })} ${hourMinute(d)}`;
  }
  return formatFullDate(item.key);
};

/** Tooltip header: local half-open bucket range, day-qualified across days. */
const bucketTitle = (item: UsageSeries): string => {
  if (isHourly.value) {
    const start = bucketDate(item);
    const end = new Date(start.getTime() + 3_600_000);
    const range = `${hourMinute(start)}–${hourMinute(end)}`;
    if (showHourDate.value) {
      return `${start.toLocaleDateString(locale.value, { month: "short", day: "numeric" })} ${range}`;
    }
    return range;
  }
  return formatFullDate(item.key);
};

// Toggle model selection (adding is blocked once the cap is reached)
const toggleModel = (model: string) => {
  // Leaving Top-N mode materializes the plotted Top-N set first, so unchecking
  // one model removes just that model instead of switching to "all except it".
  if (selectedModels.value.size === 0 && showTopN.value !== null) {
    selectedModels.value = new Set(topNModels.value.slice(0, MAX_DISPLAY_MODELS));
    showTopN.value = null;
  }
  const next = new Set(selectedModels.value);
  if (next.has(model)) {
    next.delete(model);
  } else {
    if (next.size >= MAX_DISPLAY_MODELS) return;
    next.add(model);
  }
  selectedModels.value = next;
};

// Select only top N models
const selectTopN = (n: number) => {
  selectedModels.value = new Set();
  showTopN.value = n;
};

// Clear all filters back to Top 5
const clearFilters = () => {
  selectedModels.value = new Set();
  showTopN.value = 5;
};

// Keep Chart.js legend clicks from hiding individual series behind a legend
// state that the tooltip total, model checkboxes and a11y table don't share.
const disableLegendToggle = () => {};

/**
 * Shorten a model id for the legend without erasing what distinguishes it.
 *
 * Cutting the tail turned `claude-sonnet-4-20250514` and
 * `claude-sonnet-4-5-20250929` into the same string, and the legend, the
 * tooltip and the a11y table all key off this label. Middle truncation keeps
 * both the family prefix and the version/date suffix, which is the part that
 * differs.
 */
const truncateModelName = (name: string, maxLength = 20): string =>
  truncateModelIdMiddle(name, maxLength);

// Prepare chart data based on chart type (Bar mode)
const chartData = computed(() => {
  const labels = series.value.map((bucket) => axisLabel(bucket));
  const datasets: Array<{
    label: string;
    data: number[];
    backgroundColor: string;
    borderRadius: number;
    barPercentage: number;
    categoryPercentage: number;
  }> = [];

  displayModels.value.forEach((modelName) => {
    const data = series.value.map((bucket) => {
      const modelData = bucket.by_model.find((m) => m.model === modelName);
      if (!modelData) return 0;
      return metricValue(modelData);
    });

    datasets.push({
      label: truncateModelName(modelName),
      data,
      backgroundColor: seriesColor(modelName),
      borderRadius: 2,
      barPercentage: 0.72,
      categoryPercentage: 0.82,
    });
  });

  return {
    labels,
    datasets,
  };
});

// Smooth stacked Area chart data (Line mode)
const areaChartData = computed(() => ({
  labels: chartData.value.labels,
  datasets: displayModels.value.map((modelName, idx) => {
    const stroke = seriesColor(modelName);
    return {
      label: truncateModelName(modelName),
      data: chartData.value.datasets[idx]?.data ?? [],
      borderColor: stroke,
      backgroundColor: withAlpha(stroke, isDark.value ? 0.24 : 0.18),
      borderWidth: 2,
      fill: true,
      tension: 0.36,
      pointRadius: 0,
      pointHoverRadius: 4,
      pointHoverBackgroundColor: stroke,
      pointHoverBorderColor: themeColors.value.tooltipBg,
      pointHoverBorderWidth: 2,
    };
  }),
}));

const formatCostAxisTick = (value: number): string => {
  if (value === 0) return "$0";
  const precision = value < 0.01 ? 4 : value < 1 ? 3 : 2;
  return formatCostWithPrecision(value, precision);
};

// Chart options (Bar mode)
const chartOptions = computed(() => {
  const base = baseBarChartOptions(themeColors.value, {
    interactionMode: "index",
    xMaxTicksLimit: isHourly.value ? 8 : 7,
    yPrecision: chartType.value === "cost" ? undefined : 0,
    yTickLabel: (value) =>
      chartType.value === "cost" ? formatCostAxisTick(value) : formatNumberWithSuffix(value),
    tooltip: {
      title: (items: TooltipItem<"bar">[]) => {
        const first = items[0];
        if (!first) return "";
        const bucket = series.value[first.dataIndex];
        if (!bucket) return "";
        return `${bucketTitle(bucket)} · ${formatMetric(bucketTotal(first.dataIndex))}`;
      },
      label: (context: TooltipItem<"bar">) => {
        const value = context.raw as number;
        const formattedValue =
          chartType.value === "cost"
            ? formatCostWithPrecision(value)
            : formatNumberWithSuffix(value);

        const label = context.dataset?.label ?? t("common.unknown");
        return ` ${label}: ${formattedValue}`;
      },
    },
  });
  return {
    ...base,
    plugins: {
      ...base.plugins,
      legend: { ...base.plugins.legend, onClick: disableLegendToggle },
    },
  };
});

// Chart options (Area mode)
const areaChartOptions = computed(() => {
  const base = baseAreaChartOptions(themeColors.value, {
    xMaxTicksLimit: isHourly.value ? 8 : 7,
    yPrecision: chartType.value === "cost" ? undefined : 0,
    yTickLabel: (value) =>
      chartType.value === "cost" ? formatCostAxisTick(value) : formatNumberWithSuffix(value),
    tooltip: {
      title: (items: TooltipItem<"line">[]) => {
        const first = items[0];
        if (!first) return "";
        const bucket = series.value[first.dataIndex];
        if (!bucket) return "";
        return `${bucketTitle(bucket)} · ${formatMetric(bucketTotal(first.dataIndex))}`;
      },
      label: (context: TooltipItem<"line">) => {
        const value = context.raw as number;
        const formattedValue =
          chartType.value === "cost"
            ? formatCostWithPrecision(value)
            : formatNumberWithSuffix(value);

        const label = context.dataset?.label ?? t("common.unknown");
        return ` ${label}: ${formattedValue}`;
      },
    },
  });
  return {
    ...base,
    plugins: {
      ...base.plugins,
      legend: { ...base.plugins.legend, onClick: disableLegendToggle },
    },
  };
});
</script>

<template>
  <FlightCard :variant="props.bare ? 'bare' : 'card'" class="flex flex-col overflow-hidden">
    <PanelHeader
      :icon="TrendingUp"
      icon-class="text-muted-foreground"
      :title="t('home.usageTrends')"
      class="h-14 min-h-14 flex-nowrap py-2"
    >
      <SegmentedControl :aria-label="t('home.chartMetricAria')" size="sm" class="flex-nowrap">
        <SegmentedControlItem
          v-for="opt in ['requests', 'cost', 'tokens'] as const"
          :key="opt"
          :active="chartType === opt"
          @click="chartType = opt"
        >
          {{ chartTypeLabel(opt) }}
        </SegmentedControlItem>
      </SegmentedControl>
    </PanelHeader>

    <div
      class="flex h-12 min-h-12 flex-nowrap items-center justify-between gap-2 overflow-x-auto scrollbar-none border-b border-border/40 px-4 sm:px-5"
    >
      <!-- Area / Bar visual switcher -->
      <SegmentedControl
        :aria-label="t('home.chartStyleAria')"
        size="sm"
        class="shrink-0 flex-nowrap"
      >
        <SegmentedControlItem :active="chartStyle === 'bar'" @click="chartStyle = 'bar'">
          {{ t("home.chartModeBar") }}
        </SegmentedControlItem>
        <SegmentedControlItem :active="chartStyle === 'area'" @click="chartStyle = 'area'">
          {{ t("home.chartModeArea") }}
        </SegmentedControlItem>
      </SegmentedControl>

      <!-- Model filter -->
      <Popover v-if="allModels.length > 1">
        <PopoverTrigger as-child>
          <Button
            variant="outline"
            size="sm"
            class="h-8 shrink-0 gap-1.5 whitespace-nowrap text-xs bg-background"
          >
            <Filter class="w-3.5 h-3.5 text-muted-foreground" />
            <span>{{ filterTriggerLabel }}</span>
          </Button>
        </PopoverTrigger>
        <PopoverContent class="w-80 p-0" align="end">
          <div class="p-3 border-b border-border/50">
            <div class="flex items-center justify-between gap-2 mb-2">
              <span class="text-sm font-medium">{{ t("logs.model") }}</span>
              <span class="flex items-center gap-2">
                <span class="text-xs text-muted-foreground">
                  {{ t("home.maxModels", { n: MAX_DISPLAY_MODELS }) }}
                </span>
                <Button
                  v-if="selectedModels.size > 0"
                  variant="ghost"
                  size="sm"
                  class="h-6 text-xs"
                  @click="clearFilters"
                >
                  <X class="w-3.5 h-3.5 mr-1" />
                  {{ t("common.clearFilters") }}
                </Button>
              </span>
            </div>
            <SegmentedControl
              class="w-full"
              fill
              size="sm"
              :aria-label="t('home.maxModels', { n: MAX_DISPLAY_MODELS })"
            >
              <SegmentedControlItem
                :active="showTopN === 5 && selectedModels.size === 0"
                @click="selectTopN(5)"
              >
                {{ t("home.topN", { n: 5 }) }}
              </SegmentedControlItem>
              <SegmentedControlItem
                :active="showTopN === 10 && selectedModels.size === 0"
                @click="selectTopN(10)"
              >
                {{ t("home.topN", { n: 10 }) }}
              </SegmentedControlItem>
            </SegmentedControl>
            <p class="mt-1.5 text-[11px] text-muted-foreground">
              {{ t("home.rankedBy", { metric: chartTypeLabel(chartType) }) }}
            </p>
          </div>
          <div class="max-h-60 overflow-y-auto p-2 space-y-1">
            <label
              v-for="model in allModels"
              :key="model"
              class="w-full flex touch-target items-center justify-between px-3 py-2 rounded text-sm transition-colors min-h-9 max-sm:min-h-11 cursor-pointer"
              :class="
                !displayedModelSet.has(model) && selectionAtCap
                  ? 'opacity-40 cursor-not-allowed'
                  : 'hover:bg-muted'
              "
            >
              <span class="flex items-center gap-2 truncate mr-2 text-left" :title="model">
                <span
                  class="w-2.5 h-2.5 rounded-full shrink-0 ring-1 ring-inset ring-muted-foreground/20 dark:ring-muted-foreground/30"
                  aria-hidden="true"
                  :style="{
                    backgroundColor: seriesColor(model),
                  }"
                />
                {{ model }}
              </span>
              <Checkbox
                :model-value="displayedModelSet.has(model)"
                :disabled="!displayedModelSet.has(model) && selectionAtCap"
                :aria-label="model"
                @update:model-value="toggleModel(model)"
              />
            </label>
          </div>
        </PopoverContent>
      </Popover>
    </div>

    <!-- Chart canvas -->
    <div class="px-4 sm:px-5 pb-4 pt-3">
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
        <Line
          v-if="chartStyle === 'area'"
          role="img"
          :data="areaChartData"
          :options="areaChartOptions"
          :aria-label="chartAriaLabel"
        />
        <Bar
          v-else
          role="img"
          :data="chartData"
          :options="chartOptions"
          :aria-label="chartAriaLabel"
        />
        <!-- The canvas becomes one image with a name; the table is what carries
             the numbers. -->
        <ChartDataTable
          :caption="chartAriaLabel"
          :row-header="t('logs.timestamp')"
          :columns="a11yColumns"
          :rows="chartA11yRows"
        />
      </div>
      <div
        v-else
        class="flex h-72 items-center justify-center text-center text-sm text-muted-foreground md:h-85"
      >
        {{ t("home.usageTrendsEmpty") }}
      </div>
    </div>
  </FlightCard>
</template>
