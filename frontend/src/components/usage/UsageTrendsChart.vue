<script setup lang="ts">
import { BarChart2, Filter, TrendingUp, X } from "@lucide/vue";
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
} from "@/utils/format";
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
  /** Drop the chart's own card chrome when it is embedded in another surface. */
  bare?: boolean;
}

const props = defineProps<Props>();
const { t } = useI18n();

const { isDark, themeColors } = useChartTheme();

// Chart type state (Requests, Cost, Tokens) & visual mode (Area vs Bar)
const chartType = ref<"requests" | "cost" | "tokens">("requests");
const chartStyle = ref<"area" | "bar">("area");

/** One x-axis bucket — daily or hourly — with its per-model rows. */
interface UsageSeries {
  key: string;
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
      by_model: bucket.by_model ?? [],
    }));
  }
  // The stats payload is assembled server-side; a field missing from it must
  // degrade to an empty chart rather than take the console down with a
  // `Cannot read properties of undefined (reading 'map')`.
  return (props.dailyUsage ?? []).map((day) => ({ key: day.date, by_model: day.by_model }));
});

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

// Selected models filter (empty = all)
const selectedModels = ref<Set<string>>(new Set());

// Show top N models toggle
const showTopN = ref<number | null>(5);

// Categorical series colors come from the shared scale in @/utils/colorPalette.
// The scale ranks models by usage (allModels order) and hands its 10 prime,
// maximally separated slot colors to the top 10 — matching the chart's hard
// 10-series cap below. A model keeps its color across Top-5/Top-10/filter
// toggles and reloads, and chart series match the hue dots in the filter.
const colorScale = computed(() => createCategoricalColorScale(allModels.value));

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

// Display models (filtered by selection or top N, capped at MAX_DISPLAY_MODELS)
const displayModels = computed(() => {
  if (selectedModels.value.size > 0) {
    return allModels.value.filter((m) => selectedModels.value.has(m)).slice(0, MAX_DISPLAY_MODELS);
  }
  return topNModels.value.slice(0, MAX_DISPLAY_MODELS);
});

// True when the manual selection hit the cap — unchecked rows in the filter
// popover become disabled until the user deselects something.
const selectionAtCap = computed(() => selectedModels.value.size >= MAX_DISPLAY_MODELS);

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

/**
 * Text alternative for the canvas: one row per bucket with the stacked total,
 * formatted like the tooltip and keyed by the bucket so an hourly range
 * spanning days cannot collide on a repeated "00:00".
 */
/** One number formatted the way the active metric is read. */
const formatMetric = (value: number): string =>
  chartType.value === "cost" ? formatCostWithPrecision(value) : formatNumberWithSuffix(value);

/**
 * Bucket total across the plotted series (the displayed models, after any
 * filter). The a11y table and the tooltip title both report it: the table used
 * to carry it alone, so a sighted reader saw only the per-model split and never
 * the number a screen-reader user was given.
 */
const bucketTotal = (index: number): number =>
  chartData.value.datasets.reduce((sum, dataset) => sum + (Number(dataset.data[index]) || 0), 0);

const chartA11yRows = computed<ChartDataTableRow[]>(() =>
  series.value.map((bucket, index) => ({
    key: bucket.key,
    label: fullBucketLabel(bucket.key),
    values: [formatMetric(bucketTotal(index))],
  }))
);

/** Short axis label: "14:00" for hourly buckets, "Sep 27" for daily. */
const axisLabel = (key: string): string => {
  if (isHourly.value) return key.slice(11, 16);
  return formatChartDate(key);
};

/** Unambiguous label for non-visual contexts: the day stays attached. */
const fullBucketLabel = (key: string): string =>
  isHourly.value
    ? `${formatChartDate(key.slice(0, 10))} ${key.slice(11, 16)}`
    : formatChartDate(key);

/** Tooltip header: bucket range, day-qualified once the axis spans days. */
const bucketTitle = (key: string): string => {
  if (isHourly.value) {
    const hour = key.slice(11, 13);
    const range = `${hour}:00 ~ ${hour}:59`;
    return series.value.length > 24 ? `${formatChartDate(key.slice(0, 10))} ${range}` : range;
  }
  return formatFullDate(key);
};

// Toggle model selection (adding is blocked once the cap is reached)
const toggleModel = (model: string) => {
  if (selectedModels.value.has(model)) {
    selectedModels.value.delete(model);
  } else {
    if (selectionAtCap.value) return;
    selectedModels.value.add(model);
  }
  if (selectedModels.value.size > 0) {
    showTopN.value = null;
  }
};

// Select only top N models
const selectTopN = (n: number) => {
  selectedModels.value.clear();
  showTopN.value = n;
};

// Clear all filters
const clearFilters = () => {
  selectedModels.value.clear();
  showTopN.value = 5;
};

/**
 * Shorten a model id for the legend without erasing what distinguishes it.
 *
 * Cutting the tail turned `claude-sonnet-4-20250514` and
 * `claude-sonnet-4-5-20250929` into the same string, and the legend, the
 * tooltip and the a11y table all key off this label. Middle truncation keeps
 * both the family prefix and the version/date suffix, which is the part that
 * differs.
 */
const truncateModelName = (name: string, maxLength = 20): string => {
  if (name.length <= maxLength) return name;
  const head = Math.ceil((maxLength - 1) / 2);
  const tail = maxLength - 1 - head;
  return `${name.slice(0, head)}…${name.slice(name.length - tail)}`;
};

// Prepare chart data based on chart type (Bar mode)
const chartData = computed(() => {
  const labels = series.value.map((bucket) => axisLabel(bucket.key));
  const datasets: Array<{
    label: string;
    data: number[];
    backgroundColor: string;
    borderRadius: number;
    barPercentage: number;
    categoryPercentage: number;
  }> = [];

  displayModels.value.forEach((modelName, _index) => {
    const data = series.value.map((bucket) => {
      const modelData = bucket.by_model.find((m) => m.model === modelName);
      if (!modelData) return 0;

      switch (chartType.value) {
        case "cost":
          return modelData.cost;
        case "tokens":
          return modelData.input_tokens + modelData.output_tokens;
        default:
          return modelData.requests;
      }
    });

    datasets.push({
      label: truncateModelName(modelName),
      data,
      backgroundColor: colorScale.value(modelName, isDark.value),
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
    const stroke = colorScale.value(modelName, isDark.value);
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

// Chart options (Bar mode)
const chartOptions = computed(() =>
  baseBarChartOptions(themeColors.value, {
    interactionMode: "nearest",
    xMaxTicksLimit: isHourly.value ? 8 : 7,
    yPrecision: chartType.value === "cost" ? undefined : 0,
    yTickLabel: (value) =>
      chartType.value === "cost" ? `$${value}` : formatNumberWithSuffix(value),
    tooltip: {
      title: (items: TooltipItem<"bar">[]) => {
        const first = items[0];
        if (!first) return "";
        const bucket = series.value[first.dataIndex];
        if (!bucket) return "";
        return `${bucketTitle(bucket.key)}    ${formatMetric(bucketTotal(first.dataIndex))}`;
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
  })
);

// Chart options (Area mode)
const areaChartOptions = computed(() =>
  baseAreaChartOptions(themeColors.value, {
    xMaxTicksLimit: isHourly.value ? 8 : 7,
    yPrecision: chartType.value === "cost" ? undefined : 0,
    yTickLabel: (value) =>
      chartType.value === "cost" ? `$${value}` : formatNumberWithSuffix(value),
    tooltip: {
      title: (items: TooltipItem<"line">[]) => {
        const first = items[0];
        if (!first) return "";
        const bucket = series.value[first.dataIndex];
        if (!bucket) return "";
        return `${bucketTitle(bucket.key)}    ${formatMetric(bucketTotal(first.dataIndex))}`;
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
  })
);
</script>

<template>
  <FlightCard :variant="props.bare ? 'bare' : 'card'" class="flex flex-col overflow-hidden">
    <PanelHeader :icon="TrendingUp" icon-class="text-action-amber" :title="t('home.usageTrends')">
      <SegmentedControl :aria-label="t('home.usageTrends')" size="sm">
        <SegmentedControlItem
          v-for="opt in ['requests', 'cost', 'tokens'] as const"
          :key="opt"
          :active="chartType === opt"
          @click="chartType = opt"
        >
          {{ chartTypeLabel(opt) }}
        </SegmentedControlItem>
      </SegmentedControl>

      <!-- Area / Bar visual switcher -->
      <Button
        variant="outline"
        size="sm"
        class="h-8 px-2 text-xs bg-background/70"
        :title="chartStyle === 'area' ? t('home.chartModeBar') : t('home.chartModeArea')"
        :aria-label="chartStyle === 'area' ? t('home.chartModeBar') : t('home.chartModeArea')"
        @click="chartStyle = chartStyle === 'area' ? 'bar' : 'area'"
      >
        <BarChart2 v-if="chartStyle === 'area'" class="size-3.5 text-muted-foreground" />
        <TrendingUp v-else class="size-3.5 text-muted-foreground" />
      </Button>

      <!-- Model filter (unchanged behavior) -->
      <Popover v-if="allModels.length > 0">
        <PopoverTrigger as-child>
          <Button variant="outline" size="sm" class="h-8 gap-1.5 text-xs bg-background">
            <Filter class="w-3.5 h-3.5 text-muted-foreground" />
            <span v-if="selectedModels.size === 0 && showTopN">{{
              t("home.topNForMetric", { n: showTopN, metric: chartTypeLabel(chartType) })
            }}</span>
            <span v-else-if="selectedModels.size > 0"
              >{{ selectedModels.size }} {{ t("models.title") }}</span
            >
            <span v-else>{{ t("common.filterAll") }}</span>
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
                {{ t("home.topNForMetric", { n: 5, metric: chartTypeLabel(chartType) }) }}
              </SegmentedControlItem>
              <SegmentedControlItem
                :active="showTopN === 10 && selectedModels.size === 0"
                @click="selectTopN(10)"
              >
                {{ t("home.topNForMetric", { n: 10, metric: chartTypeLabel(chartType) }) }}
              </SegmentedControlItem>
            </SegmentedControl>
          </div>
          <div class="max-h-60 overflow-y-auto p-2 space-y-1">
            <label
              v-for="model in allModels"
              :key="model"
              class="w-full flex touch-target items-center justify-between px-3 py-2 rounded text-sm transition-colors min-h-9 max-sm:min-h-11 cursor-pointer"
              :class="
                !selectedModels.has(model) && selectionAtCap
                  ? 'opacity-40 cursor-not-allowed'
                  : 'hover:bg-muted'
              "
            >
              <span class="flex items-center gap-2 truncate mr-2 text-left" :title="model">
                <span
                  class="w-2.5 h-2.5 rounded-full shrink-0 ring-1 ring-inset ring-muted-foreground/20 dark:ring-muted-foreground/30"
                  aria-hidden="true"
                  :style="{
                    backgroundColor: colorScale(model, isDark),
                  }"
                />
                {{ model }}
              </span>
              <Checkbox
                :model-value="selectedModels.has(model)"
                :disabled="!selectedModels.has(model) && selectionAtCap"
                :aria-label="model"
                @update:model-value="toggleModel(model)"
              />
            </label>
          </div>
        </PopoverContent>
      </Popover>
    </PanelHeader>

    <!-- Chart canvas -->
    <div class="px-4 sm:px-5 pb-4 pt-3">
      <div v-if="hasData" class="relative w-full h-72 md:h-85">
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
          :columns="[chartTypeLabel(chartType)]"
          :rows="chartA11yRows"
        />
      </div>
      <div v-else class="py-12 text-center text-muted-foreground text-sm">
        {{ t("home.usageTrendsEmpty") }}
      </div>
    </div>
  </FlightCard>
</template>
