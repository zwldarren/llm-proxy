<script setup lang="ts">
import { getLocalTimeZone, parseDate, today } from "@internationalized/date";
import { BarChart3, CalendarIcon, Layers, Loader2, Settings, X } from "@lucide/vue";
import { toast } from "vue-sonner";
import { computed, onMounted, ref, watch, type Ref } from "vue";
import { useWindowSize } from "@vueuse/core";
import { useI18n } from "vue-i18n";
import { useRoute, useRouter } from "vue-router";
import PageHeader from "@/components/common/PageHeader.vue";
import BrandMark from "@/components/common/BrandMark.vue";
import { Button } from "@/components/ui/button";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { RangeCalendar } from "@/components/ui/range-calendar";
import { Separator } from "@/components/ui/separator";
import EmptyState from "@/components/common/EmptyState.vue";
import DashboardSkeleton from "@/components/common/DashboardSkeleton.vue";
import { Select, SelectContent, SelectItem, SelectTrigger } from "@/components/ui/select";
import {
  UsageByModel,
  UsageByProvider,
  UsageTrendsChart,
  UsageMetricStrip,
  TokenBreakdownChart,
} from "@/components/usage";
import FirstRequestChecklist from "@/components/usage/FirstRequestChecklist.vue";
import ProviderQuotaSummaryStrip from "@/components/providers/ProviderQuotaSummaryStrip.vue";
import { useFirstRequestSetup } from "@/composables/useFirstRequestSetup";
import { useRequestSequence } from "@/composables/useRequestSequence";
import { useAuthStore } from "@/stores/auth";
import { useModelStore } from "@/stores/models";
import { HEADER_CHIP_CLASS, SELECTED_CLASS } from "@/lib/controlMetric";
import { logsApi } from "@/services/api/logs";
import { formatNumberWithSuffix } from "@/utils/format";
import { modelIcon, providerIcon } from "@/utils/icons";
import {
  localDatesToIsoWindow,
  localTzOffsetMinutes,
  presetToIsoWindow,
  windowSpanHours,
  type IsoWindow,
  type UsagePreset,
} from "@/utils/usageTime";
import type { HourlyUsageBucket, UsageStatsResponse } from "@/types/schemas";
import type { DateRange } from "reka-ui";

const { t, locale } = useI18n();
const router = useRouter();
const route = useRoute();
const authStore = useAuthStore();
const modelStore = useModelStore();
const { width: windowWidth } = useWindowSize();

// First-run checklist. It replaces the dashboard only while the proxy has never
// answered an endpoint request; once it has, the dashboard's own "no requests
// in this range" state distinguishes an idle range from an unconfigured
// instance.
const {
  providers: setupProviders,
  models: setupModels,
  apiKeys: setupApiKeys,
  sampleModel,
  loading: setupLoading,
  error: setupError,
  needsSetup,
  refresh: refreshSetup,
} = useFirstRequestSetup();
const setupDismissed = ref(false);
const showSetupChecklist = computed(
  () => authStore.isAdmin && !setupDismissed.value && needsSetup.value
);

const NON_CUSTOM_PRESETS = ["24h", "today", "7d", "30d", "90d"] as const;
type NonCustomPreset = (typeof NON_CUSTOM_PRESETS)[number];
const POPOVER_PRESETS: NonCustomPreset[] = ["24h", "today", "7d", "30d", "90d"];
const DATE_ONLY_RE = /^\d{4}-\d{2}-\d{2}$/;

function isNonCustomPreset(value: unknown): value is NonCustomPreset {
  return typeof value === "string" && (NON_CUSTOM_PRESETS as readonly string[]).includes(value);
}

function firstQueryString(value: unknown): string | undefined {
  return typeof value === "string" ? value : undefined;
}

function localDatesFromWindow(window: IsoWindow) {
  const start = new Date(window.startIso);
  const end = new Date(window.endIso);
  return {
    start: today(getLocalTimeZone()).set({
      year: start.getFullYear(),
      month: start.getMonth() + 1,
      day: start.getDate(),
    }),
    end: today(getLocalTimeZone()).set({
      year: end.getFullYear(),
      month: end.getMonth() + 1,
      day: end.getDate(),
    }),
  };
}

// Date range state: `windowIso` is the single source of truth for API bounds;
// `dateRange`/`tempDateRange` only mirror calendar selection in the popover.
const windowIso = ref<IsoWindow>(presetToIsoWindow("24h"));
const presetSelected = ref<UsagePreset>("24h");
const initialCalendar = localDatesFromWindow(windowIso.value);
const dateRange = ref({ ...initialCalendar }) as Ref<DateRange>;
const tempDateRange = ref({ ...initialCalendar }) as Ref<DateRange>;
const isDatePickerOpen = ref(false);

watch(isDatePickerOpen, (open) => {
  if (open) {
    tempDateRange.value = { start: dateRange.value.start, end: dateRange.value.end };
  }
});

function formatDateValue(date: { year: number; month: number; day: number } | undefined): string {
  if (!date) return "";
  const year = date.year;
  const month = String(date.month).padStart(2, "0");
  const day = String(date.day).padStart(2, "0");
  return `${year}-${month}-${day}`;
}

const dateRangeLabel = computed(() => {
  switch (presetSelected.value) {
    case "24h":
      return t("home.last24Hours");
    case "today":
      return t("home.todayLabel");
    case "7d":
      return t("home.last7Days");
    case "30d":
      return t("home.last30Days");
    case "90d":
      return t("home.last90Days");
    default: {
      const startStr = formatDateValue(dateRange.value.start);
      const endStr = formatDateValue(dateRange.value.end);
      if (startStr && startStr === endStr) return startStr;
      if (startStr && endStr) return `${startStr} - ${endStr}`;
      return t("home.dateRange");
    }
  }
});

const customRangeDirty = computed(() => {
  if (formatDateValue(tempDateRange.value.start) !== formatDateValue(dateRange.value.start)) {
    return true;
  }
  return formatDateValue(tempDateRange.value.end) !== formatDateValue(dateRange.value.end);
});

// Usage stats data
const usageStats = ref<UsageStatsResponse | null>(null);
const isLoadingUsage = ref(false);
const usageError = ref<string | null>(null);
const staleDataError = ref<string | null>(null);
const hourlyError = ref(false);

// Model drill-down filter. `null` = all models. `availableModels` persists
// across fetches so the dropdown doesn't collapse to the selected model when
// the dashboard data is filtered down to it.
const ALL_MODELS = "__all__";
const selectedModel = ref<string | null>(null);
const availableModels = ref<Array<{ model: string; provider: string }>>([]);
const catalogModels = ref<Array<{ model: string; provider: string }>>([]);

// Union of configured catalog models and models seen in fetched windows, so
// models with no traffic in the selected window remain selectable.
const allKnownModels = computed<Array<{ model: string; provider: string }>>(() => {
  const merged = new Map<string, string>();
  for (const m of [...availableModels.value, ...catalogModels.value]) {
    if (!merged.has(m.model) || (m.provider && !merged.get(m.model))) {
      merged.set(m.model, m.provider);
    }
  }
  return [...merged.entries()]
    .map(([model, provider]) => ({ model, provider }))
    .sort((a, b) => a.model.localeCompare(b.model));
});

const modelIcons = computed(
  () =>
    new Map(
      allKnownModels.value.map((m) => [m.model, modelIcon({ name: m.model, provider: m.provider })])
    )
);

const providerIcons = computed(
  () =>
    new Map(
      (usageStats.value?.by_provider ?? []).map((p) => [
        p.provider,
        providerIcon({ name: p.provider }),
      ])
    )
);

const modelOptions = computed(() => [
  { value: ALL_MODELS, model: null as string | null },
  ...allKnownModels.value.map((entry) => ({ value: entry.model, model: entry.model })),
]);

async function loadCatalogModels() {
  try {
    const models = await modelStore.fetchModels();
    catalogModels.value = models.map((m) => ({
      model: m.name,
      provider: m.providers?.[0]?.provider_name ?? "",
    }));
  } catch {
    // Catalog fetch is best-effort: non-admins or offline catalog still get traffic models.
  }
}

const hourlyBuckets = ref<HourlyUsageBucket[]>([]);

const useHourlyGranularity = computed(
  () => windowSpanHours(windowIso.value.startIso, windowIso.value.endIso) <= 36
);

const hasBreakdown = computed(
  () =>
    (usageStats.value?.by_provider?.length ?? 0) > 0 ||
    (usageStats.value?.by_model?.length ?? 0) > 0
);

const isEmptyRange = computed(
  () => (usageStats.value?.summary.total_requests ?? 0) === 0 && !hasBreakdown.value
);

const sortedByProvider = computed(() =>
  [...(usageStats.value?.by_provider ?? [])].sort(
    (a, b) => b.requests - a.requests || b.cost - a.cost
  )
);

const fallbackCount = computed(() => usageStats.value?.summary.fallback_requests ?? 0);

const unrecordedErrorRequests = computed(() => {
  const summary = usageStats.value?.summary;
  if (!summary) return 0;
  const recorded = summary.recorded_requests ?? 0;
  return recorded > 0 && recorded < summary.total_requests ? summary.total_requests - recorded : 0;
});

const tokenBreakdownBuckets = computed<HourlyUsageBucket[]>(() => {
  if (useHourlyGranularity.value) return hourlyBuckets.value;
  return (usageStats.value?.daily_usage ?? []).map((day) => ({
    bucket: day.date,
    requests: day.requests,
    cost: day.cost,
    input_tokens: day.input_tokens,
    output_tokens: day.output_tokens,
    cache_creation_tokens: day.cache_creation_tokens,
    cache_read_tokens: day.cache_read_tokens,
    cached_prompt_tokens: day.cached_prompt_tokens,
  }));
});

const emptyPrimaryAction = computed(() => {
  if (selectedModel.value !== null) {
    return { label: t("home.clearModelFilter"), run: () => selectModel(null) };
  }
  if (presetSelected.value !== "30d") {
    return { label: t("home.showLast30Days"), run: () => selectPreset("30d") };
  }
  return { label: t("home.showLast90Days"), run: () => selectPreset("90d") };
});

const usageRequests = useRequestSequence();

async function fetchHourlyUsage(sequence: number) {
  if (!useHourlyGranularity.value) {
    hourlyBuckets.value = [];
    hourlyError.value = false;
    return;
  }
  try {
    const response = await logsApi.getHourlyUsage({
      start_date: windowIso.value.startIso,
      end_date: windowIso.value.endIso,
      model: selectedModel.value ?? undefined,
      tz_offset_minutes: localTzOffsetMinutes(),
    });
    if (!usageRequests.isLatest(sequence)) return;
    hourlyBuckets.value = response.buckets;
    hourlyError.value = false;
  } catch (error) {
    if (!usageRequests.isLatest(sequence)) return;
    console.error("Failed to fetch hourly usage:", error);
    hourlyBuckets.value = [];
    hourlyError.value = true;
  }
}

async function fetchUsageStats() {
  const sequence = usageRequests.begin();
  try {
    isLoadingUsage.value = true;
    usageError.value = null;
    staleDataError.value = null;
    hourlyError.value = false;

    const [stats] = await Promise.all([
      logsApi.getUsageStats({
        start_date: windowIso.value.startIso,
        end_date: windowIso.value.endIso,
        model: selectedModel.value ?? undefined,
        tz_offset_minutes: localTzOffsetMinutes(),
      }),
      fetchHourlyUsage(sequence),
    ]);
    if (!usageRequests.isLatest(sequence)) return;
    usageStats.value = stats;

    const merged = new Map(availableModels.value.map((m) => [m.model, m.provider]));
    for (const item of stats.by_model) {
      if (!merged.has(item.model)) merged.set(item.model, item.provider);
    }
    availableModels.value = [...merged.entries()]
      .map(([model, provider]) => ({ model, provider }))
      .sort((a, b) => a.model.localeCompare(b.model));
  } catch (error) {
    if (!usageRequests.isLatest(sequence)) return;
    console.error("Failed to fetch usage stats:", error);
    const message = error instanceof Error ? error.message : t("errors.fetchFailed");
    if (usageStats.value) {
      staleDataError.value = message;
      toast.error(message);
    } else {
      usageError.value = message;
    }
  } finally {
    if (usageRequests.isLatest(sequence)) isLoadingUsage.value = false;
  }
}

function handleRetryHourly() {
  void fetchUsageStats();
}

function logsQuery(extra: Record<string, string> = {}): Record<string, string> {
  return {
    tab: "proxy",
    start_date: windowIso.value.startIso,
    end_date: windowIso.value.endIso,
    ...(selectedModel.value ? { model: selectedModel.value } : {}),
    ...extra,
  };
}

function syncQueryToUrl() {
  const nextQuery: Record<string, unknown> = { ...route.query };
  delete nextQuery.preset;
  delete nextQuery.start;
  delete nextQuery.end;
  delete nextQuery.model;

  if (presetSelected.value !== "24h") nextQuery.preset = presetSelected.value;
  if (presetSelected.value === "custom") {
    nextQuery.start = formatDateValue(dateRange.value.start);
    nextQuery.end = formatDateValue(dateRange.value.end);
  }
  if (selectedModel.value !== null) nextQuery.model = selectedModel.value;

  void router.replace({ query: nextQuery as Record<string, string> });
}

function selectModel(model: string | null) {
  selectedModel.value = model;
  syncQueryToUrl();
  void fetchUsageStats();
}

function onModelFilterChange(value: string) {
  const isSentinel =
    value === ALL_MODELS && !allKnownModels.value.some((m) => m.model === ALL_MODELS);
  const model = isSentinel ? null : value;
  if (model !== selectedModel.value) {
    selectModel(model);
  }
}

function selectPreset(preset: Exclude<UsagePreset, "custom">) {
  presetSelected.value = preset;
  windowIso.value = presetToIsoWindow(preset);
  dateRange.value = localDatesFromWindow(windowIso.value);
  tempDateRange.value = { ...dateRange.value };
  isDatePickerOpen.value = false;
  syncQueryToUrl();
  void fetchUsageStats();
}

function applyCustomRange() {
  const startStr = formatDateValue(tempDateRange.value.start);
  const endStr = formatDateValue(tempDateRange.value.end);
  if (!startStr || !endStr) return;
  windowIso.value = localDatesToIsoWindow(startStr, endStr);
  dateRange.value = { ...tempDateRange.value };
  presetSelected.value = "custom";
  isDatePickerOpen.value = false;
  syncQueryToUrl();
  void fetchUsageStats();
}

interface HydratedWindowState {
  presetSelected: UsagePreset;
  windowIso: IsoWindow;
  dateRange: DateRange;
  model: string | null;
}

function hydrateFromQuery(query: Record<string, unknown>): HydratedWindowState {
  const modelParam = firstQueryString(query.model);
  const model = modelParam && modelParam.length > 0 ? modelParam : null;

  const startParam = firstQueryString(query.start);
  const endParam = firstQueryString(query.end);
  const presetParam = firstQueryString(query.preset);

  if (
    (presetParam === "custom" || presetParam === undefined) &&
    startParam &&
    endParam &&
    DATE_ONLY_RE.test(startParam) &&
    DATE_ONLY_RE.test(endParam)
  ) {
    const iso = localDatesToIsoWindow(startParam, endParam);
    try {
      const start = parseDate(startParam);
      const end = parseDate(endParam);
      return {
        presetSelected: "custom",
        windowIso: iso,
        dateRange: { start, end },
        model,
      };
    } catch {
      // Invalid calendar date (e.g. 2026-02-30): fall through to preset/default.
    }
  }

  const preset = isNonCustomPreset(presetParam) ? presetParam : "24h";
  const iso = presetToIsoWindow(preset);
  return {
    presetSelected: preset,
    windowIso: iso,
    dateRange: localDatesFromWindow(iso),
    model,
  };
}

onMounted(() => {
  const hydrated = hydrateFromQuery(route.query as Record<string, unknown>);
  presetSelected.value = hydrated.presetSelected;
  windowIso.value = hydrated.windowIso;
  dateRange.value = hydrated.dateRange;
  tempDateRange.value = { ...hydrated.dateRange };
  selectedModel.value = hydrated.model;

  void fetchUsageStats();
  void loadCatalogModels();
  if (authStore.isAdmin) void refreshSetup();
});

watch(
  () => route.query,
  (query) => {
    const next = hydrateFromQuery(query as Record<string, unknown>);
    const nextStart = formatDateValue(next.dateRange.start);
    const nextEnd = formatDateValue(next.dateRange.end);
    if (
      next.presetSelected === presetSelected.value &&
      nextStart === formatDateValue(dateRange.value.start) &&
      nextEnd === formatDateValue(dateRange.value.end) &&
      next.model === selectedModel.value
    ) {
      return;
    }
    presetSelected.value = next.presetSelected;
    windowIso.value = next.windowIso;
    dateRange.value = next.dateRange;
    tempDateRange.value = { ...next.dateRange };
    selectedModel.value = next.model;
    void fetchUsageStats();
  }
);
</script>

<template>
  <AppLayout layoutMode="full">
    <template #header>
      <header class="config-header-bar py-4">
        <PageHeader
          :title="t('home.usageTitle')"
          :description="t('home.usageOverview')"
          :icon="BarChart3"
        >
          <template v-if="!showSetupChecklist" #actions>
            <Select
              :model-value="selectedModel ?? ALL_MODELS"
              @update:model-value="onModelFilterChange($event as string)"
            >
              <SelectTrigger
                :aria-label="t('home.filterByModel')"
                :class="[HEADER_CHIP_CLASS, 'flex min-w-0 items-center']"
              >
                <div class="flex items-center gap-2 min-w-0">
                  <BrandMark
                    v-if="!selectedModel"
                    size="xs"
                    :icon="null"
                    :label="t('home.allModels')"
                  >
                    <Layers class="w-2.5 h-2.5 text-muted-foreground" />
                  </BrandMark>
                  <BrandMark
                    v-else
                    size="xs"
                    :icon="modelIcons.get(selectedModel) ?? null"
                    :label="selectedModel ?? t('home.allModels')"
                  />
                  <span
                    class="truncate min-w-0 max-w-[200px]"
                    :class="selectedModel ? 'font-mono text-[11px] font-medium' : 'text-sm'"
                  >
                    {{ selectedModel ?? t("home.allModels") }}
                  </span>
                </div>
              </SelectTrigger>
              <SelectContent class="min-w-64 max-h-72">
                <SelectItem
                  v-for="option in modelOptions"
                  :key="option.value"
                  :value="option.value"
                  class="rounded-sm"
                >
                  <div class="flex items-center gap-2.5 min-w-0 w-full py-0.5">
                    <BrandMark
                      v-if="!option.model"
                      size="xs"
                      :icon="null"
                      :label="t('home.allModels')"
                    >
                      <Layers class="w-2.5 h-2.5 text-muted-foreground" />
                    </BrandMark>
                    <BrandMark
                      v-else
                      size="xs"
                      :icon="modelIcons.get(option.model) ?? null"
                      :label="option.model ?? t('home.allModels')"
                    />
                    <span
                      class="min-w-0 truncate leading-none"
                      :class="
                        option.model
                          ? 'max-w-[40vw] sm:max-w-[250px] text-[11px] font-mono text-foreground'
                          : 'text-sm'
                      "
                      :title="option.model ?? undefined"
                    >
                      {{ option.model ?? t("home.allModels") }}
                    </span>
                  </div>
                </SelectItem>
              </SelectContent>
            </Select>
            <Popover v-model:open="isDatePickerOpen">
              <PopoverTrigger as-child>
                <button
                  type="button"
                  :class="[HEADER_CHIP_CLASS, 'touch-target flex w-fit items-center text-left']"
                >
                  <span class="flex min-w-0 items-center gap-2">
                    <Loader2 v-if="isLoadingUsage && usageStats" class="h-4 w-4 animate-spin" />
                    <CalendarIcon v-else class="h-4 w-4" />
                    <span class="truncate">{{ dateRangeLabel }}</span>
                  </span>
                </button>
              </PopoverTrigger>
              <PopoverContent class="w-[min(92vw,620px)] sm:w-[620px] p-0" align="end">
                <div class="flex flex-col gap-4 p-4">
                  <div
                    role="group"
                    :aria-label="t('home.dateRange')"
                    class="grid grid-cols-2 gap-1.5 sm:grid-cols-5"
                  >
                    <button
                      v-for="preset in POPOVER_PRESETS"
                      :key="preset"
                      type="button"
                      :aria-pressed="presetSelected === preset"
                      :class="[
                        'rounded-md border px-2.5 py-1.5 text-xs transition-colors focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50',
                        presetSelected === preset
                          ? SELECTED_CLASS
                          : 'border-border/60 bg-transparent text-foreground hover:bg-muted/40',
                      ]"
                      @click="selectPreset(preset)"
                    >
                      {{
                        preset === "24h"
                          ? t("home.last24Hours")
                          : preset === "today"
                            ? t("home.todayLabel")
                            : preset === "7d"
                              ? t("home.last7Days")
                              : preset === "30d"
                                ? t("home.last30Days")
                                : t("home.last90Days")
                      }}
                    </button>
                  </div>

                  <Separator />

                  <p v-if="customRangeDirty" class="text-xs text-muted-foreground">
                    {{ t("home.customRangeHint") }}
                  </p>

                  <RangeCalendar
                    v-model="tempDateRange"
                    :number-of-months="windowWidth >= 640 ? 2 : 1"
                    paged-navigation
                    disable-days-outside-current-view
                    :locale="locale"
                    :calendar-label="t('home.dateRange')"
                    :aria-label="t('home.dateRange')"
                    class="rounded-md border"
                  />

                  <div class="flex gap-2">
                    <Button variant="outline" class="flex-1" @click="isDatePickerOpen = false">
                      {{ t("common.cancel") }}
                    </Button>
                    <Button
                      class="flex-1"
                      :disabled="!tempDateRange.start || !tempDateRange.end"
                      @click="applyCustomRange"
                    >
                      {{ t("home.apply") }}
                    </Button>
                  </div>
                </div>
              </PopoverContent>
            </Popover>
          </template>
        </PageHeader>
      </header>
    </template>

    <div class="config-content">
      <FirstRequestChecklist
        v-if="showSetupChecklist"
        :providers="setupProviders"
        :models="setupModels"
        :api-keys="setupApiKeys"
        :sample-model="sampleModel"
        :loading="setupLoading"
        :error="setupError"
        @refresh="refreshSetup"
        @dismiss="setupDismissed = true"
      />

      <div v-else-if="isLoadingUsage && !usageStats" class="h-full overflow-y-auto animate-fade-in">
        <DashboardSkeleton />
      </div>

      <template v-else-if="usageStats">
        <div v-if="isEmptyRange" class="config-scroll">
          <div class="flex min-h-full flex-col space-y-4 py-6">
            <div v-if="authStore.isAdmin" class="flex-none px-4 sm:px-6">
              <ProviderQuotaSummaryStrip />
            </div>
            <div class="flex flex-1 flex-col justify-center">
              <EmptyState
                :icon="BarChart3"
                :text="t('home.emptyRangeForLabel', { range: dateRangeLabel })"
                :aria-label="t('home.emptyRangeForLabel', { range: dateRangeLabel })"
              >
                <div class="mt-2 flex flex-wrap items-center justify-center gap-3">
                  <Button variant="default" size="sm" @click="emptyPrimaryAction.run()">
                    {{ emptyPrimaryAction.label }}
                  </Button>
                  <Button variant="outline" size="sm" as-child>
                    <router-link :to="{ path: '/logs' }">{{
                      t("home.viewRequestLogs")
                    }}</router-link>
                  </Button>
                </div>
              </EmptyState>
            </div>
          </div>
        </div>

        <div v-else class="config-scroll" :aria-busy="isLoadingUsage">
          <div
            v-if="isLoadingUsage"
            class="sticky top-0 z-10 h-0.5 w-full overflow-hidden bg-primary/15"
          >
            <div class="h-full w-1/3 animate-pulse bg-primary" />
          </div>
          <div class="sr-only" role="status" aria-live="polite">
            {{
              isLoadingUsage
                ? t("home.updatingUsage")
                : t("home.updatedUsageForRange", { range: dateRangeLabel })
            }}
          </div>

          <div
            class="flex min-h-full flex-col space-y-4 pb-6 transition-opacity stagger-fast"
            :class="{ 'opacity-70': isLoadingUsage }"
          >
            <div
              v-if="selectedModel !== null"
              class="flex flex-none flex-wrap items-center gap-2 px-4 sm:px-6"
            >
              <div
                :class="[
                  'inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs',
                  SELECTED_CLASS,
                ]"
              >
                <i18n-t keypath="home.filteringByModel" tag="span">
                  <template #model>
                    <span class="font-mono font-medium">{{ selectedModel }}</span>
                  </template>
                </i18n-t>
                <button
                  type="button"
                  class="inline-flex min-h-6 items-center gap-1 rounded-full px-1.5 hover:bg-primary/20 focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
                  :aria-label="t('home.clearModelFilter')"
                  @click="selectModel(null)"
                >
                  <X class="h-3 w-3" aria-hidden="true" />
                  <span>{{ t("home.clearModelFilter") }}</span>
                </button>
              </div>
            </div>

            <div
              v-if="staleDataError"
              role="status"
              class="flex flex-none flex-wrap items-center justify-between gap-2 rounded-md border border-status-warning/30 bg-status-warning/15 px-3 py-2 text-xs text-status-warning mx-4 sm:mx-6"
            >
              <span>{{ t("home.staleDataWarning") }}</span>
              <Button variant="outline" size="sm" @click="fetchUsageStats">
                {{ t("common.retry") }}
              </Button>
            </div>

            <UsageMetricStrip
              class="flex-none"
              :summary="usageStats.summary"
              :by-provider="usageStats.by_provider"
              :start-date="windowIso.startIso"
              :end-date="windowIso.endIso"
              :model="selectedModel"
            />

            <p
              v-if="unrecordedErrorRequests > 0"
              class="flex flex-none flex-wrap items-center gap-x-2 gap-y-1 px-4 text-xs text-muted-foreground sm:px-6"
            >
              <span>{{ t("home.unrecordedRequestsNote", { n: unrecordedErrorRequests }) }}</span>
              <router-link
                :to="{
                  path: '/logs',
                  query: logsQuery({ status_code_from: '400', status_code_to: '599' }),
                }"
                class="inline-flex items-center gap-1 rounded text-primary-ink underline decoration-border underline-offset-4 hover:decoration-current focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
              >
                <span>{{ t("home.viewErrors") }}</span>
                <span aria-hidden="true">→</span>
              </router-link>
            </p>

            <div
              v-if="sortedByProvider.length > 0"
              class="flex flex-none flex-wrap items-center justify-between gap-2 px-4 sm:px-6 text-xs"
            >
              <div class="flex flex-wrap items-center gap-1.5 min-w-0">
                <span
                  class="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground mr-1"
                >
                  {{ t("labels.provider") }}
                </span>
                <router-link
                  v-for="p in sortedByProvider.slice(0, 6)"
                  :key="p.provider"
                  :to="{ path: '/logs', query: logsQuery({ provider: p.provider }) }"
                  :title="t('home.viewProviderLogs', { provider: p.provider })"
                  class="inline-flex touch-target items-center gap-1.5 rounded-full border border-border/65 bg-card/85 px-2.5 py-1 max-sm:min-h-11 max-sm:px-3 font-mono text-xs text-foreground transition-colors hover:border-primary/50 hover:bg-card focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
                >
                  <BrandMark
                    size="xs"
                    :icon="providerIcons.get(p.provider) ?? null"
                    :label="p.provider"
                  />
                  <span>{{ p.provider }}</span>
                  <span class="text-muted-foreground tabular-nums">{{
                    formatNumberWithSuffix(p.requests)
                  }}</span>
                </router-link>
                <a
                  v-if="sortedByProvider.length > 6"
                  href="#provider-breakdown"
                  :title="t('home.moreProviders')"
                  class="inline-flex touch-target items-center rounded-full border border-border/65 bg-card/85 px-2.5 py-1 font-mono text-xs text-muted-foreground transition-colors hover:border-primary/50 hover:text-foreground focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
                >
                  +{{ sortedByProvider.length - 6 }}
                </a>
              </div>
              <router-link
                :to="{ path: '/logs', query: logsQuery({ had_fallback: 'true' }) }"
                :class="[
                  'inline-flex touch-target items-center gap-1.5 rounded-full border px-2.5 py-1 max-sm:min-h-11 max-sm:px-3 font-mono text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50',
                  fallbackCount > 0
                    ? 'border-corridor-magenta/40 bg-corridor-magenta/10 text-corridor-magenta hover:bg-corridor-magenta/20'
                    : 'border-border/65 bg-card/85 text-muted-foreground hover:border-border hover:text-foreground',
                ]"
              >
                <span>{{ t("home.fallbackWithCount", { n: fallbackCount }) }}</span>
                <span aria-hidden="true">→</span>
              </router-link>
            </div>

            <div v-if="authStore.isAdmin" class="flex-none px-4 sm:px-6">
              <ProviderQuotaSummaryStrip />
            </div>

            <div class="grid flex-none grid-cols-1 lg:grid-cols-2 gap-4 px-4 sm:px-6 items-start">
              <TokenBreakdownChart
                :buckets="tokenBreakdownBuckets"
                :granularity="useHourlyGranularity ? 'hour' : 'day'"
                :load-error="hourlyError"
                @retry="handleRetryHourly"
              />
              <UsageTrendsChart
                :daily-usage="usageStats.daily_usage"
                :hourly-buckets="hourlyBuckets"
                :granularity="useHourlyGranularity ? 'hour' : 'day'"
                :load-error="hourlyError && useHourlyGranularity"
                @retry="handleRetryHourly"
              />
            </div>

            <div
              id="provider-breakdown"
              class="grid grid-cols-1 md:grid-cols-2 items-start gap-4 px-4 sm:px-6"
              :class="hasBreakdown && selectedModel === null ? 'lg:flex-1 lg:min-h-90' : ''"
            >
              <UsageByProvider
                :by-provider="usageStats.by_provider"
                :start-date="windowIso.startIso"
                :end-date="windowIso.endIso"
                :model="selectedModel"
              />
              <UsageByModel
                :by-model="usageStats.by_model"
                :selected-model="selectedModel"
                @select="selectModel"
              />
            </div>
          </div>
        </div>
      </template>

      <div v-else-if="usageError" class="h-full flex items-center justify-center py-20">
        <EmptyState
          :text="usageError"
          :aria-label="t('common.error')"
          :show-retry="true"
          @retry="fetchUsageStats"
        />
      </div>

      <div v-else class="h-full flex items-center justify-center py-20">
        <EmptyState
          :icon="BarChart3"
          :text="t('home.emptyStateTitle')"
          :show-cta="true"
          :cta-text="t('home.emptyStateAction')"
          :cta-icon="Settings"
          @click="router.push({ name: 'providers' })"
        >
          <template #description>
            <p class="text-muted-foreground text-sm max-w-md">
              {{ t("home.emptyStateDescription") }}
            </p>
          </template>
        </EmptyState>
      </div>
    </div>
  </AppLayout>
</template>
