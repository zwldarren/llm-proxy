<script setup lang="ts">
import { getLocalTimeZone, today } from "@internationalized/date";
import { BarChart3, CalendarIcon, Layers, Loader2, Settings } from "@lucide/vue";
import { toast } from "vue-sonner";
import { computed, onMounted, ref, watch, type Ref } from "vue";
import { useWindowSize } from "@vueuse/core";

const { width: windowWidth } = useWindowSize();
import { useI18n } from "vue-i18n";
import { useRouter } from "vue-router";
import PageHeader from "@/components/common/PageHeader.vue";
import BrandMark from "@/components/common/BrandMark.vue";
import { Button } from "@/components/ui/button";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { RangeCalendar } from "@/components/ui/range-calendar";
import { Separator } from "@/components/ui/separator";
import EmptyState from "@/components/common/EmptyState.vue";
import DashboardSkeleton from "@/components/common/DashboardSkeleton.vue";
import { Select, SelectContent, SelectItem, SelectTrigger } from "@/components/ui/select";
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control";
import {
  UsageByModel,
  UsageByProvider,
  UsageTrendsChart,
  UsageMetricStrip,
  TokenBreakdownChart,
} from "@/components/usage";
import FirstRequestChecklist from "@/components/usage/FirstRequestChecklist.vue";
import { useFirstRequestSetup } from "@/composables/useFirstRequestSetup";
import { useRequestSequence } from "@/composables/useRequestSequence";
import { useAuthStore } from "@/stores/auth";
import { HEADER_CHIP_CLASS } from "@/lib/controlMetric";
import { logsApi } from "@/services/api/logs";
import { modelIcon, providerIcon } from "@/utils/icons";
import type { HourlyUsageBucket, UsageStatsResponse } from "@/types/schemas";
import type { DateRange } from "reka-ui";

const { t } = useI18n();
const router = useRouter();
const authStore = useAuthStore();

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

// Date range state
type PresetType = "24h" | "7d" | "30d" | "90d" | "custom";
const presetSelected = ref<PresetType>("24h");
const now = today(getLocalTimeZone());
const dateRange = ref({
  start: now,
  end: now,
}) as Ref<DateRange>;
const tempDateRange = ref({ start: now, end: now }) as Ref<DateRange>;
const isDatePickerOpen = ref(false);

watch(isDatePickerOpen, (open) => {
  if (open) {
    tempDateRange.value = { start: dateRange.value.start, end: dateRange.value.end };
  }
});

// Computed date range label for display
const dateRangeLabel = computed(() => {
  if (presetSelected.value === "24h") return t("home.last24Hours");
  if (presetSelected.value === "7d") return t("home.last7Days");
  if (presetSelected.value === "30d") return t("home.last30Days");
  if (presetSelected.value === "90d") return t("home.last90Days");
  if (dateRange.value.start && dateRange.value.end) {
    const startStr = formatDateValue(dateRange.value.start);
    const endStr = formatDateValue(dateRange.value.end);
    return `${startStr} - ${endStr}`;
  }
  return t("home.dateRange");
});

// Helper to format DateValue to YYYY-MM-DD string
function formatDateValue(date: { year: number; month: number; day: number } | undefined): string {
  if (!date) return "";
  const year = date.year;
  const month = String(date.month).padStart(2, "0");
  const day = String(date.day).padStart(2, "0");
  return `${year}-${month}-${day}`;
}

// Helper to calculate date range based on preset
function getPresetDates(preset: PresetType) {
  const now = today(getLocalTimeZone());
  let days: number;

  switch (preset) {
    case "24h":
      // "Last 24 hours" at day granularity = today; the hourly token
      // breakdown chart is what makes this preset useful.
      return { start: now, end: now };
    case "7d":
      days = 7;
      break;
    case "30d":
      days = 30;
      break;
    case "90d":
      days = 90;
      break;
    default:
      days = 7;
  }
  return {
    start: now.subtract({ days: days - 1 }),
    end: now,
  };
}

// Usage stats data
const usageStats = ref<UsageStatsResponse | null>(null);
const isLoadingUsage = ref(false);
const usageError = ref<string | null>(null);

// Model drill-down filter. `null` = all models. `availableModels` persists
// across fetches so the dropdown doesn't collapse to the selected model when
// the dashboard data is filtered down to it.
const ALL_MODELS = "__all__";
const selectedModel = ref<string | null>(null);
const availableModels = ref<Array<{ model: string; provider: string }>>([]);

// Icon resolution as in the Chat page model selector: model-name match first,
// provider mark as fallback (usage rows always carry a provider). Built once
// per model list — resolving it per option per render is wasted work.
const modelIcons = computed(
  () =>
    new Map(
      availableModels.value.map((m) => [
        m.model,
        modelIcon({ name: m.model, provider: m.provider }),
      ])
    )
);

// Corridor chips use the same provider identity as UsageByProvider rows, so an
// operator scanning provider → logs sees one mark per provider, not a generic
// cobalt dot that says nothing.
const providerIcons = computed(
  () =>
    new Map(
      (usageStats.value?.by_provider ?? []).map((p) => [
        p.provider,
        providerIcon({ name: p.provider }),
      ])
    )
);

/** Select options: the "all models" sentinel, then every known model. */
const modelOptions = computed(() => [
  { value: ALL_MODELS, model: null as string | null },
  ...availableModels.value.map((entry) => ({ value: entry.model, model: entry.model })),
]);

// Hourly token breakdown — only fetched for short ranges where an hour axis
// is readable; longer ranges fall back to the daily buckets already present
// in the usage-stats response.
const hourlyBuckets = ref<HourlyUsageBucket[]>([]);

const useHourlyGranularity = computed(() => {
  const start = formatDateValue(dateRange.value.start);
  const end = formatDateValue(dateRange.value.end);
  if (!start || !end) return false;
  const days = (Date.parse(end) - Date.parse(start)) / 86_400_000;
  return days <= 2;
});

// The dashboard shell renders whenever a summary exists, even for a range with
// no provider or model rows. Reserving a 360px minimum for that row in that case
// left a viewport-wide band holding one line of "No usage data in this range".
const hasBreakdown = computed(
  () =>
    (usageStats.value?.by_provider?.length ?? 0) > 0 ||
    (usageStats.value?.by_model?.length ?? 0) > 0
);

// A range with zero requests and no provider/model rows would otherwise render
// four separate empty panels with no way onward; collapse them into one state
// that offers a wider range and the raw log history.
const isEmptyRange = computed(
  () => (usageStats.value?.summary.total_requests ?? 0) === 0 && !hasBreakdown.value
);

const tokenBreakdownBuckets = computed<HourlyUsageBucket[]>(() => {
  if (useHourlyGranularity.value) return hourlyBuckets.value;
  // Daily buckets feed the same chart; only the key and the granularity differ.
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

/**
 * Guards against a slow response from an earlier range landing on top of a
 * newer one: two preset clicks in quick succession used to be a race, and the
 * loser could repaint the dashboard with the range the operator had left.
 */
const usageRequests = useRequestSequence();

async function fetchHourlyUsage(sequence: number) {
  if (!useHourlyGranularity.value) {
    hourlyBuckets.value = [];
    return;
  }
  try {
    const response = await logsApi.getHourlyUsage({
      start_date: formatDateValue(dateRange.value.start),
      end_date: formatDateValue(dateRange.value.end),
      model: selectedModel.value ?? undefined,
    });
    if (!usageRequests.isLatest(sequence)) return;
    hourlyBuckets.value = response.buckets;
  } catch (error) {
    if (!usageRequests.isLatest(sequence)) return;
    // Non-fatal: the breakdown chart degrades to the empty state.
    console.error("Failed to fetch hourly usage:", error);
    hourlyBuckets.value = [];
  }
}

function selectModel(model: string | null) {
  selectedModel.value = model;
  fetchUsageStats();
}

function onModelFilterChange(value: string) {
  // The sentinel only means "all models" while no real model carries that id,
  // so a provider model named exactly ALL_MODELS stays selectable.
  const isSentinel =
    value === ALL_MODELS && !availableModels.value.some((m) => m.model === ALL_MODELS);
  const model = isSentinel ? null : value;
  if (model !== selectedModel.value) {
    selectModel(model);
  }
}

async function fetchUsageStats() {
  const sequence = usageRequests.begin();
  try {
    isLoadingUsage.value = true;
    usageError.value = null;

    const start_date = formatDateValue(dateRange.value.start);
    const end_date = formatDateValue(dateRange.value.end);

    const [stats] = await Promise.all([
      logsApi.getUsageStats({
        start_date,
        end_date,
        model: selectedModel.value ?? undefined,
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
    // Background refresh: when stale data is already on screen, keep the panel
    // and report the failure as a toast instead of nuking the dashboard.
    if (usageStats.value) {
      toast.error(message);
    } else {
      usageError.value = message;
    }
  } finally {
    if (usageRequests.isLatest(sequence)) isLoadingUsage.value = false;
  }
}

// Handle preset selection
function selectPreset(preset: PresetType) {
  presetSelected.value = preset;
  dateRange.value = getPresetDates(preset);
  isDatePickerOpen.value = false;
  fetchUsageStats();
}

// Apply custom date range
function applyCustomRange() {
  if (tempDateRange.value.start && tempDateRange.value.end) {
    dateRange.value = { start: tempDateRange.value.start, end: tempDateRange.value.end };
    presetSelected.value = "custom";
    isDatePickerOpen.value = false;
    fetchUsageStats();
  }
}

onMounted(() => {
  fetchUsageStats();
  // Only admins can complete the setup steps (providers, models, keys).
  if (authStore.isAdmin) void refreshSetup();
});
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
            <!-- Model filter — the shared header chip, the same surface as the
                 Chat and Images model pickers. Side by side with the date-range
                 trigger below it must not read as a different kind of control. -->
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
                  <!-- Model IDs stay mono (data); the "All Models" UI label uses
                       the body font so it matches the date-range button. -->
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
                    <!-- Model IDs stay mono (data); the "All Models" label uses
                         the body font so it matches the date-range button. -->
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
                <!-- A chip, not a `<Button>`: a button size brings its own
                     `has-[>svg]:px-3` and `hover:text-accent-foreground`, both
                     of which out-specify the chip and left this 2px wider than
                     the model picker beside it. -->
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
                  <SegmentedControl fill :aria-label="t('home.dateRange')">
                    <SegmentedControlItem
                      :active="presetSelected === '24h'"
                      class="text-xs"
                      @click="selectPreset('24h')"
                    >
                      {{ t("home.last24Hours") }}
                    </SegmentedControlItem>
                    <SegmentedControlItem
                      :active="presetSelected === '7d'"
                      class="text-xs"
                      @click="selectPreset('7d')"
                    >
                      {{ t("home.last7Days") }}
                    </SegmentedControlItem>
                    <SegmentedControlItem
                      :active="presetSelected === '30d'"
                      class="text-xs"
                      @click="selectPreset('30d')"
                    >
                      {{ t("home.last30Days") }}
                    </SegmentedControlItem>
                    <SegmentedControlItem
                      :active="presetSelected === '90d'"
                      class="text-xs"
                      @click="selectPreset('90d')"
                    >
                      {{ t("home.last90Days") }}
                    </SegmentedControlItem>
                  </SegmentedControl>

                  <Separator />

                  <RangeCalendar
                    v-model="tempDateRange"
                    :number-of-months="windowWidth >= 640 ? 2 : 1"
                    class="rounded-md border"
                  />

                  <Button
                    class="w-full"
                    :disabled="!tempDateRange.start || !tempDateRange.end"
                    @click="applyCustomRange"
                  >
                    {{ t("home.apply") }}
                  </Button>
                </div>
              </PopoverContent>
            </Popover>
          </template>
        </PageHeader>
      </header>
    </template>

    <div class="config-content">
      <!-- First run: the four steps that lead to a request the proxy answered. -->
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

      <!-- Loading (initial load only — refreshes keep the panel on screen so
           values crossfade in place instead of the dashboard snapping away).
           The skeleton mirrors the dashboard geometry to avoid a layout jump. -->
      <div v-else-if="isLoadingUsage && !usageStats" class="h-full overflow-y-auto animate-fade-in">
        <DashboardSkeleton />
      </div>

      <template v-else-if="usageStats">
        <!-- The dashboard fills the content area instead of leaving a dead band
             under the last row on a tall window: the metric strip and the chart
             row keep their natural height, the provider/model row absorbs the
             remainder and its lists scroll inside. -->
        <div v-if="isEmptyRange" class="flex h-full items-center justify-center py-16">
          <EmptyState
            :icon="BarChart3"
            :text="t('home.emptyRangeTitle')"
            :aria-label="t('home.emptyRangeTitle')"
          >
            <div class="mt-2 flex flex-wrap items-center justify-center gap-3">
              <Button variant="default" size="sm" @click="selectPreset('30d')">
                {{ t("home.showLast30Days") }}
              </Button>
              <Button variant="outline" size="sm" as-child>
                <router-link :to="{ path: '/logs' }">{{ t("home.viewRequestLogs") }}</router-link>
              </Button>
            </div>
          </EmptyState>
        </div>

        <div v-else class="config-scroll">
          <div class="flex min-h-full flex-col space-y-4 pb-6 stagger-fast">
            <UsageMetricStrip
              class="flex-none"
              :summary="usageStats.summary"
              :by-provider="usageStats.by_provider"
            />

            <!-- Flight-Plate horizontal route-corridor summary -->
            <div
              v-if="usageStats.by_provider.length > 0"
              class="flex flex-none flex-wrap items-center justify-between gap-2 px-4 sm:px-6 text-xs"
            >
              <div class="flex flex-wrap items-center gap-1.5 min-w-0">
                <span
                  class="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground mr-1"
                >
                  {{ t("labels.provider") }}
                </span>
                <router-link
                  v-for="p in usageStats.by_provider.slice(0, 6)"
                  :key="p.provider"
                  :to="{ path: '/logs', query: { tab: 'proxy', provider: p.provider } }"
                  :title="t('home.viewProviderLogs', { provider: p.provider })"
                  class="inline-flex touch-target items-center gap-1.5 rounded-full border border-border/65 bg-card/85 px-2.5 py-1 max-sm:min-h-11 max-sm:px-3 font-mono text-xs text-foreground transition-colors hover:border-primary/50 hover:bg-card focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-foreground focus-visible:ring-offset-0"
                >
                  <BrandMark
                    size="xs"
                    :icon="providerIcons.get(p.provider) ?? null"
                    :label="p.provider"
                  />
                  <span class="capitalize">{{ p.provider }}</span>
                  <span class="text-muted-foreground tabular-nums">{{ p.requests }}</span>
                </router-link>
              </div>
              <router-link
                :to="{ path: '/logs', query: { tab: 'proxy', had_fallback: 'true' } }"
                class="inline-flex touch-target items-center gap-1.5 rounded-full border border-corridor-magenta/40 bg-corridor-magenta/10 px-2.5 py-1 max-sm:min-h-11 max-sm:px-3 font-mono text-xs font-medium text-corridor-magenta transition-colors hover:bg-corridor-magenta/20 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-foreground focus-visible:ring-offset-0"
              >
                <span>{{ t("home.viewFallbackLogs") }}</span>
                <span aria-hidden="true">→</span>
              </router-link>
            </div>

            <div class="grid flex-none grid-cols-1 lg:grid-cols-2 gap-4 px-4 sm:px-6 items-start">
              <TokenBreakdownChart
                :buckets="tokenBreakdownBuckets"
                :granularity="useHourlyGranularity ? 'hour' : 'day'"
              />
              <UsageTrendsChart
                :daily-usage="usageStats.daily_usage"
                :hourly-buckets="hourlyBuckets"
                :granularity="useHourlyGranularity ? 'hour' : 'day'"
              />
            </div>

            <div
              class="grid grid-cols-1 md:grid-cols-2 gap-4 px-4 sm:px-6"
              :class="hasBreakdown ? 'lg:flex-1 lg:min-h-90' : ''"
            >
              <UsageByProvider :by-provider="usageStats.by_provider" />
              <UsageByModel
                :by-model="usageStats.by_model"
                :selected-model="selectedModel"
                @select="selectModel"
              />
            </div>
          </div>
        </div>
      </template>

      <!-- Error -->
      <div v-else-if="usageError" class="h-full flex items-center justify-center py-20">
        <EmptyState
          :text="usageError"
          :aria-label="t('common.error')"
          :show-retry="true"
          @retry="fetchUsageStats"
        />
      </div>

      <!-- Empty / first-run -->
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
