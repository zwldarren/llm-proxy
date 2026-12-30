<script setup lang="ts">
import { Calendar as CalendarIcon, X } from "@lucide/vue";
import { computed, onMounted, onUnmounted, ref, watch, type Ref } from "vue";
import { useI18n } from "vue-i18n";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { RangeCalendar } from "@/components/ui/range-calendar";
import { useDebounceFn, useWindowSize } from "@vueuse/core";
import { CalendarDate, parseDate } from "@internationalized/date";
import type { DateRange } from "reka-ui";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { configApi } from "@/services/api/config";
import { apiKeysApi, type ApiKeyRead } from "@/services/api/apiKeys";
import type { LogFilter } from "@/types/schemas";

const props = defineProps<{
  filters: LogFilter;
  activeTab: "proxy" | "audit" | "mcp" | "websearch" | "judge";
}>();

// Judge rows are ordinary model calls (model, provider, API key, status), so the
// judge tab gets the proxy tab's filter set rather than the tool tabs' reduced one.
const usesProxyFilters = computed(() => props.activeTab === "proxy" || props.activeTab === "judge");

const emit = defineEmits<{
  (e: "update:filters", value: LogFilter): void;
  (e: "clear-all"): void;
}>();

const { t, locale } = useI18n();

type StatusFilter = "all" | "2xx" | "4xx" | "5xx" | "errors";
/** Fallback filter: any request / only those that fell back / only those that did not. */
type FallbackFilter = "all" | "had" | "none";

const getLocalDateString = (isoString: string | undefined): string => {
  if (!isoString) return "";
  try {
    const d = new Date(isoString);
    if (isNaN(d.getTime())) return "";
    const year = d.getFullYear();
    const month = String(d.getMonth() + 1).padStart(2, "0");
    const day = String(d.getDate()).padStart(2, "0");
    return `${year}-${month}-${day}`;
  } catch {
    return "";
  }
};

const getInitialStatusFilter = (filters: LogFilter): StatusFilter => {
  const from = filters.status_code_from;
  const to = filters.status_code_to;
  if (from === 200 && to === 299) return "2xx";
  if (from === 400 && to === 499) return "4xx";
  if (from === 500 && to === 599) return "5xx";
  if (from === 400 && to === 599) return "errors";
  return "all";
};

// Date-only strings must be built as local calendar days: `new Date("YYYY-MM-DD")`
// parses as UTC midnight and shifts the day in non-UTC timezones.
const parseLocalDate = (dateStr: string): Date | null => {
  const match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(dateStr);
  if (!match) return null;
  const date = new Date(Number(match[1]), Number(match[2]) - 1, Number(match[3]), 0, 0, 0, 0);
  return isNaN(date.getTime()) ? null : date;
};

// Individual refs for each filter field
const searchText = ref(props.filters.search ?? "");
const modelText = ref(props.filters.model ?? "");
const providerText = ref(props.filters.provider ?? "");
const userText = ref(props.filters.user ?? "");
const apiKeyText = ref(props.filters.api_key ?? "");
const startDateInput = ref(getLocalDateString(props.filters.start_date));
const endDateInput = ref(getLocalDateString(props.filters.end_date));
// Preserve exact incoming ISO instants (e.g. rolling 24h deep links from Home)
// so changing search/status does not silently widen the window to full calendar days.
const rawStartDateIso = ref<string | undefined>(props.filters.start_date);
const rawEndDateIso = ref<string | undefined>(props.filters.end_date);

const isExactBoundary = (iso: string | undefined, edge: "start" | "end"): boolean => {
  if (!iso) return false;
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return false;
  if (edge === "start") {
    return (
      d.getHours() !== 0 ||
      d.getMinutes() !== 0 ||
      d.getSeconds() !== 0 ||
      d.getMilliseconds() !== 0
    );
  }
  return (
    d.getHours() !== 23 ||
    d.getMinutes() !== 59 ||
    d.getSeconds() !== 59 ||
    d.getMilliseconds() !== 999
  );
};

const formatLocalDateTimeShort = (iso: string): string => {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "";
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
};

const { width: windowWidth } = useWindowSize();
const tempDateRange = ref({ start: undefined, end: undefined }) as Ref<DateRange>;
const isDatePickerOpen = ref(false);

// Helper to parse date string to CalendarDate
const parseToCalendarDate = (dateStr: string): CalendarDate | undefined => {
  if (!dateStr) return undefined;
  try {
    return parseDate(dateStr);
  } catch {
    return undefined;
  }
};

// Helper to format CalendarDate to date string YYYY-MM-DD
const formatCalendarDate = (
  date: { year: number; month: number; day: number } | undefined
): string => {
  if (!date) return "";
  const year = date.year;
  const month = String(date.month).padStart(2, "0");
  const day = String(date.day).padStart(2, "0");
  return `${year}-${month}-${day}`;
};

// Watch parent filter changes to sync tempDateRange
watch(
  [startDateInput, endDateInput],
  ([start, end]) => {
    tempDateRange.value = {
      start: start ? parseToCalendarDate(start) : undefined,
      end: end ? parseToCalendarDate(end) : undefined,
    };
  },
  { immediate: true }
);

// Apply button handler
const applyCustomRange = () => {
  if (tempDateRange.value.start && tempDateRange.value.end) {
    rawStartDateIso.value = undefined;
    rawEndDateIso.value = undefined;
    startDateInput.value = formatCalendarDate(tempDateRange.value.start);
    endDateInput.value = formatCalendarDate(tempDateRange.value.end);
    isDatePickerOpen.value = false;
  }
};

// Display label for Date Range Button
const dateRangeText = computed(() => {
  const exactStart = isExactBoundary(rawStartDateIso.value, "start");
  const exactEnd = isExactBoundary(rawEndDateIso.value, "end");
  if ((exactStart || exactEnd) && rawStartDateIso.value && rawEndDateIso.value) {
    return `${formatLocalDateTimeShort(rawStartDateIso.value)} — ${formatLocalDateTimeShort(rawEndDateIso.value)}`;
  }
  if (startDateInput.value && endDateInput.value) {
    return `${startDateInput.value} — ${endDateInput.value}`;
  }
  if (startDateInput.value) return `${t("logs.from")} ${startDateInput.value}`;
  if (endDateInput.value) return `${t("logs.until")} ${endDateInput.value}`;
  return t("logs.dateRange");
});

const modelsList = ref<string[]>([]);
const providersList = ref<string[]>([]);
const apiKeysList = ref<ApiKeyRead[]>([]);

onMounted(async () => {
  try {
    const [models, providers] = await Promise.all([
      configApi.getModels(),
      configApi.getProviders(),
    ]);
    modelsList.value = Array.from(new Set(models.map((m) => m.name))).sort();
    const uniqueProviders = new Set<string>();
    providers.forEach((p) => {
      if (p.name) uniqueProviders.add(p.name);
      if (p.type) uniqueProviders.add(p.type);
    });
    providersList.value = Array.from(uniqueProviders).sort();
  } catch (error) {
    console.error("Failed to load models/providers list for filters:", error);
    // Leave lists empty - user can still type in the search field
    modelsList.value = [];
    providersList.value = [];
  }
  // API keys load independently: a non-admin sees only their own keys, and a
  // failure here must not blank the model/provider lists above.
  try {
    apiKeysList.value = await apiKeysApi.getApiKeys();
  } catch (error) {
    console.error("Failed to load API keys list for filters:", error);
    apiKeysList.value = [];
  }
});

const selectedModel = computed({
  get: () => modelText.value || "all",
  set: (val) => {
    modelText.value = val === "all" ? "" : val;
  },
});

const selectedProvider = computed({
  get: () => providerText.value || "all",
  set: (val) => {
    providerText.value = val === "all" ? "" : val;
  },
});

const selectedApiKey = computed({
  get: () => apiKeyText.value || "all",
  set: (val) => {
    apiKeyText.value = val === "all" ? "" : val;
  },
});

// Status filter chips
const statusFilter = ref<StatusFilter>(getInitialStatusFilter(props.filters));

// Fallback filter: a fallback row that succeeded is a plain 2xx with no error
// text in the row, so this is the only way to list "requests where a provider
// failed first". Rows written before the column existed are unknown and match
// neither side (the backend keeps NULL distinct from 0).
const getInitialFallbackFilter = (filters: LogFilter): FallbackFilter => {
  if (filters.had_fallback === true) return "had";
  if (filters.had_fallback === false) return "none";
  return "all";
};
const fallbackFilter = ref<FallbackFilter>(getInitialFallbackFilter(props.filters));

const statusFilterOptions = [
  {
    label: "logs.filterAll",
    isI18n: true,
    value: "all" as const,
    activeClass: "bg-primary/15 text-foreground border-primary/45",
  },
  {
    label: "2xx",
    isI18n: false,
    value: "2xx" as const,
    activeClass: "bg-status-success/15 text-status-success border-status-success/30",
  },
  {
    label: "4xx",
    isI18n: false,
    value: "4xx" as const,
    activeClass: "bg-status-warning/15 text-status-warning border-status-warning/30",
  },
  {
    label: "5xx",
    isI18n: false,
    value: "5xx" as const,
    activeClass: "bg-status-error/15 text-status-error border-status-error/30",
  },
  {
    label: "4xx/5xx",
    isI18n: false,
    value: "errors" as const,
    activeClass: "bg-status-error/15 text-status-error border-status-error/30",
  },
];

// Build filter payload from current local state
const buildFilter = (): LogFilter => {
  const filter: LogFilter = {};

  filter.search = searchText.value || undefined;
  filter.model = modelText.value || undefined;
  filter.provider = providerText.value || undefined;
  filter.user = userText.value || undefined;
  filter.api_key = apiKeyText.value || undefined;

  // Only endpoint-shaped rows (proxy/judge) can fall back; a stale selection
  // must not leak into the tool tabs' filters.
  if (usesProxyFilters.value && fallbackFilter.value !== "all") {
    filter.had_fallback = fallbackFilter.value === "had";
  } else {
    filter.had_fallback = undefined;
  }

  // The trace id is set from outside this panel (the trace badge in the log
  // detail sheet, or a deep link), so it has to survive every rebuild this panel
  // does — otherwise changing any other field would silently drop it.
  filter.trace_id = props.filters.trace_id;

  if (statusFilter.value === "2xx") {
    filter.status_code_from = 200;
    filter.status_code_to = 299;
  } else if (statusFilter.value === "4xx") {
    filter.status_code_from = 400;
    filter.status_code_to = 499;
  } else if (statusFilter.value === "5xx") {
    filter.status_code_from = 500;
    filter.status_code_to = 599;
  } else if (statusFilter.value === "errors") {
    filter.status_code_from = 400;
    filter.status_code_to = 599;
  } else {
    filter.status_code_from = undefined;
    filter.status_code_to = undefined;
  }

  if (rawStartDateIso.value) {
    filter.start_date = rawStartDateIso.value;
  } else {
    const start = startDateInput.value ? parseLocalDate(startDateInput.value) : null;
    filter.start_date = start ? start.toISOString() : undefined;
  }

  if (rawEndDateIso.value) {
    filter.end_date = rawEndDateIso.value;
  } else {
    const end = endDateInput.value ? parseLocalDate(endDateInput.value) : null;
    if (end) {
      // Make end date inclusive of the entire day (up to 23:59:59.999)
      end.setHours(23, 59, 59, 999);
      filter.end_date = end.toISOString();
    } else {
      filter.end_date = undefined;
    }
  }

  return filter;
};

// Compare helper to avoid redundant emissions when synchronized from props
const isFilterEqual = (a: LogFilter, b: LogFilter) => {
  const keys: (keyof LogFilter)[] = [
    "search",
    "model",
    "provider",
    "user",
    "api_key",
    "status_code",
    "status_code_from",
    "status_code_to",
    "start_date",
    "end_date",
    "had_fallback",
    "trace_id",
  ];
  return keys.every((k) => String(a[k] ?? "") === String(b[k] ?? ""));
};

const emitFilterUpdate = () => {
  const nextFilters = buildFilter();
  if (!isFilterEqual(nextFilters, props.filters)) {
    emit("update:filters", nextFilters);
  }
};

// Text inputs are debounced so a burst of typing produces one query.
const emitDebounced = useDebounceFn(emitFilterUpdate, 300);

const emitImmediate = () => {
  emitDebounced.cancel();
  emitFilterUpdate();
};

// Enter key in search triggers immediate search
const onSearchKeydown = (e: KeyboardEvent) => {
  if (e.key === "Enter") emitImmediate();
};

// Watch text fields with debounce
watch(searchText, emitDebounced);
watch(modelText, emitDebounced);
watch(providerText, emitDebounced);
watch(userText, emitDebounced);

// Selects, status chips and date fields trigger immediately (deliberate action)
watch(apiKeyText, emitImmediate);
watch(statusFilter, emitImmediate);
watch(fallbackFilter, emitImmediate);
watch([startDateInput, endDateInput], emitImmediate);

// Sync from parent when filters are changed outside this panel (e.g. the
// API-key badge click in the table, tab-switch resets, deep links). Watching
// individual fields is required: the parent mutates one shared reactive
// object, so watching the object reference itself never fires.
watch(
  () => [
    props.filters.search,
    props.filters.model,
    props.filters.provider,
    props.filters.user,
    props.filters.api_key,
    props.filters.status_code,
    props.filters.status_code_from,
    props.filters.status_code_to,
    props.filters.start_date,
    props.filters.end_date,
    props.filters.had_fallback,
  ],
  () => {
    const newFilters = props.filters;
    if (newFilters.search !== searchText.value) searchText.value = newFilters.search ?? "";
    if (newFilters.model !== modelText.value) modelText.value = newFilters.model ?? "";
    if (newFilters.provider !== providerText.value) providerText.value = newFilters.provider ?? "";
    if (newFilters.user !== userText.value) userText.value = newFilters.user ?? "";
    if (newFilters.api_key !== apiKeyText.value) apiKeyText.value = newFilters.api_key ?? "";

    // Sync status filter
    if (newFilters.status_code_from !== undefined || newFilters.status_code_to !== undefined) {
      const from = newFilters.status_code_from;
      const to = newFilters.status_code_to;
      if (from === 200 && to === 299) statusFilter.value = "2xx";
      else if (from === 400 && to === 499) statusFilter.value = "4xx";
      else if (from === 500 && to === 599) statusFilter.value = "5xx";
      else if (from === 400 && to === 599) statusFilter.value = "errors";
      else statusFilter.value = "all";
    } else if (newFilters.status_code === undefined) {
      statusFilter.value = "all";
    }

    if (getInitialFallbackFilter(newFilters) !== fallbackFilter.value) {
      fallbackFilter.value = getInitialFallbackFilter(newFilters);
    }

    rawStartDateIso.value = newFilters.start_date;
    rawEndDateIso.value = newFilters.end_date;
    const nextStart = getLocalDateString(newFilters.start_date);
    if (nextStart !== startDateInput.value) {
      startDateInput.value = nextStart;
    }
    const nextEnd = getLocalDateString(newFilters.end_date);
    if (nextEnd !== endDateInput.value) {
      endDateInput.value = nextEnd;
    }
  }
);

const hasDateRange = computed(() => startDateInput.value || endDateInput.value);

const clearDateRange = () => {
  rawStartDateIso.value = undefined;
  rawEndDateIso.value = undefined;
  startDateInput.value = "";
  endDateInput.value = "";
  tempDateRange.value = { start: undefined, end: undefined };
};

const hasTraceFilter = computed(() => Boolean(props.filters.trace_id));

const clearTraceFilter = () => {
  emit("update:filters", { ...props.filters, trace_id: undefined });
};

// Count active filters
const activeFilterCount = computed(() => {
  let count = 0;
  if (searchText.value?.trim()) count++;
  if (statusFilter.value !== "all") count++;
  if (modelText.value?.trim()) count++;
  if (providerText.value?.trim()) count++;
  if (userText.value?.trim()) count++;
  if (apiKeyText.value?.trim()) count++;
  if (fallbackFilter.value !== "all") count++;
  if (hasTraceFilter.value) count++;
  if (startDateInput.value) count++;
  if (endDateInput.value) count++;
  return count;
});

// Clear all advanced filters inside the panel
const clearAllFilters = () => {
  searchText.value = "";
  modelText.value = "";
  providerText.value = "";
  userText.value = "";
  apiKeyText.value = "";
  statusFilter.value = "all";
  fallbackFilter.value = "all";
  clearDateRange();
  // Emit the update so parent knows filters were cleared (the trace id is the
  // parent's, not this panel's local state, so it is cleared here too).
  emit("update:filters", { ...buildFilter(), trace_id: undefined });
  emit("clear-all");
};

defineExpose({ activeFilterCount, clearAllFilters });

/**
 * The status chip strip scrolls horizontally on narrow containers and used to
 * carry a permanent right-edge fade: the last chip ("4xx/5xx") stayed dimmed by
 * 24px even on a wide screen where nothing was cut off. The mask now applies
 * only while the strip actually overflows.
 */
const statusStrip = ref<HTMLElement | null>(null);
const statusStripScrollable = ref(false);

function measureStatusStrip() {
  const el = statusStrip.value;
  statusStripScrollable.value = el !== null && el.scrollWidth > el.clientWidth + 1;
}

let statusStripObserver: ResizeObserver | null = null;

onMounted(() => {
  measureStatusStrip();
  if (statusStrip.value && typeof ResizeObserver !== "undefined") {
    statusStripObserver = new ResizeObserver(measureStatusStrip);
    statusStripObserver.observe(statusStrip.value);
  }
});

onUnmounted(() => {
  statusStripObserver?.disconnect();
  statusStripObserver = null;
  // Flush a filter edit typed just before navigation instead of dropping it.
  if (emitDebounced.isPending.value) emitDebounced.flush();
});
</script>

<template>
  <div class="w-full space-y-3 sm:space-y-4 filters-container">
    <!-- Active filters bar -->
    <div
      v-if="activeFilterCount > 0"
      class="flex items-center justify-between pb-2 border-b border-border/55"
    >
      <span class="text-xs font-medium text-muted-foreground">
        {{ t("logs.activeFilters", { count: activeFilterCount }) }}
      </span>
      <Button
        variant="ghost"
        size="sm"
        class="h-9 text-xs hover:bg-muted/50"
        @click="clearAllFilters"
      >
        {{ t("common.clearFilters") }}
      </Button>
    </div>
    <!-- Trace chip: set from the detail sheet's trace badge or a deep link -->
    <div
      v-if="hasTraceFilter"
      class="flex flex-wrap items-center gap-2 pb-2 border-b border-border/55"
    >
      <span class="text-xs font-medium text-muted-foreground">{{ t("logs.traceId") }}:</span>
      <span
        class="inline-flex items-center gap-1.5 h-8 max-w-full rounded-lg border border-border/55 bg-muted/35 pl-2.5 pr-1 font-mono text-xs text-foreground"
      >
        <span class="truncate">{{ filters.trace_id }}</span>
        <button
          type="button"
          class="flex size-6 shrink-0 items-center justify-center rounded text-muted-foreground transition-colors hover:bg-muted/70 hover:text-foreground focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-none"
          :aria-label="t('logs.clearTraceFilter')"
          @click="clearTraceFilter"
        >
          <X class="size-3.5" aria-hidden="true" />
        </button>
      </span>
    </div>
    <div class="filters-grid gap-3 sm:gap-4" :class="{ 'filters-grid-7col': usesProxyFilters }">
      <!-- Search -->
      <div class="flex flex-col">
        <label for="log-search" class="text-xs font-medium text-muted-foreground mb-1.5">{{
          t("logs.search")
        }}</label>
        <Input
          id="log-search"
          v-model="searchText"
          class="w-full min-w-0 h-10 border-border/55"
          :placeholder="t('logs.search')"
          data-log-search
          @keydown="onSearchKeydown"
        />
      </div>

      <!-- Status chips -->
      <div class="flex flex-col">
        <span id="status-filter-label" class="text-xs font-medium text-muted-foreground mb-1.5">{{
          t("logs.status")
        }}</span>
        <div
          ref="statusStrip"
          class="status-chips-scroll flex gap-1.5 w-full"
          :class="{ 'is-scrollable': statusStripScrollable }"
          role="group"
          aria-labelledby="status-filter-label"
        >
          <button
            v-for="option in statusFilterOptions"
            :key="option.value"
            @click="statusFilter = option.value"
            class="flex-1 h-10 touch-target max-sm:min-h-11 text-xs font-medium rounded-lg transition-colors cursor-pointer border flex items-center justify-center motion-safe:animate-in motion-safe:fade-in duration-200 whitespace-nowrap focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-inset focus-visible:ring-ring/50"
            :class="[
              statusFilter === option.value
                ? option.activeClass
                : 'bg-background/60 border-border/55 text-muted-foreground hover:bg-muted/50 hover:text-foreground',
            ]"
            :aria-pressed="statusFilter === option.value"
          >
            <span :class="!option.isI18n && 'font-mono tabular-nums'">{{
              option.isI18n ? t(option.label) : option.label
            }}</span>
          </button>
        </div>
      </div>

      <!-- Date range -->
      <div class="flex flex-col">
        <label id="filter-date-range" class="text-xs font-medium text-muted-foreground mb-1.5">{{
          t("logs.dateRange")
        }}</label>

        <div class="relative">
          <Popover v-model:open="isDatePickerOpen">
            <PopoverTrigger as-child>
              <Button
                variant="outline"
                class="w-full justify-start text-left font-normal px-3 pr-9 h-10 border-border/55 transition-colors"
                :class="{
                  'border-primary/45 bg-primary/15 text-foreground font-medium': hasDateRange,
                }"
                aria-labelledby="filter-date-range"
              >
                <CalendarIcon
                  class="h-4 w-4 shrink-0 text-muted-foreground/80"
                  aria-hidden="true"
                />
                <span class="truncate flex-1 text-xs font-mono">{{ dateRangeText }}</span>
              </Button>
            </PopoverTrigger>
            <PopoverContent class="w-auto p-0" align="start">
              <div class="flex flex-col gap-3 p-3">
                <RangeCalendar
                  v-model="tempDateRange"
                  :number-of-months="windowWidth >= 640 ? 2 : 1"
                  paged-navigation
                  disable-days-outside-current-view
                  :locale="locale"
                  :calendar-label="t('logs.dateRange')"
                  class="rounded-md border border-border/50"
                />
                <div class="flex gap-2">
                  <Button
                    variant="outline"
                    size="sm"
                    class="flex-1 text-xs cursor-pointer"
                    @click="clearDateRange"
                    :disabled="!hasDateRange && !tempDateRange.start && !tempDateRange.end"
                  >
                    {{ t("common.clearFilters") }}
                  </Button>
                  <Button
                    size="sm"
                    class="flex-1 text-xs cursor-pointer"
                    :disabled="!tempDateRange.start || !tempDateRange.end"
                    @click="applyCustomRange"
                  >
                    {{ t("home.apply") }}
                  </Button>
                </div>
              </div>
            </PopoverContent>
          </Popover>

          <!-- Sibling of the trigger, never a child of it: an <svg> with a click
               handler is pointer-only and announces nothing. -->
          <button
            v-if="hasDateRange"
            type="button"
            class="absolute top-1/2 right-2 flex size-6 -translate-y-1/2 items-center justify-center rounded text-muted-foreground transition-colors hover:bg-muted hover:text-foreground focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-none"
            :aria-label="t('logs.clearDateRange')"
            @click.stop="clearDateRange"
          >
            <X class="size-3.5" aria-hidden="true" />
          </button>
        </div>
      </div>

      <!-- Proxy-specific filters (judge rows carry the same columns) -->
      <template v-if="usesProxyFilters">
        <div class="flex flex-col">
          <label for="filter-model" class="text-xs font-medium text-muted-foreground mb-1.5">{{
            t("logs.model")
          }}</label>
          <Select v-model="selectedModel">
            <SelectTrigger id="filter-model" class="w-full h-10 border-border/55 cursor-pointer">
              <SelectValue :placeholder="t('logs.filterAll')" />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">{{ t("logs.filterAll") }}</SelectItem>
              <SelectItem v-for="model in modelsList" :key="model" :value="model">
                <span class="font-mono text-xs">{{ model }}</span>
              </SelectItem>
            </SelectContent>
          </Select>
        </div>
        <div class="flex flex-col">
          <label for="filter-provider" class="text-xs font-medium text-muted-foreground mb-1.5">{{
            t("logs.provider")
          }}</label>
          <Select v-model="selectedProvider">
            <SelectTrigger id="filter-provider" class="w-full h-10 border-border/55 cursor-pointer">
              <SelectValue :placeholder="t('logs.filterAll')" />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">{{ t("logs.filterAll") }}</SelectItem>
              <SelectItem v-for="provider in providersList" :key="provider" :value="provider">
                <span class="font-mono text-xs">{{ provider }}</span>
              </SelectItem>
            </SelectContent>
          </Select>
        </div>
        <!-- API key filter (proxy tab only: endpoint logs are reliably
             key-bound, while audit/mcp/websearch entries may carry a null
             api_key_name and would silently vanish under a key filter) -->
        <div class="flex flex-col">
          <label for="filter-api-key" class="text-xs font-medium text-muted-foreground mb-1.5">{{
            t("logs.apiKeyFilter")
          }}</label>
          <Select v-model="selectedApiKey">
            <SelectTrigger id="filter-api-key" class="w-full h-10 border-border/55 cursor-pointer">
              <SelectValue :placeholder="t('logs.filterAll')" />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">{{ t("logs.filterAll") }}</SelectItem>
              <SelectItem v-for="key in apiKeysList" :key="key.name" :value="key.name">
                <span class="font-mono text-xs">{{ key.name }}</span>
              </SelectItem>
            </SelectContent>
          </Select>
        </div>
        <!-- Fallback filter: a successful fallback row is a 2xx with no error
             message, so this is the only way to list "a provider failed first". -->
        <div class="flex flex-col">
          <label for="filter-fallback" class="text-xs font-medium text-muted-foreground mb-1.5">{{
            t("logs.fallbackFilter")
          }}</label>
          <Select v-model="fallbackFilter">
            <SelectTrigger
              id="filter-fallback"
              class="w-full h-10 cursor-pointer"
              :class="
                fallbackFilter === 'had'
                  ? 'border-corridor-magenta/45 text-corridor-magenta'
                  : fallbackFilter === 'none'
                    ? 'border-primary/45 bg-primary/15 text-foreground'
                    : 'border-border/55'
              "
            >
              <SelectValue :placeholder="t('logs.filterAll')" />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">{{ t("logs.filterAll") }}</SelectItem>
              <SelectItem value="had">{{ t("logs.fallbackHad") }}</SelectItem>
              <SelectItem value="none">{{ t("logs.fallbackNone") }}</SelectItem>
            </SelectContent>
          </Select>
        </div>
      </template>

      <!-- Audit-specific filters -->
      <template v-else>
        <div class="flex flex-col">
          <label for="filter-user" class="text-xs font-medium text-muted-foreground mb-1.5">{{
            t("logs.user")
          }}</label>
          <Input
            id="filter-user"
            v-model="userText"
            :placeholder="t('logs.userFilterPlaceholder')"
            class="w-full h-10 border-border/55"
          />
        </div>
      </template>
    </div>
  </div>
</template>

<style scoped>
/* ========================================
 * Container Query Grid
 * Adapts column count to container width
 * ======================================== */
.filters-container {
  container-type: inline-size;
}

.filters-grid {
  display: grid;
  grid-template-columns: 1fr;
}

/* Narrow: 2 columns */
@container (min-width: 480px) {
  .filters-grid {
    grid-template-columns: repeat(2, 1fr);
  }
}

/* Medium: 3 columns */
@container (min-width: 700px) {
  .filters-grid {
    grid-template-columns: repeat(3, 1fr);
  }
}

/* Wide: 4 columns */
@container (min-width: 900px) {
  .filters-grid {
    grid-template-columns: repeat(4, 1fr);
  }
}

/* Widest: 7 columns (proxy tab has 7 filter fields: search, status, date,
 * model, provider, API key, fallback) */
@container (min-width: 1350px) {
  .filters-grid-7col {
    grid-template-columns: repeat(7, 1fr);
  }
}

/* ========================================
 * Scrollable Status Chips
 * Prevents wrapping on narrow containers
 * ======================================== */
.status-chips-scroll {
  overflow-x: auto;
  flex-wrap: nowrap;
  -webkit-overflow-scrolling: touch;
  scrollbar-width: none;
}

/* Fade hint on the right edge, only while there is something past it. */
.status-chips-scroll.is-scrollable {
  mask-image: linear-gradient(to right, black calc(100% - 24px), transparent);
  -webkit-mask-image: linear-gradient(to right, black calc(100% - 24px), transparent);
}

.status-chips-scroll::-webkit-scrollbar {
  display: none;
}

/* ========================================
 * Touch Target Adjustments
 * Larger targets on touch devices
 * ======================================== */
@media (pointer: coarse) {
  .filters-grid :deep(input),
  .filters-grid :deep(button),
  .filters-grid :deep([role="combobox"]) {
    min-height: 44px;
  }
}
</style>
