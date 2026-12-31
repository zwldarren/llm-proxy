<script setup lang="ts">
import {
  Activity,
  AlertTriangle,
  CornerDownRight,
  Filter,
  Globe,
  RefreshCw,
  Scale,
  ScrollText,
  Shield,
  Wrench,
  X,
} from "@lucide/vue";
import {
  type Component,
  computed,
  defineAsyncComponent,
  markRaw,
  nextTick,
  onActivated,
  onDeactivated,
  onMounted,
  reactive,
  ref,
  shallowRef,
  watch,
} from "vue";
import { useI18n } from "vue-i18n";
import { useRoute, useRouter } from "vue-router";
import { toast } from "vue-sonner";
import { useRequestSequence } from "@/composables/useRequestSequence";
import { useAuthStore } from "@/stores/auth";
import EmptyState from "@/components/common/EmptyState.vue";
import FilterPill from "@/components/common/FilterPill.vue";
import AppLayout from "@/components/layout/AppLayout.vue";
import LogListItem from "@/components/common/LogListItem.vue";
import LogsAuditTable from "@/components/logs/LogsAuditTable.vue";
import LogsMcpTable from "@/components/logs/LogsMcpTable.vue";
import LogsProxyTable from "@/components/logs/LogsProxyTable.vue";
import LogsWebSearchTable from "@/components/logs/LogsWebSearchTable.vue";
import PaginationBar from "@/components/common/PaginationBar.vue";
import RefreshButton from "@/components/common/RefreshButton.vue";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import TableSkeleton from "@/components/common/TableSkeleton.vue";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { useAutoRefresh } from "@/composables/useAutoRefresh";
import { useAuditLabels } from "@/composables/useAuditLabels";
import { useHorizontalOverflow } from "@/composables/useHorizontalOverflow";
import { CONSOLE_DESKTOP_QUERY } from "@/composables/useViewMode";
import { HEADER_ACTIVE_CLASS } from "@/lib/controlMetric";
import { useDebounceFn, useEventListener, useMediaQuery } from "@vueuse/core";
import { logsApi } from "@/services/api/logs";
import type {
  LogFilter,
  LogListItem as LogListItemType,
  LogListResponse,
  LogRead,
} from "@/types/schemas";
import { formatDate } from "@/utils/format";
import { shortEndpoint } from "@/utils/logFormat";
import { auditActionLabel } from "@/utils/auditAction";

const LogDetailsSheet = defineAsyncComponent(
  () => import("@/components/common/LogDetailsSheet.vue")
);
const LogsFilters = defineAsyncComponent(() => import("@/components/common/LogsFilters.vue"));
const AuditIntegrityDialog = defineAsyncComponent(
  () => import("@/components/common/AuditIntegrityDialog.vue")
);

defineOptions({ name: "LogsView" });

const { t } = useI18n();
const route = useRoute();
const router = useRouter();
const authStore = useAuthStore();

const isDesktop = useMediaQuery(CONSOLE_DESKTOP_QUERY);

// The log tab strip keeps one hairline row and hides its scrollbar. The edge
// fade is the only cue that more tabs are reachable on narrow screens and at
// 200% text zoom, so derive it from the real scroll geometry instead of always
// dimming the last tab.
const tabStripEl = ref<HTMLElement | null>(null);
const { hasOverflowLeft: tabStripHasLeft, hasOverflowRight: tabStripHasRight } =
  useHorizontalOverflow(tabStripEl);

// Log tab type
const LOG_TABS = ["proxy", "audit", "mcp", "websearch", "judge"] as const;
type LogTab = (typeof LOG_TABS)[number];

const isLogTab = (value: unknown): value is LogTab =>
  typeof value === "string" && (LOG_TABS as readonly string[]).includes(value);

const getInitialTab = (): LogTab => (isLogTab(route.query.tab) ? route.query.tab : "proxy");

// One place that names a tab's description and empty-state icon, so adding a
// tab cannot leave one of the lookups behind (as the judge tab did at first).
const TAB_META: Record<LogTab, { descriptionKey: string; icon: Component }> = {
  proxy: { descriptionKey: "logs.proxyDescription", icon: Activity },
  audit: { descriptionKey: "logs.auditDescription", icon: Shield },
  mcp: { descriptionKey: "logs.mcpDescription", icon: Wrench },
  websearch: { descriptionKey: "logs.webSearchDescription", icon: Globe },
  judge: { descriptionKey: "logs.judgeDescription", icon: Scale },
};

const activeTab = ref<LogTab>(getInitialTab());

// Use shallowRef to avoid deep reactivity overhead on large log structures
const logs = shallowRef<LogListItemType[]>([]);
const totalLogs = ref(0);
const currentPage = ref(1);
const pageSize = ref(20);
const isInitialLoad = ref(true);
// A fetch with nothing on screen yet must show the skeleton, not an empty
// table body: bare row separators read as a broken table.
const showSkeleton = computed(() => isFetching.value && logs.value.length === 0);
const isFetching = ref(false);
// The last fetch failed. Kept apart from `logs` on purpose: an error is not an
// empty result set, and the two need opposite conclusions from an operator.
const fetchError = ref(false);
const detailLoadingId = ref<string | null>(null);
const isSwitchingTab = ref(false);
const consecutiveFailures = ref(0);

const cachedLatestTimestamp = ref<number | null>(null);

const listRequests = useRequestSequence();

interface PageCacheEntry {
  items: LogListItemType[];
  total: number;
  timestamp: number;
}

const MAX_CACHED_PAGES = 20;

const pageCache = reactive<Record<LogTab, Map<number, PageCacheEntry>>>({
  proxy: markRaw(new Map()),
  audit: markRaw(new Map()),
  mcp: markRaw(new Map()),
  websearch: markRaw(new Map()),
  judge: markRaw(new Map()),
});

const isComponentActive = ref(true);
// Suppresses filter-watcher refetches while deep links are applied during mount.
let applyingDeepLink = false;

const filters = reactive<LogFilter>({
  status_code: undefined,
  model: "",
  provider: "",
  user: "",
  api_key: "",
  endpoint: "",
  start_date: undefined,
  end_date: undefined,
  had_fallback: undefined,
  trace_id: undefined,
});

const showFilters = ref(false);
const logsFiltersRef = ref<InstanceType<typeof LogsFilters> | null>(null);
const selectedLog = ref<LogRead | null>(null);
const showDetailDialog = ref(false);
const showIntegrityDialog = ref(false);

const { autoRefresh, startAutoRefresh, stopAutoRefresh, toggleAutoRefresh } = useAutoRefresh({
  interval: 5000,
  shouldPauseRefresh: () => showDetailDialog.value,
  onRefresh: () => checkAndRefresh(),
});

const checkAndRefresh = async () => {
  try {
    const stats = await logsApi.getLogStats({
      log_type: logType.value,
      start_date: filters.start_date,
      end_date: filters.end_date,
      include_count: false,
    });

    if (stats.latest_timestamp !== cachedLatestTimestamp.value) {
      cachedLatestTimestamp.value = stats.latest_timestamp;
      await fetchLogs(false);
    }
  } catch {
    await fetchLogs(false);
  }
};

const logType = computed(() => {
  switch (activeTab.value) {
    case "proxy":
      return "endpoint";
    case "audit":
      return "audit";
    case "mcp":
      return "mcp";
    case "websearch":
      return "web_search";
    case "judge":
      return "judge";
    default:
      return "endpoint";
  }
});

const activeFilterCount = computed(() => {
  let count = 0;
  if (filters.search?.trim()) count++;
  if (
    filters.status_code_from !== undefined ||
    filters.status_code_to !== undefined ||
    filters.status_code !== undefined
  )
    count++;
  if (filters.model?.trim()) count++;
  if (filters.provider?.trim()) count++;
  if (filters.user?.trim()) count++;
  if (filters.api_key?.trim()) count++;
  if (filters.had_fallback !== undefined) count++;
  // The trace filter is set from outside the filter panel (the trace badge in the
  // detail sheet, or a deep link), so it counts like any other active filter.
  if (filters.trace_id) count++;
  if (filters.start_date) count++;
  if (filters.end_date) count++;
  return count;
});

const cleanupPageCache = (tab: LogTab) => {
  const cache = pageCache[tab];
  if (cache.size <= MAX_CACHED_PAGES) return;
  const entries = [...cache.entries()].sort((a, b) => a[1].timestamp - b[1].timestamp);
  for (const [p] of entries.slice(0, cache.size - MAX_CACHED_PAGES)) {
    cache.delete(p);
  }
};

const invalidatePageCache = (tab?: LogTab) => {
  if (tab) {
    pageCache[tab].clear();
  } else {
    for (const cache of Object.values(pageCache)) {
      cache.clear();
    }
  }
};

const performFetch = async (
  filters: LogFilter,
  page: number,
  includeCount = true
): Promise<LogListResponse> => {
  const effectiveFilters: LogFilter = {
    ...filters,
    log_type: logType.value,
    endpoint: undefined,
    page,
    page_size: pageSize.value,
    ...(includeCount ? {} : { include_count: false }),
  };
  return logsApi.getLogs(effectiveFilters);
};

const applyPageCache = (tab: LogTab, page: number, entry: PageCacheEntry) => {
  logs.value = entry.items;
  totalLogs.value = entry.total;
  isInitialLoad.value = false;
  pageCache[tab].set(page, entry);
  cleanupPageCache(tab);
};

const fetchLogs = async (showLoading = true, includeCount = true) => {
  const currentSequence = listRequests.begin();
  const tab = activeTab.value;
  const page = currentPage.value;

  const cached = pageCache[tab].get(page);
  if (cached) {
    logs.value = cached.items;
    totalLogs.value = cached.total;
    isInitialLoad.value = false;
    isFetching.value = showLoading;
  } else if (showLoading) {
    isFetching.value = true;
  }

  try {
    const res = await performFetch(filters, page, includeCount);

    if (!listRequests.isLatest(currentSequence)) return;

    consecutiveFailures.value = 0;
    fetchError.value = false;

    if (res.items.length > 0) {
      cachedLatestTimestamp.value = res.items[0]!.timestamp;
    }

    const entry: PageCacheEntry = {
      items: res.items,
      total: res.total ?? totalLogs.value,
      timestamp: Date.now(),
    };
    applyPageCache(tab, page, entry);
  } catch {
    if (listRequests.isLatest(currentSequence)) {
      consecutiveFailures.value++;
      fetchError.value = true;

      if (showLoading) {
        toast.error(t("errors.fetchFailed"));
      } else if (consecutiveFailures.value >= 3) {
        toast.warning(t("errors.fetchFailedBackground"));
        consecutiveFailures.value = 0;
      }
    }
  } finally {
    if (listRequests.isLatest(currentSequence)) {
      isFetching.value = false;
      isInitialLoad.value = false;
    }
  }

  if (listRequests.isLatest(currentSequence)) {
    schedulePrefetch(tab, page);
  }
};

const prefetchPage = async (tab: LogTab, page: number) => {
  if (page < 1 || pageCache[tab].has(page)) return;
  try {
    const res = await performFetch(filters, page, false);
    const entry: PageCacheEntry = {
      items: res.items,
      total: res.total ?? totalLogs.value,
      timestamp: Date.now(),
    };
    pageCache[tab].set(page, entry);
    cleanupPageCache(tab);
  } catch {
    // Silent fail for prefetch
  }
};

const schedulePrefetch = (tab: LogTab, page: number) => {
  setTimeout(() => {
    if (activeTab.value !== tab) return;
    void prefetchPage(tab, page - 1);
    void prefetchPage(tab, page + 1);
  }, 200);
};

const debouncedFetchLogs = useDebounceFn(() => {
  fetchLogs(true);
}, 300);

watch(
  [
    () => filters.search,
    () => filters.status_code,
    () => filters.status_code_from,
    () => filters.status_code_to,
    () => filters.start_date,
    () => filters.end_date,
    () => filters.had_fallback,
    () => filters.trace_id,
  ],
  () => {
    if (isSwitchingTab.value || applyingDeepLink) return;
    currentPage.value = 1;
    invalidatePageCache();
    debouncedFetchLogs();
  }
);

watch(
  [() => filters.model, () => filters.provider, () => filters.user, () => filters.api_key],
  () => {
    if (isSwitchingTab.value || applyingDeepLink) return;
    currentPage.value = 1;
    invalidatePageCache(activeTab.value);
    debouncedFetchLogs();
  }
);

watch([currentPage, pageSize], ([newPage, newSize], [oldPage, oldSize]) => {
  if (isSwitchingTab.value) return;
  // Moving between existing pages keeps the total the operator already sees;
  // a full COUNT(*) per page click buys nothing. Page 1, page-size changes,
  // filter changes, and background refreshes still request the count.
  const isPaging = newPage !== oldPage && newSize === oldSize && newPage > 1 && totalLogs.value > 0;
  fetchLogs(true, !isPaging);
});

// Reset tab to proxy when admin status changes (audit tab may disappear)
watch(
  () => authStore.isAdmin,
  (isAdmin) => {
    if (!isAdmin && activeTab.value === "audit") {
      activeTab.value = "proxy";
    }
  }
);

// Tab changes
watch(activeTab, async (newTab) => {
  // This view is kept alive: while deactivated its watchers still fire, and
  // writing the tab into another page's query string (e.g. Settings reading
  // the same ?tab= key) would corrupt that page. Only sync the URL while
  // this view actually owns the current route.
  if (!isComponentActive.value || route.name !== "logs") return;
  isSwitchingTab.value = true;
  currentPage.value = 1;
  router.replace({ query: { ...route.query, tab: newTab } });

  if (newTab !== "proxy" && newTab !== "judge") {
    filters.model = "";
    filters.provider = "";
    // The API key filter applies to endpoint-shaped rows (proxy and judge):
    // tool logs may carry a null api_key_name, and a stale key filter would
    // silently hide them.
    filters.api_key = "";
    // Only endpoint-shaped rows can fall back; a stale fallback filter on a
    // tool tab would be both meaningless and misleading.
    filters.had_fallback = undefined;
    // Audit and tool rows carry no trace id, so a kept trace filter would hide
    // every row on those tabs.
    filters.trace_id = undefined;
  } else {
    filters.user = "";
  }

  const cached = pageCache[newTab].get(1);
  if (cached) {
    logs.value = cached.items;
    totalLogs.value = cached.total;
    fetchError.value = false;
    isInitialLoad.value = false;
    await fetchLogs(false);
  } else {
    // Drop the previous tab's rows before the fetch: leaving them on screen
    // means Audit (say) renders Proxy rows under its own heading until the
    // response lands, which is exactly how a wrong conclusion gets drawn.
    logs.value = [];
    totalLogs.value = 0;
    fetchError.value = false;
    isInitialLoad.value = true;
    await fetchLogs(true);
  }

  await nextTick();
  isSwitchingTab.value = false;
});

// Sync activeTab from route query tab param (handles browser back/forward and external link clicks)
watch(
  () => route.query.tab,
  (newTab) => {
    // Ignore query changes that belong to other pages while this view is
    // kept alive in the background — resetting the tab here would re-enter
    // the activeTab watcher and rewrite the other page's URL.
    if (!isComponentActive.value || route.name !== "logs") return;
    if (isLogTab(newTab) && newTab !== activeTab.value) {
      activeTab.value = newTab;
    }
  }
);

const hasAnyActiveFilter = computed(() => {
  return Boolean(
    filters.search?.trim() ||
    filters.status_code !== undefined ||
    filters.status_code_from !== undefined ||
    filters.status_code_to !== undefined ||
    filters.model?.trim() ||
    filters.provider?.trim() ||
    filters.user?.trim() ||
    filters.api_key?.trim() ||
    filters.had_fallback !== undefined ||
    filters.trace_id ||
    filters.start_date ||
    filters.end_date
  );
});

const manualRefresh = () => {
  fetchLogs(true);
};

const STATUS_RANGES: Record<string, { from: number; to: number }> = {
  "2xx": { from: 200, to: 299 },
  "4xx": { from: 400, to: 499 },
  "5xx": { from: 500, to: 599 },
  errors: { from: 400, to: 599 },
};

const applyStatusFromQuery = (status: unknown): boolean => {
  if (typeof status !== "string") return false;
  const range = STATUS_RANGES[status];
  if (!range) return false;
  filters.status_code_from = range.from;
  filters.status_code_to = range.to;
  showFilters.value = true;
  return true;
};

const parseStatusBound = (value: unknown): number | undefined => {
  if (typeof value !== "string" || !/^\d+$/.test(value.trim())) return undefined;
  const parsed = Number(value.trim());
  return parsed >= 100 && parsed <= 599 ? parsed : undefined;
};

const applyStatusCodeRangeFromQuery = (query: Record<string, unknown>): boolean => {
  const from = parseStatusBound(query.status_code_from);
  const to = parseStatusBound(query.status_code_to);
  if (from === undefined && to === undefined) return false;
  filters.status_code_from = from;
  filters.status_code_to = to;
  showFilters.value = true;
  return true;
};

// Date-only values describe local calendar days; full ISO values keep their instant.
const parseQueryDate = (value: unknown, endOfDay: boolean): string | undefined => {
  if (typeof value !== "string" || !value.trim()) return undefined;
  const raw = value.trim();
  const dateOnly = /^(\d{4})-(\d{2})-(\d{2})$/.exec(raw);
  if (dateOnly) {
    const year = Number(dateOnly[1]);
    const month = Number(dateOnly[2]) - 1;
    const day = Number(dateOnly[3]);
    const date = endOfDay
      ? new Date(year, month, day, 23, 59, 59, 999)
      : new Date(year, month, day, 0, 0, 0, 0);
    return isNaN(date.getTime()) ? undefined : date.toISOString();
  }
  const parsed = new Date(raw);
  return isNaN(parsed.getTime()) ? undefined : parsed.toISOString();
};

const applyDateRangeFromQuery = (query: Record<string, unknown>): boolean => {
  const start = parseQueryDate(query.start_date, false);
  const end = parseQueryDate(query.end_date, true);
  if (!start && !end) return false;
  if (start) filters.start_date = start;
  if (end) filters.end_date = end;
  showFilters.value = true;
  return true;
};

const applyModelFromQuery = (value: unknown): boolean => {
  if (typeof value !== "string" || !value.trim()) return false;
  filters.model = value.trim();
  showFilters.value = true;
  return true;
};

const applyTraceFromQuery = (value: unknown): boolean => {
  if (typeof value !== "string" || !value.trim()) return false;
  filters.trace_id = value.trim();
  showFilters.value = true;
  return true;
};

const applySearchFromQuery = (value: unknown): boolean => {
  if (typeof value !== "string" || !value.trim()) return false;
  filters.search = value.trim();
  return true;
};

const applyProviderFromQuery = (value: unknown): boolean => {
  if (typeof value !== "string" || !value.trim()) return false;
  filters.provider = value.trim();
  showFilters.value = true;
  return true;
};

const applyFallbackFromQuery = (value: unknown): boolean => {
  if (value === "true" || value === "1") filters.had_fallback = true;
  else if (value === "false" || value === "0") filters.had_fallback = false;
  else return false;
  showFilters.value = true;
  return true;
};

// Clearing a deep-linked filter also drops its URL parameter, so a later
// query change (or refresh) cannot silently re-apply a filter the operator removed.
type DeepLinkChipField = "provider" | "model" | "had_fallback" | "status" | "date";

const DEEP_LINK_QUERY_KEYS = [
  "provider",
  "model",
  "had_fallback",
  "status",
  "status_code_from",
  "status_code_to",
  "start_date",
  "end_date",
  "trace_id",
] as const;

const clearDeepLinkedFilter = (field: DeepLinkChipField) => {
  const nextQuery = { ...route.query };
  if (field === "provider") {
    filters.provider = "";
    delete nextQuery.provider;
  } else if (field === "model") {
    filters.model = "";
    delete nextQuery.model;
  } else if (field === "had_fallback") {
    filters.had_fallback = undefined;
    delete nextQuery.had_fallback;
  } else if (field === "status") {
    filters.status_code = undefined;
    filters.status_code_from = undefined;
    filters.status_code_to = undefined;
    delete nextQuery.status;
    delete nextQuery.status_code_from;
    delete nextQuery.status_code_to;
  } else if (field === "date") {
    filters.start_date = undefined;
    filters.end_date = undefined;
    delete nextQuery.start_date;
    delete nextQuery.end_date;
  }
  router.replace({ query: nextQuery });
};

const clearDeepLinkQueryParams = () => {
  const nextQuery = { ...route.query };
  let changed = false;
  for (const key of DEEP_LINK_QUERY_KEYS) {
    if (key in nextQuery) {
      delete nextQuery[key];
      changed = true;
    }
  }
  if (changed) {
    router.replace({ query: nextQuery });
  }
};

const statusChipLabel = computed(() => {
  const from = filters.status_code_from;
  const to = filters.status_code_to;
  if (from === 200 && to === 299) return "2xx";
  if (from === 400 && to === 499) return "4xx";
  if (from === 500 && to === 599) return "5xx";
  if (from === 400 && to === 599) return "4xx/5xx";
  if (from !== undefined && to !== undefined) return `${from}–${to}`;
  if (from !== undefined) return `≥${from}`;
  if (to !== undefined) return `≤${to}`;
  return "";
});

const dateChipLabel = computed(() => {
  if (!filters.start_date && !filters.end_date) return "";
  const fmt = (iso: string) => {
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso;
    const pad = (n: number) => String(n).padStart(2, "0");
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
  };
  if (filters.start_date && filters.end_date) {
    return `${fmt(filters.start_date)} — ${fmt(filters.end_date)}`;
  }
  if (filters.start_date) return `${t("logs.from")} ${fmt(filters.start_date)}`;
  return `${t("logs.until")} ${fmt(filters.end_date!)}`;
});

const hasDeepLinkChips = computed(() =>
  Boolean(
    filters.provider?.trim() ||
    filters.model?.trim() ||
    filters.had_fallback !== undefined ||
    statusChipLabel.value ||
    dateChipLabel.value
  )
);

onMounted(() => {
  if (isComponentActive.value) {
    // Apply dashboard deep-links before the first fetch so the initial result
    // set already reflects the filter. Suppress the filter watchers' debounced
    // fetch so this mount issues one initial request, not two.
    applyingDeepLink = true;
    if (!applyStatusFromQuery(route.query.status)) {
      applyStatusCodeRangeFromQuery(route.query);
    }
    applyDateRangeFromQuery(route.query);
    applyModelFromQuery(route.query.model);
    applyTraceFromQuery(route.query.trace_id);
    applySearchFromQuery(route.query.search);
    applyProviderFromQuery(route.query.provider);
    applyFallbackFromQuery(route.query.had_fallback);
    fetchLogs(true);
    startAutoRefresh();
    void nextTick(() => {
      applyingDeepLink = false;
    });
  }
});

// React to dashboard deep-links arriving while the logs view is already mounted
// (KeepAlive re-activation or in-app navigation). Filter watchers batch these
// assignments into one debounced fetch.
watch(
  () => [route.query.status, route.query.status_code_from, route.query.status_code_to],
  (next, prev) => {
    if (!isComponentActive.value || route.name !== "logs") return;
    if (!applyStatusFromQuery(next[0]) && !applyStatusCodeRangeFromQuery(route.query)) {
      if (prev && (prev[0] !== undefined || prev[1] !== undefined || prev[2] !== undefined)) {
        filters.status_code = undefined;
        filters.status_code_from = undefined;
        filters.status_code_to = undefined;
      }
    }
  }
);

watch(
  () => [route.query.start_date, route.query.end_date],
  (next, prev) => {
    if (!isComponentActive.value || route.name !== "logs") return;
    if (!applyDateRangeFromQuery(route.query)) {
      if (prev && (prev[0] !== undefined || prev[1] !== undefined)) {
        filters.start_date = undefined;
        filters.end_date = undefined;
      }
    } else if (next[0] === undefined && prev?.[0] !== undefined) {
      filters.start_date = undefined;
    } else if (next[1] === undefined && prev?.[1] !== undefined) {
      filters.end_date = undefined;
    }
  }
);

watch(
  () => route.query.model,
  (model, prev) => {
    if (!isComponentActive.value || route.name !== "logs") return;
    if (model !== undefined) applyModelFromQuery(model);
    else if (prev !== undefined) filters.model = "";
  }
);

watch(
  () => route.query.search,
  (search, prev) => {
    if (!isComponentActive.value || route.name !== "logs") return;
    if (!applySearchFromQuery(search) && prev !== undefined) filters.search = "";
  }
);

watch(
  () => route.query.trace_id,
  (traceId, prev) => {
    if (traceId !== undefined) applyTraceFromQuery(traceId);
    else if (prev !== undefined) filters.trace_id = undefined;
  }
);

watch(
  () => route.query.provider,
  (provider, prev) => {
    if (!isComponentActive.value || route.name !== "logs") return;
    if (provider !== undefined) applyProviderFromQuery(provider);
    else if (prev !== undefined) filters.provider = "";
  }
);

watch(
  () => route.query.had_fallback,
  (hadFallback, prev) => {
    if (!isComponentActive.value || route.name !== "logs") return;
    if (hadFallback !== undefined) applyFallbackFromQuery(hadFallback);
    else if (prev !== undefined) filters.had_fallback = undefined;
  }
);

onActivated(() => {
  isComponentActive.value = true;
  // Reconcile the tab with the URL we returned to. While deactivated the
  // query watcher is inert, so a plain /logs link lands here with no ?tab=
  // even though the restored state may still show another tab.
  const tabParam = route.query.tab;
  if (isLogTab(tabParam)) {
    if (tabParam !== activeTab.value) activeTab.value = tabParam;
  } else {
    router.replace({ query: { ...route.query, tab: activeTab.value } });
  }
  if (typeof route.query.search === "string" && route.query.search !== filters.search) {
    filters.search = route.query.search;
  }
  fetchLogs(false);
  if (autoRefresh.value) {
    startAutoRefresh();
  }
});

onDeactivated(() => {
  isComponentActive.value = false;
  showDetailDialog.value = false;
  stopAutoRefresh();
});
watch(showDetailDialog, (isOpen) => {
  if (!isOpen && isComponentActive.value && autoRefresh.value) {
    startAutoRefresh();
  }
});

// "Show me the rest of this trace": the detail sheet's trace badge sets the list
// filter, so the row's siblings (every request of the same trace) are one click
// away instead of a copy-paste into a filter field.
const handleFilterTrace = (traceId: string) => {
  showDetailDialog.value = false;
  filters.trace_id = traceId;
  showFilters.value = true;
};

// Opening a second row while the first is still loading supersedes it instead
// of leaving a global busy flag to swallow every later click.
const detailRequests = useRequestSequence();

const selectedLogIndex = computed(() => {
  const id = selectedLog.value?.request_id;
  if (!id) return -1;
  return logs.value.findIndex((item) => item.request_id === id);
});

const hasPrevLog = computed(() => selectedLogIndex.value > 0);
const hasNextLog = computed(
  () => selectedLogIndex.value >= 0 && selectedLogIndex.value < logs.value.length - 1
);
const selectedLogPositionLabel = computed(() => {
  if (selectedLogIndex.value < 0 || logs.value.length <= 1) return undefined;
  return `${selectedLogIndex.value + 1} / ${logs.value.length}`;
});

const handleStepLog = (delta: -1 | 1) => {
  const nextIndex = selectedLogIndex.value + delta;
  const target = logs.value[nextIndex];
  if (!target) return;
  void handleViewDetails(target);
};

const handleViewDetails = async (log: LogListItemType) => {
  const sequence = detailRequests.begin();
  detailLoadingId.value = log.request_id;
  try {
    const fullLog = await logsApi.getLog(log.request_id);
    if (!detailRequests.isLatest(sequence)) return;
    selectedLog.value = fullLog;
    showDetailDialog.value = true;
  } catch {
    if (!detailRequests.isLatest(sequence)) return;
    // The detail payload holds the request/response bodies — the material a
    // failed integration is diagnosed from. Swallowing this made a dead fetch
    // and a mis-click look identical.
    toast.error(t("errors.fetchFailed"));
  } finally {
    if (detailRequests.isLatest(sequence)) {
      detailLoadingId.value = null;
    }
  }
};

/**
 * Accessible name for a row's action button. The row itself is no longer
 * focusable, so this button is the only thing a screen reader hears about the
 * row; the label has to say which log it opens, not just "View details".
 */
const rowActionLabel = (log: LogListItemType): string => {
  const parts: string[] = [];
  if (activeTab.value === "audit") parts.push(auditListAction(log));
  else {
    const target = log.model?.trim() || log.provider?.trim() || shortEndpoint(log.endpoint);
    if (target) parts.push(target);
  }
  if (log.status_code !== null && log.status_code !== undefined) {
    parts.push(String(log.status_code));
  }
  parts.push(formatDate(log.timestamp));
  return t("logs.viewDetailsFor", { target: parts.join(" · ") });
};

// Power-user keyboard layer for the logs table:
//   `/` focuses the search field (opening the filters panel if collapsed)
//   `j` / `k` move row focus down/up; Enter (already bound on rows) opens detail.
// Ignored while typing in any input/textarea/select so it never fights the
// user. Rows carry `data-log-row` so we can move focus without per-row refs.
const isTypingTarget = (el: EventTarget | null): boolean => {
  if (!(el instanceof HTMLElement)) return false;
  const tag = el.tagName;
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || el.isContentEditable;
};

const focusLogSearch = () => {
  showFilters.value = true;
  // LogsFilters is an async component: on first open its chunk may still be
  // downloading. Retry against a time budget (not a frame count, which elapses
  // too quickly on high-refresh displays or test rAF shims).
  const deadline = performance.now() + 2000;
  const tryFocus = () => {
    if (!showFilters.value) return;
    const input = document.querySelector<HTMLInputElement>("[data-log-search]");
    if (input) {
      input.focus();
      return;
    }
    if (performance.now() < deadline) setTimeout(tryFocus, 25);
  };
  setTimeout(tryFocus, 0);
};

const moveRowFocus = (direction: 1 | -1) => {
  const rows = Array.from(document.querySelectorAll<HTMLElement>("[data-log-row]"));
  if (rows.length === 0) return;
  const current = rows.findIndex(
    (row) => row === document.activeElement || row.contains(document.activeElement)
  );
  const nextIndex =
    current === -1 ? 0 : Math.min(rows.length - 1, Math.max(0, current + direction));
  const row = rows[nextIndex];
  // The row itself is not focusable; its action button is the keyboard stop.
  const target = row?.querySelector<HTMLElement>("[data-row-action]") ?? row;
  target?.focus();
};

useEventListener("keydown", (e: KeyboardEvent) => {
  if (showDetailDialog.value) return;
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (isTypingTarget(e.target)) return;
  if (e.key === "/") {
    e.preventDefault();
    focusLogSearch();
  } else if (e.key === "j" || e.key === "ArrowDown") {
    // ArrowDown is only hijacked when a row is already focused (so it doesn't
    // break native page scroll for non-keyboard users).
    if (e.key === "j" || document.activeElement?.closest("[data-log-row]")) {
      e.preventDefault();
      moveRowFocus(1);
    }
  } else if (e.key === "k" || e.key === "ArrowUp") {
    if (e.key === "k" || document.activeElement?.closest("[data-log-row]")) {
      e.preventDefault();
      moveRowFocus(-1);
    }
  }
});

// Pagination handler - unified via go-to-page event
const totalPages = computed(() => Math.max(1, Math.ceil(totalLogs.value / pageSize.value)));

const goToPage = (page: number) => {
  if (page === currentPage.value) return;
  // The currentPage watcher owns the fetch so each page change issues one
  // request, with the count skipped for page > 1.
  currentPage.value = page;
};

// TabsTrigger class for tab navigation - Flight-Plate cobalt active indicator
const tabTriggerClass =
  "relative h-10 rounded-none border-b-2 border-transparent bg-transparent px-1 pb-3 pt-2 text-xs font-medium text-muted-foreground shadow-none transition-colors hover:text-foreground data-[state=active]:border-primary data-[state=active]:bg-transparent data-[state=active]:text-foreground data-[state=active]:shadow-none dark:data-[state=active]:text-foreground gap-1.5";

// One-click incident triage pills for the proxy log tab
const isErrorsQuickFilterActive = computed(
  () => filters.status_code_from === 400 && filters.status_code_to === 599
);
const isFallbackQuickFilterActive = computed(() => filters.had_fallback === true);

const toggleErrorsQuickFilter = () => {
  if (isErrorsQuickFilterActive.value) {
    filters.status_code_from = undefined;
    filters.status_code_to = undefined;
  } else {
    filters.status_code = undefined;
    filters.status_code_from = 400;
    filters.status_code_to = 599;
  }
};

const toggleFallbackQuickFilter = () => {
  filters.had_fallback = isFallbackQuickFilterActive.value ? undefined : true;
};

// Audit semantic labels for the audit list/table.
const { formatActionCategory, formatResourceType } = useAuditLabels();

// Audit action label for the list/table. Composed by the shared helper so a row
// and its detail panel cannot name the same event differently.
const auditListAction = (log: LogListItemType): string =>
  auditActionLabel(log, { translate: t, formatActionCategory, formatResourceType });
</script>

<template>
  <AppLayout layoutMode="full">
    <template #header>
      <header class="config-header-bar flex flex-col pt-4">
        <div class="flex items-center justify-between w-full pb-3">
          <div class="flex items-center gap-3 min-w-0">
            <div class="icon-container icon-container-sm shrink-0 text-primary">
              <ScrollText class="w-4 h-4" />
            </div>
            <div class="space-y-0.5">
              <h1
                class="brand-heading text-xl sm:text-2xl text-foreground leading-tight flex items-center gap-2"
              >
                <span>{{ t("logs.title") }}</span>
                <!-- Pulsing Live Badge -->
                <div
                  v-if="autoRefresh"
                  class="flex items-center gap-1.5 px-2 py-0.5 bg-status-success/10 text-status-success border border-status-success/20 rounded-full text-[11px] font-medium"
                >
                  <span class="relative flex h-1.5 w-1.5">
                    <span
                      class="animate-ping absolute inline-flex h-full w-full rounded-full bg-status-success opacity-75"
                    ></span>
                    <span
                      class="relative inline-flex rounded-full h-1.5 w-1.5 bg-status-success"
                    ></span>
                  </span>
                  <span>{{ t("logs.live") }}</span>
                </div>
              </h1>
              <p class="text-muted-foreground text-xs max-w-2xl hidden sm:block truncate">
                {{ t(TAB_META[activeTab].descriptionKey) }}
              </p>
            </div>
          </div>

          <div class="flex items-center gap-2">
            <Button
              v-if="activeTab === 'audit' && authStore.isAdmin"
              variant="secondary"
              size="sm"
              class="touch-target-square transition-colors"
              @click="showIntegrityDialog = true"
            >
              <Shield class="w-4 h-4" />
              <span class="hidden sm:inline">{{ t("logs.audit.verifyIntegrity") }}</span>
            </Button>
            <RefreshButton
              :is-loading="isFetching"
              :is-auto-refresh="autoRefresh"
              tooltip-prefix="logs"
              @refresh="manualRefresh"
              @toggle-auto-refresh="toggleAutoRefresh"
            />
            <!-- Filter toggle: the same ghost icon-button metric as the refresh
                 pair, so the row reads as one cluster. The count badge carries
                 the state the old inverted-ink fill used to shout. -->
            <Button
              variant="ghost"
              size="sm"
              :class="[
                'h-9 touch-target-square rounded-lg px-2.5 text-muted-foreground hover:bg-muted/50 hover:text-foreground',
                showFilters ? HEADER_ACTIVE_CLASS : '',
              ]"
              @click="showFilters = !showFilters"
              :aria-label="
                activeFilterCount
                  ? `${t('logs.filters')} (${activeFilterCount})`
                  : t('logs.filters')
              "
              :aria-expanded="showFilters"
            >
              <Filter class="w-4 h-4" />
              <span class="hidden sm:inline">{{ t("logs.filters") }}</span>
              <Badge
                v-if="activeFilterCount"
                variant="outline"
                class="ml-1 h-5 min-w-5 px-1.5 text-xs"
              >
                {{ activeFilterCount }}
              </Badge>
            </Button>
          </div>
        </div>

        <!-- Compact phone triage row: the one-click incident filters stay
             reachable below md instead of vanishing with the desktop cluster.
             It scrolls, so 200% text and narrow phones keep both pills. -->
        <div
          v-if="activeTab === 'proxy'"
          class="flex md:hidden items-center gap-1.5 pb-2 overflow-x-auto scrollbar-none -mx-1 px-1"
        >
          <FilterPill
            :icon="AlertTriangle"
            label="4xx/5xx"
            tone="error"
            mono
            :active="isErrorsQuickFilterActive"
            @click="toggleErrorsQuickFilter"
          />
          <FilterPill
            :icon="CornerDownRight"
            :label="t('logs.fallbackFilter')"
            tone="corridor"
            :active="isFallbackQuickFilterActive"
            @click="toggleFallbackQuickFilter"
          />
        </div>

        <!-- Inline Navigation Tabs + One-click Incident Triage Pills -->
        <div
          class="relative -mb-[1px] flex items-center justify-between gap-3"
          :class="{
            'tab-strip-fade-left': tabStripHasLeft,
            'tab-strip-fade-right': tabStripHasRight,
          }"
        >
          <div ref="tabStripEl" class="flex items-center overflow-x-auto scrollbar-none min-w-0">
            <Tabs v-model="activeTab" class="w-auto">
              <TabsList class="h-10 p-0 bg-transparent flex gap-4 sm:gap-6 rounded-none border-0">
                <TabsTrigger value="proxy" :class="tabTriggerClass">
                  <Activity class="w-3.5 h-3.5" />
                  <span>{{ t("nav.proxyLogs") }}</span>
                </TabsTrigger>
                <TabsTrigger v-if="authStore.isAdmin" value="audit" :class="tabTriggerClass">
                  <Shield class="w-3.5 h-3.5" />
                  <span>{{ t("nav.auditLogs") }}</span>
                </TabsTrigger>
                <TabsTrigger value="mcp" :class="tabTriggerClass">
                  <Wrench class="w-3.5 h-3.5" />
                  <span>{{ t("nav.mcpLogs") }}</span>
                </TabsTrigger>
                <TabsTrigger value="websearch" :class="tabTriggerClass">
                  <Globe class="w-3.5 h-3.5" />
                  <span>{{ t("nav.webSearchLogs") }}</span>
                </TabsTrigger>
                <TabsTrigger value="judge" :class="tabTriggerClass">
                  <Scale class="w-3.5 h-3.5" />
                  <span>{{ t("nav.judgeLogs") }}</span>
                </TabsTrigger>
              </TabsList>
            </Tabs>
          </div>

          <!-- 1-click incident triage pills (proxy tab only) -->
          <div
            v-if="activeTab === 'proxy'"
            class="hidden md:flex items-center gap-1.5 pb-1.5 shrink-0"
          >
            <FilterPill
              :icon="AlertTriangle"
              label="4xx/5xx"
              tone="error"
              mono
              :active="isErrorsQuickFilterActive"
              @click="toggleErrorsQuickFilter"
            />
            <FilterPill
              :icon="CornerDownRight"
              :label="t('logs.fallbackFilter')"
              tone="corridor"
              :active="isFallbackQuickFilterActive"
              @click="toggleFallbackQuickFilter"
            />
          </div>
        </div>
      </header>
    </template>

    <div class="flex-1 flex flex-col overflow-hidden">
      <!-- Collapsible Advanced Filters panel -->
      <div
        v-if="showFilters"
        class="flex-none border-b border-border/55 bg-muted/10 px-4 sm:px-6 py-4 animate-in slide-in-from-top-2 duration-200"
      >
        <LogsFilters
          ref="logsFiltersRef"
          :filters="filters"
          :active-tab="activeTab"
          @update:filters="(newFilters) => Object.assign(filters, newFilters)"
          @clear-all="clearDeepLinkQueryParams"
        />
      </div>

      <!-- Deep-linked filters are also summarised above the list so an operator
           landing from Home sees which corridor is filtered without hunting
           through the collapsible panel. -->
      <div
        v-if="hasDeepLinkChips"
        class="flex flex-none flex-wrap items-center gap-2 border-b border-border/55 bg-muted/5 px-4 sm:px-6 py-2 text-xs"
      >
        <span class="text-muted-foreground">{{ t("logs.filters") }}:</span>
        <span
          v-if="filters.provider?.trim()"
          data-test="provider-filter-chip"
          class="inline-flex items-center gap-1.5 h-8 max-w-full rounded-lg border border-border/55 bg-muted/35 pl-2.5 pr-1 font-mono text-xs text-foreground"
        >
          <span class="truncate">{{ t("logs.provider") }}: {{ filters.provider }}</span>
          <button
            type="button"
            class="flex size-6 shrink-0 items-center justify-center rounded text-muted-foreground transition-colors hover:bg-muted/70 hover:text-foreground focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-none"
            :aria-label="`${t('common.clear')}: ${t('logs.provider')}`"
            @click="clearDeepLinkedFilter('provider')"
          >
            <X class="size-3.5" aria-hidden="true" />
          </button>
        </span>
        <span
          v-if="filters.model?.trim()"
          data-test="model-filter-chip"
          class="inline-flex items-center gap-1.5 h-8 max-w-full rounded-lg border border-border/55 bg-muted/35 pl-2.5 pr-1 font-mono text-xs text-foreground"
        >
          <span class="truncate">{{ t("logs.model") }}: {{ filters.model }}</span>
          <button
            type="button"
            class="flex size-6 shrink-0 items-center justify-center rounded text-muted-foreground transition-colors hover:bg-muted/70 hover:text-foreground focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-none"
            :aria-label="`${t('common.clear')}: ${t('logs.model')}`"
            @click="clearDeepLinkedFilter('model')"
          >
            <X class="size-3.5" aria-hidden="true" />
          </button>
        </span>
        <span
          v-if="statusChipLabel"
          data-test="status-filter-chip"
          class="inline-flex items-center gap-1.5 h-8 max-w-full rounded-lg border border-border/55 bg-muted/35 pl-2.5 pr-1 font-mono text-xs text-foreground"
        >
          <span class="truncate">{{ t("logs.status") }}: {{ statusChipLabel }}</span>
          <button
            type="button"
            class="flex size-6 shrink-0 items-center justify-center rounded text-muted-foreground transition-colors hover:bg-muted/70 hover:text-foreground focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-none"
            :aria-label="`${t('common.clear')}: ${t('logs.status')}`"
            @click="clearDeepLinkedFilter('status')"
          >
            <X class="size-3.5" aria-hidden="true" />
          </button>
        </span>
        <span
          v-if="dateChipLabel"
          data-test="date-filter-chip"
          class="inline-flex items-center gap-1.5 h-8 max-w-full rounded-lg border border-border/55 bg-muted/35 pl-2.5 pr-1 font-mono text-xs text-foreground"
        >
          <span class="truncate">{{ t("logs.dateRange") }}: {{ dateChipLabel }}</span>
          <button
            type="button"
            class="flex size-6 shrink-0 items-center justify-center rounded text-muted-foreground transition-colors hover:bg-muted/70 hover:text-foreground focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-none"
            :aria-label="`${t('common.clear')}: ${t('logs.dateRange')}`"
            @click="clearDeepLinkedFilter('date')"
          >
            <X class="size-3.5" aria-hidden="true" />
          </button>
        </span>
        <span
          v-if="filters.had_fallback !== undefined"
          data-test="fallback-filter-chip"
          class="inline-flex items-center gap-1.5 h-8 max-w-full rounded-lg border border-border/55 bg-muted/35 pl-2.5 pr-1 text-xs text-foreground"
        >
          <span class="truncate">
            {{ t("logs.fallbackFilter") }}:
            {{ filters.had_fallback ? t("logs.fallbackHad") : t("logs.fallbackNone") }}
          </span>
          <button
            type="button"
            class="flex size-6 shrink-0 items-center justify-center rounded text-muted-foreground transition-colors hover:bg-muted/70 hover:text-foreground focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-none"
            :aria-label="`${t('common.clear')}: ${t('logs.fallbackFilter')}`"
            @click="clearDeepLinkedFilter('had_fallback')"
          >
            <X class="size-3.5" aria-hidden="true" />
          </button>
        </span>
      </div>

      <!-- Main Content Area: Scrollable Table Container -->
      <div class="flex-1 overflow-hidden flex flex-col relative">
        <!-- Loading bar for non-initial fetches -->
        <div
          v-if="isFetching && !isInitialLoad"
          class="h-0.5 bg-primary/30 overflow-hidden flex-none"
        >
          <div class="h-full bg-primary/60 animate-loading-bar" />
        </div>

        <!-- A cached result set that could not be refreshed. The rows stay (an
             operator mid-incident still needs them); the bar says they are old. -->
        <div
          v-if="fetchError && logs.length > 0 && !isFetching"
          role="status"
          class="flex flex-none items-center gap-2 border-b border-status-warning/30 bg-status-warning/10 px-4 sm:px-6 py-2 text-xs text-status-warning"
        >
          <AlertTriangle class="size-3.5 shrink-0" aria-hidden="true" />
          <span class="min-w-0 flex-1">{{ t("logs.staleResults") }}</span>
          <Button size="sm" variant="ghost" class="h-7 text-xs" @click="manualRefresh">
            <RefreshCw class="size-3.5" aria-hidden="true" />
            {{ t("common.retry") }}
          </Button>
        </div>

        <!-- Loading skeleton mirrors the table geometry. It replaces the empty
             table body whenever a fetch runs with no rows on screen, so the
             console never shows bare row separators that read as a broken
             table. -->
        <div v-if="showSkeleton" class="flex-1 overflow-hidden animate-fade-in">
          <TableSkeleton :icon="false" :rows="10" />
        </div>

        <!-- A failed fetch, not an empty history: "no logs recorded yet" here
             would assert a fact the console does not know. -->
        <div
          v-else-if="fetchError && logs.length === 0"
          role="alert"
          class="flex flex-1 flex-col items-center justify-center px-4 text-center animate-fade-in"
        >
          <div
            class="mb-4 rounded-lg border border-status-error/25 bg-status-error/10 p-2.5"
            aria-hidden="true"
          >
            <AlertTriangle class="w-6 h-6 text-status-error" />
          </div>
          <p class="text-muted-foreground max-w-md">{{ t("logs.loadFailed") }}</p>
          <Button variant="outline" class="mt-4" @click="manualRefresh">
            <RefreshCw class="w-4 h-4" aria-hidden="true" />
            {{ t("common.retry") }}
          </Button>
        </div>

        <!-- Empty state -->
        <EmptyState
          v-else-if="logs.length === 0 && !isFetching"
          :text="hasAnyActiveFilter ? t('common.noMatchingResults') : t('logs.noLogs')"
          :icon="hasAnyActiveFilter ? Filter : TAB_META[activeTab].icon"
          :aria-label="hasAnyActiveFilter ? t('common.noMatchingResults') : t('logs.noLogs')"
          class="flex-1 animate-in fade-in duration-300"
          role="status"
          aria-live="polite"
        >
          <template #description>
            <!-- "No logs yet" and "no logs match your filters" are different
                 situations; the copy has to say which one this is. -->
            <p class="text-muted-foreground text-sm max-w-md">
              {{ hasAnyActiveFilter ? t("logs.noLogsFiltered") : t("logs.noLogsYetDescription") }}
            </p>
          </template>
        </EmptyState>

        <!-- Scrollable data display: the table owns the scroll axis so its
             header can pin; the mobile card list keeps its own scroller. -->
        <div v-else class="flex-1 overflow-hidden">
          <!-- Desktop view -->
          <template v-if="isDesktop">
            <LogsProxyTable
              v-if="activeTab === 'proxy' || activeTab === 'judge'"
              :logs="logs"
              :search-query="filters.search || ''"
              :detail-loading-id="detailLoadingId"
              :row-action-label="rowActionLabel"
              @view-details="handleViewDetails"
            />
            <LogsAuditTable
              v-else-if="activeTab === 'audit'"
              :logs="logs"
              :search-query="filters.search || ''"
              :detail-loading-id="detailLoadingId"
              :audit-list-action="auditListAction"
              :row-action-label="rowActionLabel"
              @view-details="handleViewDetails"
            />
            <LogsMcpTable
              v-else-if="activeTab === 'mcp'"
              :logs="logs"
              :search-query="filters.search || ''"
              :detail-loading-id="detailLoadingId"
              :row-action-label="rowActionLabel"
              @view-details="handleViewDetails"
            />
            <LogsWebSearchTable
              v-else-if="activeTab === 'websearch'"
              :logs="logs"
              :search-query="filters.search || ''"
              :detail-loading-id="detailLoadingId"
              :row-action-label="rowActionLabel"
              @view-details="handleViewDetails"
            />
          </template>

          <!-- Mobile view -->
          <template v-else>
            <div class="flex h-full flex-col gap-2 overflow-y-auto p-3">
              <LogListItem
                v-for="log in logs"
                :key="log.request_id"
                :log="log"
                :search-query="filters.search || ''"
                :tab="activeTab"
                @view-details="handleViewDetails"
              />
            </div>
          </template>
        </div>
      </div>

      <!-- Fixed Footer with Pagination -->
      <footer
        v-if="totalLogs > 0"
        class="min-h-14 flex-none border-t border-border bg-background px-4 sm:px-6 py-2 flex items-center justify-between z-10"
      >
        <PaginationBar
          :current-page="currentPage"
          :total-pages="totalPages"
          :total-items="totalLogs"
          :items-per-page="pageSize"
          :disabled="isFetching"
          class="w-full border-0 bg-transparent p-0 shadow-none"
          @go-to-page="goToPage"
        />
      </footer>
    </div>

    <LogDetailsSheet
      v-model:open="showDetailDialog"
      :log="selectedLog"
      :has-prev="hasPrevLog"
      :has-next="hasNextLog"
      :position-label="selectedLogPositionLabel"
      :loading="detailLoadingId !== null"
      @filter-trace="handleFilterTrace"
      @prev="handleStepLog(-1)"
      @next="handleStepLog(1)"
    />
    <AuditIntegrityDialog v-model:open="showIntegrityDialog" />
  </AppLayout>
</template>

<style scoped>
@keyframes loading-bar-slide {
  0% {
    transform: translateX(-100%);
  }
  100% {
    transform: translateX(400%);
  }
}

.animate-loading-bar {
  width: 25%;
  animation: loading-bar-slide 1.2s ease-in-out infinite;
}

/* The tab strip hides its scrollbar to keep the header's single hairline.
 * Fade the edge only when the strip actually has tabs beyond it, so 200% text
 * zoom and narrow screens advertise the overflow without dimming a strip that
 * already fits. */
.tab-strip-fade-left::before,
.tab-strip-fade-right::after {
  content: "";
  position: absolute;
  inset-block: 0;
  z-index: 1;
  width: 1.25rem;
  pointer-events: none;
}

.tab-strip-fade-left::before {
  left: 0;
  background: linear-gradient(to right, hsl(var(--background)), hsl(var(--background) / 0));
}

.tab-strip-fade-right::after {
  right: 0;
  background: linear-gradient(to left, hsl(var(--background)), hsl(var(--background) / 0));
}

@media (prefers-reduced-motion: reduce) {
  .animate-loading-bar {
    animation: none;
  }
}
</style>
