<script setup lang="ts">
import {
  Activity,
  AlertTriangle,
  ArrowDown,
  ArrowUp,
  CornerDownRight,
  Eye,
  EyeOff,
  Filter,
  Globe,
  RefreshCw,
  Scale,
  ScrollText,
  Shield,
  ThumbsUp,
  Wrench,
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
import PaginationBar from "@/components/common/PaginationBar.vue";
import BrandMark from "@/components/common/BrandMark.vue";
import RefreshButton from "@/components/common/RefreshButton.vue";
import StatusBadge from "@/components/common/StatusBadge.vue";
import TableCellActions from "@/components/common/TableCellActions.vue";
import TableCellCode from "@/components/common/TableCellCode.vue";
import TableCellNumeric from "@/components/common/TableCellNumeric.vue";
import TableCellTimestamp from "@/components/common/TableCellTimestamp.vue";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import TableSkeleton from "@/components/common/TableSkeleton.vue";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { useAutoRefresh } from "@/composables/useAutoRefresh";
import { useAuditLabels } from "@/composables/useAuditLabels";
import { useHorizontalOverflow } from "@/composables/useHorizontalOverflow";
import { CONSOLE_DESKTOP_QUERY } from "@/composables/useViewMode";
import { HEADER_ACTIVE_CLASS } from "@/lib/controlMetric";
import { useDebounceFn, useEventListener, useMediaQuery } from "@vueuse/core";
import { logsApi } from "@/services/api/logs";
import { meApi, type FeedbackSignal } from "@/services/api/me";
import { HttpError } from "@/services/http";
import type { LogFilter, LogListItem as LogListItemType, LogRead } from "@/types/schemas";
import {
  ABSENT_METRIC,
  formatCost,
  formatCostWithPrecision,
  formatDate,
  formatDuration,
  formatTokens,
  getActor,
  getStatusType,
  formatApiKeyName,
} from "@/utils/format";
import { auditActionLabel } from "@/utils/auditAction";
import { sanitizeHighlightText } from "@/utils/sanitize";
import { providerIcon } from "@/utils/icons";
import { asString, contentScrubbed } from "@/utils/logFormat";
import {
  cachedTokens,
  completionTokens,
  costUsd,
  promptTokens,
  tokenBreakdown,
  ttftMs,
} from "@/utils/logEntryAccessors";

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
  onRefresh: () => void checkAndRefresh(),
});

const checkAndRefresh = async () => {
  try {
    const stats = await logsApi.getLogStats({
      log_type: logType.value,
      start_date: filters.start_date,
      end_date: filters.end_date,
    });

    if (
      cachedLatestTimestamp.value === null ||
      stats.latest_timestamp !== cachedLatestTimestamp.value ||
      stats.total !== totalLogs.value
    ) {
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
  page: number
): Promise<{ items: LogListItemType[]; total: number }> => {
  const effectiveFilters = {
    ...filters,
    log_type: logType.value,
    endpoint: undefined,
    page,
    page_size: pageSize.value,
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

const fetchLogs = async (showLoading = true) => {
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
    const res = await performFetch(filters, page);

    if (!listRequests.isLatest(currentSequence)) return;

    consecutiveFailures.value = 0;
    fetchError.value = false;

    if (res.items.length > 0) {
      cachedLatestTimestamp.value = res.items[0]!.timestamp;
    }

    const entry: PageCacheEntry = {
      items: res.items,
      total: res.total,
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
    const res = await performFetch(filters, page);
    const entry: PageCacheEntry = {
      items: res.items,
      total: res.total,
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
    if (isSwitchingTab.value) return;
    currentPage.value = 1;
    invalidatePageCache();
    debouncedFetchLogs();
  }
);

watch(
  [() => filters.model, () => filters.provider, () => filters.user, () => filters.api_key],
  () => {
    if (isSwitchingTab.value) return;
    currentPage.value = 1;
    invalidatePageCache(activeTab.value);
    debouncedFetchLogs();
  }
);

watch([currentPage, pageSize], () => {
  if (isSwitchingTab.value) return;
  fetchLogs(true);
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

const applyTraceFromQuery = (value: unknown): boolean => {
  if (typeof value !== "string" || !value.trim()) return false;
  filters.trace_id = value.trim();
  showFilters.value = true;
  return true;
};

onMounted(() => {
  if (isComponentActive.value) {
    // Apply a dashboard deep-link (e.g. ?status=5xx) before the first fetch so
    // the initial result set already reflects the error filter.
    applyStatusFromQuery(route.query.status);
    applyTraceFromQuery(route.query.trace_id);
    fetchLogs(true);
    startAutoRefresh();
  }
});

// React to dashboard deep-links arriving while the logs view is already mounted
// (KeepAlive re-activation or in-app navigation).
watch(
  () => route.query.status,
  (status) => {
    if (status !== undefined) applyStatusFromQuery(status);
  }
);

watch(
  () => route.query.trace_id,
  (traceId) => {
    if (traceId !== undefined) applyTraceFromQuery(traceId);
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
  if (!isOpen && autoRefresh.value) {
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
  else if (log.model) parts.push(log.model);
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
  // The filters panel animates in; wait a tick for the input to mount.
  requestAnimationFrame(() => {
    document.querySelector<HTMLInputElement>("[data-log-search]")?.focus();
  });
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
  currentPage.value = page;
  fetchLogs(true);
};

const getProviderModelName = (log: LogListItemType): string | null =>
  (log.log_metadata?.provider_model_name as string | undefined) || null;

// The dedicated column survives metadata scrubbing; legacy rows only carry the
// attempt list. Used by the table's magenta corridor marker.
const getFallbackCount = (log: LogListItemType): number => {
  const attempts = log.log_metadata?.fallback_attempts;
  return log.fallback_count ?? (Array.isArray(attempts) ? attempts.length : 0);
};

// --- Smart-routing feedback ---------------------------------------------

// Recorded feedback signals keyed by request_id. Rows resolved by smart
// routing show three rating buttons until feedback is recorded, then a
// static indicator of the recorded signal.
const feedbackByRequestId = ref<Record<string, FeedbackSignal>>({});
// Non-reactive bookkeeping: IDs already queried (so page refreshes don't
// refetch) and IDs with an in-flight submission.
const feedbackQueriedIds = new Set<string>();
const feedbackSubmittingIds = new Set<string>();

const FEEDBACK_ICONS = { ok: ThumbsUp, weak: ArrowUp, strong: ArrowDown } as const;
const FEEDBACK_LABEL_KEYS = {
  ok: "logs.feedbackOk",
  weak: "logs.feedbackWeak",
  strong: "logs.feedbackStrong",
} as const;
const FEEDBACK_BADGE_CLASS = {
  ok: "text-status-success bg-status-success/15",
  weak: "text-status-error bg-status-error/15",
  strong: "text-status-warning bg-status-warning/15",
} as const;

const getResolvedModel = (log: LogListItemType): string | null =>
  (log.log_metadata?.routing?.resolved_model as string | undefined) || null;

// Batch-load feedback state for the routed rows of the current page.
watch(logs, async (items) => {
  if (activeTab.value !== "proxy") return;
  const ids = items
    .filter((log) => getResolvedModel(log) !== null)
    .map((log) => log.request_id)
    .filter((id) => !feedbackQueriedIds.has(id));
  if (ids.length === 0) return;
  ids.forEach((id) => feedbackQueriedIds.add(id));
  try {
    const recorded = await meApi.getFeedback(ids);
    if (Object.keys(recorded).length > 0) {
      feedbackByRequestId.value = { ...feedbackByRequestId.value, ...recorded };
    }
  } catch {
    // Allow a later retry when the state fetch fails.
    ids.forEach((id) => feedbackQueriedIds.delete(id));
  }
});

const submitFeedback = async (log: LogListItemType, signal: FeedbackSignal) => {
  const id = log.request_id;
  if (feedbackByRequestId.value[id] || feedbackSubmittingIds.has(id)) return;
  feedbackSubmittingIds.add(id);
  try {
    await meApi.submitFeedback(id, signal);
    feedbackByRequestId.value = { ...feedbackByRequestId.value, [id]: signal };
    toast.success(t("logs.feedbackRecorded"));
  } catch (error) {
    if (error instanceof HttpError && error.status === 409) {
      // Already recorded (possibly by another admin); pull the stored signal.
      try {
        const recorded = await meApi.getFeedback([id]);
        const stored = recorded[id];
        if (stored) feedbackByRequestId.value = { ...feedbackByRequestId.value, [id]: stored };
      } catch {
        // Keep the row interactive if the state refresh fails.
      }
    } else {
      toast.error(t("logs.feedbackFailed"));
    }
  } finally {
    feedbackSubmittingIds.delete(id);
  }
};

// Token helpers — value resolution lives in logEntryAccessors; only the
// tooltip wording stays here.
const getTokenTooltip = (log: LogListItemType): string => {
  const tokenLabel = (value: number | null): string =>
    value == null ? t("logs.notReported") : formatTokens(value);
  const parts = [
    `${t("logs.inputTokens")}: ${tokenLabel(promptTokens(log))}`,
    `${t("logs.outputTokens")}: ${tokenLabel(completionTokens(log))}`,
  ];
  const cached = cachedTokens(log);
  if (cached != null && cached > 0)
    parts.push(`${t("logs.cachedTokens")}: ${formatTokens(cached)}`);
  return parts.join(" | ");
};

// A 5xx row that records 0/1ms or no timing didn't really complete a round
// trip — render "failed" instead of a misleading "0ms" / em dash.
const isFailedRequest = (log: LogListItemType): boolean => (log.status_code ?? 0) >= 500;

const formatDurationOrFailed = (log: LogListItemType, ms: number | null | undefined): string => {
  if (isFailedRequest(log) && (ms == null || ms <= 1)) return t("logs.failed");
  return formatDuration(ms);
};

// TTFT only exists for a streamed response. A non-streaming call has no first
// token to time and a failed one never produced any, so the cell names the reason
// instead of showing the same dash for a measurement and for its absence.
const formatTTFT = (log: LogListItemType): string => {
  const ttft = ttftMs(log);
  if (ttft != null) return formatDurationOrFailed(log, ttft);
  if (isFailedRequest(log)) return t("logs.failed");
  return log.log_metadata?.streaming === false ? t("logs.notStreamed") : ABSENT_METRIC;
};

const getTimingTooltip = (log: LogListItemType): string => {
  const ttft = ttftMs(log);
  const duration = log.response_time_ms;
  const isStreaming = log.log_metadata?.streaming as boolean | undefined;
  if (isStreaming) {
    return `TTFT: ${formatDurationOrFailed(log, ttft)} | ${t("logs.duration")}: ${formatDurationOrFailed(log, duration)}`;
  }
  return `${t("logs.duration")}: ${formatDurationOrFailed(log, duration)}`;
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

// MCP helpers
const getMcpOperation = (log: LogListItemType): string =>
  (log.log_metadata?.mcp_operation as string | undefined) || "-";
const getMcpResourceName = (log: LogListItemType): string =>
  (log.log_metadata?.mcp_resource_name as string | undefined) || "-";
const getMcpServer = (log: LogListItemType): string =>
  (log.log_metadata?.mcp_server as string | undefined) || log.model || "-";

const getWebSearchQuery = (log: LogListItemType): string =>
  asString(log.log_metadata?.web_search_query) ?? "-";
// Content logging off replaces the query with a marker object: the row keeps its
// count and status, so the cell explains the switch instead of showing a bare dash.
const isWebSearchQueryScrubbed = (log: LogListItemType): boolean =>
  contentScrubbed(log.log_metadata?.web_search_query);
const getWebSearchResultCount = (log: LogListItemType): number =>
  (log.log_metadata?.web_search_result_count as number | undefined) || 0;
const getWebSearchStatus = (log: LogListItemType): string =>
  (log.log_metadata?.web_search_status as string | undefined) || "unknown";

// Audit semantic labels for the audit list/table.
const { formatEventType, formatActionCategory, formatResourceType } = useAuditLabels();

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
              <TabsList class="h-10 p-0 bg-transparent flex gap-6 rounded-none border-0">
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
        />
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
            <!-- Proxy Logs Table. The judge tab reuses it: a judge call's row
                 is a model call with the same columns (model, provider, tokens,
                 cost), just a different log_type. -->
            <Table
              v-if="activeTab === 'proxy' || activeTab === 'judge'"
              class="table-modern table-sticky-actions"
              container-class="@container h-full border-0 bg-transparent rounded-none overflow-x-auto"
            >
              <TableHeader class="config-thead">
                <TableRow class="hover:bg-transparent hover:border-l-transparent">
                  <TableHead class="table-head-cell">{{ t("logs.timestamp") }}</TableHead>
                  <TableHead class="text-xs hidden @min-[768px]:table-cell">{{
                    t("logs.apiKey")
                  }}</TableHead>
                  <TableHead class="text-xs">{{ t("logs.model") }}</TableHead>
                  <TableHead class="text-xs hidden @min-[1180px]:table-cell">{{
                    t("logs.provider")
                  }}</TableHead>
                  <TableHead>{{ t("logs.status") }}</TableHead>
                  <TableHead class="hidden @min-[1180px]:table-cell">{{
                    t("logs.ttft")
                  }}</TableHead>
                  <TableHead>{{ t("logs.duration") }}</TableHead>
                  <TableHead class="text-right hidden @min-[640px]:table-cell">{{
                    t("logs.tokens")
                  }}</TableHead>
                  <TableHead class="text-right hidden @min-[768px]:table-cell">{{
                    t("logs.cost")
                  }}</TableHead>
                  <TableHead class="w-24 text-right">{{ t("common.actions") }}</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody class="row-stagger">
                <TableRow
                  v-for="log in logs"
                  :key="log.request_id"
                  :data-log-row="log.request_id"
                  @click="handleViewDetails(log)"
                  class="table-row-hover relative"
                >
                  <TableCellTimestamp>{{ formatDate(log.timestamp) }}</TableCellTimestamp>
                  <TableCell class="text-xs hidden @min-[768px]:table-cell">
                    <template v-if="log.auth_method === 'jwt'">
                      <Badge
                        variant="outline"
                        class="font-mono max-w-32 overflow-hidden"
                        :title="log.user_identity || t('team.admin')"
                      >
                        <!-- The badge is an inline-flex box: `truncate` on it
                             clips from the left, because its text becomes an
                             anonymous flex item. The inner span is what
                             ellipsises. -->
                        <span class="truncate">{{ log.user_identity || t("team.admin") }}</span>
                      </Badge>
                    </template>
                    <template v-else-if="log.api_key_name">
                      <!-- Capped: an identity badge is the widest thing in its
                           column, and the width it took pushed the actions
                           column past the table's container. -->
                      <Badge
                        variant="outline"
                        class="font-mono max-w-32 overflow-hidden"
                        :title="log.api_key_name"
                      >
                        <span class="truncate">{{ formatApiKeyName(log.api_key_name) }}</span>
                      </Badge>
                    </template>
                    <template v-else>
                      <span class="text-muted-foreground">-</span>
                    </template>
                  </TableCell>
                  <TableCell class="text-xs overflow-hidden">
                    <div class="flex flex-col gap-1 overflow-hidden">
                      <Badge variant="secondary" class="font-mono self-start max-w-full truncate">
                        <!-- eslint-disable-next-line vue/no-v-html -->
                        <span
                          v-html="sanitizeHighlightText(log.model, filters.search || '')"
                        ></span>
                      </Badge>
                      <div
                        v-if="getProviderModelName(log) && getProviderModelName(log) !== log.model"
                        class="flex items-center gap-1 text-[11px] text-muted-foreground font-mono pl-1"
                        :title="t('logs.providerModel')"
                      >
                        <CornerDownRight class="w-3 h-3 text-muted-foreground/50 shrink-0" />
                        <span class="truncate max-w-[30%]">{{ getProviderModelName(log) }}</span>
                      </div>
                    </div>
                  </TableCell>
                  <TableCell class="text-xs hidden @min-[1180px]:table-cell">
                    <div class="flex items-center gap-1.5">
                      <BrandMark
                        v-if="log.provider"
                        size="xs"
                        :icon="providerIcon({ type: log.provider })"
                        :label="log.provider"
                      />
                      <!-- eslint-disable-next-line vue/no-v-html -->
                      <span
                        class="text-muted-foreground font-medium"
                        v-html="sanitizeHighlightText(log.provider, filters.search || '')"
                      ></span>
                    </div>
                  </TableCell>
                  <TableCell>
                    <div class="flex items-center gap-1.5">
                      <StatusBadge variant="status" :status="getStatusType(log.status_code)" mono>
                        {{ log.status_code }}
                      </StatusBadge>
                      <!-- Provider handoff: magenta is the functional corridor
                           signal, never decoration. Same-provider retries stay
                           amber in the detail timeline. -->
                      <span
                        v-if="getFallbackCount(log) > 0"
                        class="inline-flex items-center gap-0.5 rounded border border-corridor-magenta/30 bg-corridor-magenta/12 px-1 py-px font-mono text-[10px] font-medium text-corridor-magenta"
                        :title="t('logs.fallbackAttempts')"
                        :aria-label="`${t('logs.fallbackAttempts')}: ${getFallbackCount(log)}`"
                      >
                        <CornerDownRight class="size-2.5" aria-hidden="true" />
                        {{ getFallbackCount(log) }}
                      </span>
                    </div>
                  </TableCell>
                  <TableCellCode
                    class="hidden @min-[1180px]:table-cell"
                    :title="getTimingTooltip(log)"
                  >
                    <!-- An unmeasured TTFT (non-streaming, failed) is muted so it
                         reads as a state, not as a figure waiting to be filled. -->
                    <span :class="{ 'text-muted-foreground/70': ttftMs(log) == null }">{{
                      formatTTFT(log)
                    }}</span>
                  </TableCellCode>
                  <TableCellCode :title="getTimingTooltip(log)">
                    {{ formatDurationOrFailed(log, log.response_time_ms) }}
                  </TableCellCode>
                  <TableCellNumeric class="hidden @min-[640px]:table-cell">
                    <div class="flex flex-col items-end gap-1">
                      <span
                        :title="getTokenTooltip(log)"
                        :class="{
                          'text-muted-foreground/70': tokenBreakdown(log) === ABSENT_METRIC,
                        }"
                        >{{ tokenBreakdown(log) }}</span
                      >
                      <!-- Cache hits are a first-class usage signal, so they are
                           visible on the row instead of only in the detail panel. -->
                      <span
                        v-if="(cachedTokens(log) ?? 0) > 0"
                        class="text-[10px] font-medium text-action-blue bg-action-blue/15 border border-action-blue/25 rounded px-1 py-px"
                        :title="`${t('logs.cachedTokens')}: ${formatTokens(cachedTokens(log))}`"
                      >
                        {{ t("logs.cachedShort") }} {{ formatTokens(cachedTokens(log)) }}
                      </span>
                    </div>
                  </TableCellNumeric>
                  <TableCellNumeric class="hidden @min-[768px]:table-cell">
                    <span
                      :title="
                        costUsd(log) != null ? formatCostWithPrecision(costUsd(log)!, 6) : undefined
                      "
                      :class="{ 'text-muted-foreground/70': costUsd(log) == null }"
                    >
                      {{ formatCost(costUsd(log)) }}
                    </span>
                  </TableCellNumeric>
                  <TableCellActions>
                    <div class="flex items-center justify-end gap-0.5">
                      <!-- Smart-routing feedback: only rows resolved from a
                           virtual model (auto/fast/best) are rateable. -->
                      <div
                        v-if="getResolvedModel(log)"
                        class="flex items-center gap-0.5"
                        role="group"
                        :aria-label="t('logs.feedbackLabel')"
                      >
                        <span
                          v-if="feedbackByRequestId[log.request_id]"
                          class="flex h-8 w-8 items-center justify-center rounded-md"
                          :class="FEEDBACK_BADGE_CLASS[feedbackByRequestId[log.request_id]!]"
                          :title="t(FEEDBACK_LABEL_KEYS[feedbackByRequestId[log.request_id]!])"
                          :aria-label="t(FEEDBACK_LABEL_KEYS[feedbackByRequestId[log.request_id]!])"
                        >
                          <component
                            :is="FEEDBACK_ICONS[feedbackByRequestId[log.request_id]!]"
                            class="size-4"
                          />
                        </span>
                        <template v-else>
                          <Tooltip
                            v-for="signal in ['ok', 'weak', 'strong'] as const"
                            :key="signal"
                          >
                            <TooltipTrigger as-child>
                              <Button
                                size="icon"
                                variant="ghost"
                                class="h-8 w-8 text-muted-foreground hover:text-foreground"
                                :aria-label="t(FEEDBACK_LABEL_KEYS[signal])"
                                :disabled="feedbackSubmittingIds.has(log.request_id)"
                                @click.stop="submitFeedback(log, signal)"
                                @keydown.stop
                              >
                                <component :is="FEEDBACK_ICONS[signal]" class="size-4" />
                              </Button>
                            </TooltipTrigger>
                            <TooltipContent>{{ t(FEEDBACK_LABEL_KEYS[signal]) }}</TooltipContent>
                          </Tooltip>
                        </template>
                      </div>
                      <!-- The row's keyboard path: a real button. Clicking the
                           row still opens the same sheet for the mouse. -->
                      <Button
                        size="icon"
                        variant="ghost"
                        class="h-11 w-11 min-h-11 min-w-11"
                        data-row-action
                        :aria-label="rowActionLabel(log)"
                        :disabled="detailLoadingId === log.request_id"
                        @click.stop="handleViewDetails(log)"
                      >
                        <Eye class="size-5 text-muted-foreground" aria-hidden="true" />
                      </Button>
                    </div>
                  </TableCellActions>
                </TableRow>
              </TableBody>
            </Table>

            <!-- Audit Logs Table -->
            <Table
              v-else-if="activeTab === 'audit'"
              class="table-modern table-sticky-actions"
              container-class="@container h-full border-0 bg-transparent rounded-none overflow-x-auto"
            >
              <TableHeader class="config-thead">
                <TableRow class="hover:bg-transparent hover:border-l-transparent">
                  <TableHead class="table-head-cell">{{ t("logs.timestamp") }}</TableHead>
                  <TableHead class="text-xs">{{ t("logs.action") }}</TableHead>
                  <TableHead class="text-xs hidden @min-[640px]:table-cell">{{
                    t("logs.actor")
                  }}</TableHead>
                  <TableHead class="text-xs hidden @min-[1024px]:table-cell">{{
                    t("logs.ipAddress")
                  }}</TableHead>
                  <TableHead class="truncate max-w-60 hidden @min-[768px]:table-cell">{{
                    t("logs.resource")
                  }}</TableHead>
                  <TableHead>{{ t("logs.result") }}</TableHead>
                  <TableHead class="hidden @min-[768px]:table-cell">{{
                    t("logs.latency")
                  }}</TableHead>
                  <TableHead class="w-16 text-right">{{ t("common.actions") }}</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody class="row-stagger">
                <TableRow
                  v-for="log in logs"
                  :key="log.request_id"
                  :data-log-row="log.request_id"
                  @click="handleViewDetails(log)"
                  class="table-row-hover relative"
                >
                  <TableCellTimestamp>{{ formatDate(log.timestamp) }}</TableCellTimestamp>
                  <TableCell>
                    <div class="flex items-center gap-2">
                      <StatusBadge variant="http" :http-method="log.method">{{
                        log.method
                      }}</StatusBadge>
                      <span class="text-xs text-muted-foreground">{{ auditListAction(log) }}</span>
                      <Badge
                        v-if="log.event_type"
                        variant="secondary"
                        class="text-[11px] font-medium"
                      >
                        {{ formatEventType(log.event_type) }}
                      </Badge>
                    </div>
                  </TableCell>
                  <TableCell class="text-xs hidden @min-[640px]:table-cell">
                    <!-- eslint-disable-next-line vue/no-v-html -->
                    <span
                      class="font-medium"
                      v-html="sanitizeHighlightText(getActor(log), filters.search || '')"
                    ></span>
                  </TableCell>
                  <TableCell class="text-xs hidden @min-[1024px]:table-cell">
                    <span class="font-mono text-muted-foreground">{{ log.client_ip || "—" }}</span>
                  </TableCell>
                  <TableCellCode
                    class="truncate max-w-60 hidden @min-[768px]:table-cell overflow-hidden"
                  >
                    <span :title="log.endpoint" class="break-all">{{ log.endpoint }}</span>
                  </TableCellCode>
                  <TableCell>
                    <StatusBadge variant="status" :status="getStatusType(log.status_code)" mono>
                      {{ log.status_code }}
                    </StatusBadge>
                  </TableCell>
                  <TableCellCode class="hidden @min-[768px]:table-cell">
                    {{ formatDurationOrFailed(log, log.response_time_ms) }}
                  </TableCellCode>
                  <TableCellActions>
                    <!-- The row's keyboard path: a real button. Clicking
                         the row still opens the same sheet for the mouse. -->
                    <Button
                      size="icon"
                      variant="ghost"
                      class="h-11 w-11 min-h-11 min-w-11"
                      data-row-action
                      :aria-label="rowActionLabel(log)"
                      :disabled="detailLoadingId === log.request_id"
                      @click.stop="handleViewDetails(log)"
                    >
                      <Eye class="size-5 text-muted-foreground" aria-hidden="true" />
                    </Button>
                  </TableCellActions>
                </TableRow>
              </TableBody>
            </Table>

            <!-- MCP Logs Table -->
            <Table
              v-else-if="activeTab === 'mcp'"
              class="table-modern table-sticky-actions"
              container-class="@container h-full border-0 bg-transparent rounded-none overflow-x-auto"
            >
              <TableHeader class="config-thead">
                <TableRow class="hover:bg-transparent hover:border-l-transparent">
                  <TableHead class="table-head-cell">{{ t("logs.timestamp") }}</TableHead>
                  <TableHead class="text-xs">{{ t("logs.mcpServer") }}</TableHead>
                  <TableHead class="text-xs hidden @min-[640px]:table-cell">{{
                    t("logs.mcpOperation")
                  }}</TableHead>
                  <TableHead class="hidden @min-[768px]:table-cell">{{
                    t("logs.mcpResource")
                  }}</TableHead>
                  <TableHead>{{ t("logs.status") }}</TableHead>
                  <TableHead class="hidden @min-[768px]:table-cell">{{
                    t("logs.duration")
                  }}</TableHead>
                  <TableHead class="w-16 text-right">{{ t("common.actions") }}</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody class="row-stagger">
                <TableRow
                  v-for="log in logs"
                  :key="log.request_id"
                  :data-log-row="log.request_id"
                  @click="handleViewDetails(log)"
                  class="table-row-hover relative"
                >
                  <TableCellTimestamp>{{ formatDate(log.timestamp) }}</TableCellTimestamp>
                  <TableCell class="text-xs">
                    <Badge variant="secondary" class="font-mono">
                      <!-- eslint-disable-next-line vue/no-v-html -->
                      <span
                        v-html="sanitizeHighlightText(getMcpServer(log), filters.search || '')"
                      ></span>
                    </Badge>
                  </TableCell>
                  <TableCell class="text-xs hidden @min-[640px]:table-cell">
                    <span class="text-muted-foreground">{{ getMcpOperation(log) }}</span>
                  </TableCell>
                  <TableCellCode class="hidden @min-[768px]:table-cell overflow-hidden">
                    <span :title="getMcpResourceName(log)" class="break-all">{{
                      getMcpResourceName(log)
                    }}</span>
                  </TableCellCode>
                  <TableCell>
                    <StatusBadge variant="status" :status="getStatusType(log.status_code)" mono>
                      {{ log.status_code }}
                    </StatusBadge>
                  </TableCell>
                  <TableCellCode class="hidden @min-[768px]:table-cell">
                    {{ formatDurationOrFailed(log, log.response_time_ms) }}
                  </TableCellCode>
                  <TableCellActions>
                    <!-- The row's keyboard path: a real button. Clicking
                         the row still opens the same sheet for the mouse. -->
                    <Button
                      size="icon"
                      variant="ghost"
                      class="h-11 w-11 min-h-11 min-w-11"
                      data-row-action
                      :aria-label="rowActionLabel(log)"
                      :disabled="detailLoadingId === log.request_id"
                      @click.stop="handleViewDetails(log)"
                    >
                      <Eye class="size-5 text-muted-foreground" aria-hidden="true" />
                    </Button>
                  </TableCellActions>
                </TableRow>
              </TableBody>
            </Table>

            <!-- Web Search Logs Table -->
            <Table
              v-else-if="activeTab === 'websearch'"
              class="table-modern table-sticky-actions"
              container-class="@container h-full border-0 bg-transparent rounded-none overflow-x-auto"
            >
              <TableHeader class="config-thead">
                <TableRow class="hover:bg-transparent hover:border-l-transparent">
                  <!-- Only the query carries content, so it gets a bounded share of the
                       width and every other column fits its widest value. The spare
                       width goes to the trailing spacer, so a row reads as one dense
                       cluster instead of columns floating in even whitespace. -->
                  <TableHead class="table-head-cell w-px">{{ t("logs.timestamp") }}</TableHead>
                  <TableHead class="text-xs w-[38%]">{{ t("logs.webSearchQuery") }}</TableHead>
                  <TableHead class="text-xs hidden @min-[640px]:table-cell w-px">{{
                    t("logs.webSearchProvider")
                  }}</TableHead>
                  <TableHead class="hidden @min-[768px]:table-cell w-px text-right">{{
                    t("logs.webSearchCount")
                  }}</TableHead>
                  <TableHead class="w-px">{{ t("logs.status") }}</TableHead>
                  <TableHead class="hidden @min-[768px]:table-cell w-px">{{
                    t("logs.duration")
                  }}</TableHead>
                  <TableHead class="w-full" aria-hidden="true"></TableHead>
                  <TableHead class="w-16 text-right">{{ t("common.actions") }}</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody class="row-stagger">
                <TableRow
                  v-for="log in logs"
                  :key="log.request_id"
                  :data-log-row="log.request_id"
                  @click="handleViewDetails(log)"
                  class="table-row-hover relative"
                >
                  <TableCellTimestamp>{{ formatDate(log.timestamp) }}</TableCellTimestamp>
                  <TableCell class="text-xs overflow-hidden whitespace-normal">
                    <span
                      v-if="isWebSearchQueryScrubbed(log)"
                      class="flex items-center gap-1.5 text-[11px] text-muted-foreground"
                      :title="t('logs.webSearchQueryNotStoredHint')"
                    >
                      <EyeOff class="size-3 shrink-0 opacity-60" aria-hidden="true" />
                      <span class="min-w-0 truncate">{{ t("logs.webSearchQueryNotStored") }}</span>
                    </span>
                    <!-- eslint-disable-next-line vue/no-v-html -->
                    <span
                      v-else
                      class="text-muted-foreground line-clamp-2 wrap-break-word"
                      v-html="sanitizeHighlightText(getWebSearchQuery(log), filters.search || '')"
                    ></span>
                  </TableCell>
                  <TableCell class="text-xs hidden @min-[640px]:table-cell">
                    <div class="flex items-center gap-1.5">
                      <BrandMark
                        size="xs"
                        :icon="providerIcon({ type: log.provider || 'searxng' })"
                        :label="log.provider || 'searxng'"
                      />
                      <Badge variant="outline" class="font-mono">{{
                        log.provider || "searxng"
                      }}</Badge>
                    </div>
                  </TableCell>
                  <TableCellNumeric class="hidden @min-[768px]:table-cell">
                    {{ getWebSearchResultCount(log) }}
                  </TableCellNumeric>
                  <TableCell>
                    <StatusBadge variant="status" :status="getStatusType(log.status_code)">
                      {{ getWebSearchStatus(log) }}
                    </StatusBadge>
                  </TableCell>
                  <TableCellCode class="hidden @min-[768px]:table-cell">
                    {{ formatDurationOrFailed(log, log.response_time_ms) }}
                  </TableCellCode>
                  <TableCell class="w-full" aria-hidden="true"></TableCell>
                  <TableCellActions>
                    <!-- The row's keyboard path: a real button. Clicking
                         the row still opens the same sheet for the mouse. -->
                    <Button
                      size="icon"
                      variant="ghost"
                      class="h-11 w-11 min-h-11 min-w-11"
                      data-row-action
                      :aria-label="rowActionLabel(log)"
                      :disabled="detailLoadingId === log.request_id"
                      @click.stop="handleViewDetails(log)"
                    >
                      <Eye class="size-5 text-muted-foreground" aria-hidden="true" />
                    </Button>
                  </TableCellActions>
                </TableRow>
              </TableBody>
            </Table>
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
        class="min-h-14 flex-none border-t border-border/65 bg-card/40 backdrop-blur-sm px-4 sm:px-6 flex items-center justify-between z-10"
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
  width: 2rem;
  pointer-events: none;
}

.tab-strip-fade-left::before {
  left: 0;
  background: linear-gradient(to right, hsl(var(--background)), transparent);
}

.tab-strip-fade-right::after {
  right: 0;
  background: linear-gradient(to left, hsl(var(--background)), transparent);
}

@media (prefers-reduced-motion: reduce) {
  .animate-loading-bar {
    animation: none;
  }
}
</style>
