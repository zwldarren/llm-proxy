<script setup lang="ts">
import { useClipboard, useEventListener, useStorage } from "@vueuse/core";
import {
  Activity,
  Check,
  ChevronLeft,
  ChevronRight,
  Clock,
  Copy,
  CornerDownRight,
  Filter,
  Globe,
  Maximize2,
  Minimize2,
  Shield,
  Wrench,
} from "@lucide/vue";
import { computed, ref } from "vue";
import { useI18n } from "vue-i18n";
import LogDetailsIO from "@/components/common/LogDetailsIO.vue";
import LogDetailsMetrics from "@/components/common/LogDetailsMetrics.vue";
import { Badge } from "@/components/ui/badge";
import { DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { Sheet, SheetContent, SheetHeader } from "@/components/ui/sheet";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { useAuditLabels } from "@/composables/useAuditLabels";
import type { LogRead } from "@/types/schemas";
import { auditActionLabel } from "@/utils/auditAction";
import { formatDate } from "@/utils/format";

const props = withDefaults(
  defineProps<{
    log: LogRead | null;
    open: boolean;
    hasPrev?: boolean;
    hasNext?: boolean;
    positionLabel?: string;
    loading?: boolean;
  }>(),
  {
    hasPrev: false,
    hasNext: false,
    positionLabel: undefined,
    loading: false,
  }
);

const emit = defineEmits<{
  "update:open": [value: boolean];
  "filter-trace": [traceId: string];
  prev: [];
  next: [];
}>();

const { t } = useI18n();
const { copy, copied: copiedId } = useClipboard({ legacy: true });
const { copy: copyTrace, copied: copiedTraceId } = useClipboard({ legacy: true });
const { formatActionCategory, formatResourceType } = useAuditLabels();

// Persisted wide-mode toggle so operators inspecting long agentic traces or
// side-by-side JSON payloads can claim up to 1440px without reopening.
const isWide = useStorage("llm-proxy:log-details-wide", false);

const isAuditLog = computed(() => props.log?.log_type === "audit");
const isMcpLog = computed(() => props.log?.log_type === "mcp");
const isWebSearchLog = computed(() => props.log?.log_type === "web_search");
const isToolLog = computed(() => isMcpLog.value || isWebSearchLog.value);

const showNavControls = computed(
  () => Boolean(props.positionLabel) || props.hasPrev || props.hasNext
);

// Surface the concrete subject (model, audit action, MCP server, or search
// query) as the sheet heading instead of a generic "View Details" verb.
const sheetHeading = computed(() => {
  const log = props.log;
  if (!log) return { text: t("logs.viewDetails"), mono: false };
  if (isAuditLog.value) {
    return {
      text: auditActionLabel(log, {
        translate: t,
        formatActionCategory,
        formatResourceType,
      }),
      mono: false,
    };
  }
  if (isMcpLog.value) {
    const server = (log.log_metadata?.mcp_server as string) || log.model;
    return { text: server || t("logs.viewDetails"), mono: Boolean(server) };
  }
  if (isWebSearchLog.value) {
    const query = log.log_metadata?.web_search_query;
    if (typeof query === "string" && query.trim()) {
      return { text: query.trim(), mono: false };
    }
    return { text: t("logs.viewDetails"), mono: false };
  }
  if (log.model) {
    return { text: log.model, mono: true };
  }
  return { text: t("logs.viewDetails"), mono: false };
});

// Provider handoffs are the magenta corridor. The dedicated column survives
// metadata scrubbing; legacy rows only carry the attempt list.
const fallbackCount = computed(() => {
  const log = props.log;
  if (!log) return 0;
  const attempts = log.log_metadata?.fallback_attempts;
  return log.fallback_count ?? (Array.isArray(attempts) ? attempts.length : 0);
});

const copyId = async () => {
  if (!props.log?.request_id) return;
  await copy(props.log.request_id);
};

const copyTraceId = async () => {
  if (!props.log?.trace_id) return;
  await copyTrace(props.log.trace_id);
};

// The trace id is only useful if the operator can walk from one row to the rest
// of its trace, so the badge doubles as the way into the list's trace filter.
const applyTraceFilter = () => {
  const traceId = props.log?.trace_id;
  if (!traceId) return;
  emit("filter-trace", traceId);
};

// Match the logs table's j/k triage grammar inside the open sheet so operators
// can step through consecutive logs without closing and reopening the drawer.
const isTypingTarget = (el: EventTarget | null): boolean => {
  if (!(el instanceof HTMLElement)) return false;
  const tag = el.tagName;
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || el.isContentEditable;
};

useEventListener(window, "keydown", (e: KeyboardEvent) => {
  if (!props.open || e.metaKey || e.ctrlKey || e.altKey) return;
  if (isTypingTarget(e.target)) return;
  if (e.key === "j" || e.key === "]") {
    if (props.hasNext && !props.loading) {
      e.preventDefault();
      emit("next");
    }
  } else if (e.key === "k" || e.key === "[") {
    if (props.hasPrev && !props.loading) {
      e.preventDefault();
      emit("prev");
    }
  }
});

// The sheet's default auto-focus lands on the first tabbable element, which is
// the request-ID copy button in the header. That left a pointer-less button
// focused on every open (and, before the app-level tooltip fix, its tooltip
// open). Focus the heading instead: it announces the panel to screen readers
// and keeps Tab order starting from the top of the content.
const titleRef = ref<HTMLElement | null>(null);
const handleOpenAutoFocus = (event: Event) => {
  event.preventDefault();
  titleRef.value?.focus();
};
</script>

<template>
  <Sheet :open="open" @update:open="emit('update:open', $event)">
    <SheetContent
      side="right"
      :size="isWide ? 'none' : '2xl'"
      :class="
        isWide
          ? 'w-full sm:max-w-[92vw] xl:max-w-[1440px] transition-[max-width] duration-200 motion-reduce:transition-none'
          : 'transition-[max-width] duration-200 motion-reduce:transition-none'
      "
      @open-auto-focus="handleOpenAutoFocus"
    >
      <SheetHeader class="py-3.5 sm:py-4">
        <div class="flex flex-col gap-2.5">
          <div class="flex items-start justify-between gap-3">
            <div class="flex items-start sm:items-center gap-2.5 sm:gap-3 min-w-0">
              <div class="icon-container p-1.5 shrink-0 text-primary">
                <Activity v-if="!isAuditLog && !isToolLog" class="size-4 sm:size-5" />
                <Shield v-else-if="isAuditLog" class="size-4 sm:size-5" />
                <Wrench v-else-if="isMcpLog" class="size-4 sm:size-5" />
                <Globe v-else-if="isWebSearchLog" class="size-4 sm:size-5" />
              </div>

              <div class="flex flex-col min-w-0">
                <!-- The visible heading and timestamp are the sheet's real
                     title/description; plain elements left the dialog unnamed. -->
                <DialogTitle
                  as-child
                  class="text-sm sm:text-base font-semibold text-foreground flex flex-wrap items-center gap-x-2 gap-y-1 outline-none min-w-0"
                >
                  <h2 ref="titleRef" tabindex="-1">
                    <span
                      class="truncate max-w-full"
                      :class="{ 'font-mono': sheetHeading.mono }"
                      :title="sheetHeading.text"
                    >
                      {{ sheetHeading.text }}
                    </span>
                    <span
                      class="text-[11px] font-semibold text-muted-foreground uppercase tracking-wider bg-muted/50 px-2 py-0.5 rounded-full border border-border/45 shrink-0"
                    >
                      {{
                        isAuditLog
                          ? t("nav.auditLogs")
                          : isMcpLog
                            ? t("nav.mcpLogs")
                            : isWebSearchLog
                              ? t("nav.webSearchLogs")
                              : t("nav.proxyLogs")
                      }}
                    </span>
                  </h2>
                </DialogTitle>
                <DialogDescription as-child class="text-xs mt-0.5">
                  <div class="flex items-center gap-2 text-xs text-muted-foreground mt-0.5">
                    <Clock class="size-3.5 shrink-0" />
                    <span class="font-mono tabular-nums truncate">{{
                      formatDate(log?.timestamp)
                    }}</span>
                  </div>
                </DialogDescription>
              </div>
            </div>

            <!-- Header utilities: prev/next log navigation + wide-mode toggle -->
            <div class="flex items-center gap-1.5 shrink-0">
              <div
                v-if="showNavControls"
                class="inline-flex items-center rounded-md border border-border/60 bg-background/60 p-0.5"
              >
                <Tooltip>
                  <TooltipTrigger as-child>
                    <button
                      type="button"
                      :disabled="!hasPrev || loading"
                      class="inline-flex size-7 items-center justify-center rounded-sm text-muted-foreground hover:text-foreground hover:bg-muted/60 disabled:opacity-35 disabled:pointer-events-none transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50"
                      :aria-label="t('logs.previousLog')"
                      @click="emit('prev')"
                    >
                      <ChevronLeft class="size-4" />
                    </button>
                  </TooltipTrigger>
                  <TooltipContent>{{ t("logs.previousLog") }} (K)</TooltipContent>
                </Tooltip>
                <span
                  v-if="positionLabel"
                  class="px-1.5 text-[11px] font-mono tabular-nums text-muted-foreground select-none"
                >
                  {{ positionLabel }}
                </span>
                <Tooltip>
                  <TooltipTrigger as-child>
                    <button
                      type="button"
                      :disabled="!hasNext || loading"
                      class="inline-flex size-7 items-center justify-center rounded-sm text-muted-foreground hover:text-foreground hover:bg-muted/60 disabled:opacity-35 disabled:pointer-events-none transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50"
                      :aria-label="t('logs.nextLog')"
                      @click="emit('next')"
                    >
                      <ChevronRight class="size-4" />
                    </button>
                  </TooltipTrigger>
                  <TooltipContent>{{ t("logs.nextLog") }} (J)</TooltipContent>
                </Tooltip>
              </div>

              <Tooltip>
                <TooltipTrigger as-child>
                  <button
                    type="button"
                    class="hidden lg:inline-flex size-8 items-center justify-center rounded-md border border-border/60 bg-background/60 text-muted-foreground hover:text-foreground hover:bg-muted/60 transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50"
                    :aria-pressed="isWide"
                    :aria-label="isWide ? t('logs.collapseSheet') : t('logs.expandSheet')"
                    @click="isWide = !isWide"
                  >
                    <Minimize2 v-if="isWide" class="size-3.5" />
                    <Maximize2 v-else class="size-3.5" />
                  </button>
                </TooltipTrigger>
                <TooltipContent>{{
                  isWide ? t("logs.collapseSheet") : t("logs.expandSheet")
                }}</TooltipContent>
              </Tooltip>
            </div>
          </div>

          <!-- Request ID, Trace ID, and Fallback Corridor -->
          <div class="flex flex-wrap items-center gap-2">
            <Badge
              variant="outline"
              class="font-mono text-xs bg-muted/35 text-muted-foreground py-1 sm:py-0.5 px-2.5 flex items-center gap-1.5 hover:border-muted-foreground/30 transition-colors border-border/55 min-h-8 sm:min-h-0 truncate max-w-full"
            >
              <span class="text-muted-foreground/70 shrink-0">{{ t("logs.requestId") }}:</span>
              <span class="truncate">{{ log?.request_id }}</span>
              <Tooltip>
                <TooltipTrigger as-child>
                  <button
                    @click="copyId"
                    class="hover:text-foreground transition-colors cursor-pointer shrink-0 flex items-center justify-center min-h-8 min-w-8 sm:min-h-6 sm:min-w-6 p-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring/50"
                    :aria-label="
                      copiedId
                        ? `${t('logs.requestId')}: ${t('common.copied')}`
                        : `${t('logs.requestId')}: ${t('common.copy')}`
                    "
                  >
                    <Check v-if="copiedId" class="w-3.5 h-3.5 text-status-success" />
                    <Copy v-else class="w-3.5 h-3.5" />
                  </button>
                </TooltipTrigger>
                <TooltipContent>{{
                  copiedId ? t("common.copied") : t("common.copy")
                }}</TooltipContent>
              </Tooltip>
            </Badge>

            <!-- Trace id: the join key to the exported trace, when the row has one -->
            <Badge
              v-if="log?.trace_id"
              variant="outline"
              class="font-mono text-xs bg-muted/35 text-muted-foreground py-1 sm:py-0.5 px-2.5 flex items-center gap-1.5 hover:border-muted-foreground/30 transition-colors border-border/55 min-h-8 sm:min-h-0 truncate max-w-full"
            >
              <span class="text-muted-foreground/70 shrink-0">{{ t("logs.traceId") }}:</span>
              <span class="truncate">{{ log.trace_id }}</span>
              <Tooltip>
                <TooltipTrigger as-child>
                  <button
                    @click="copyTraceId"
                    class="hover:text-foreground transition-colors cursor-pointer shrink-0 flex items-center justify-center min-h-8 min-w-8 sm:min-h-6 sm:min-w-6 p-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring/50"
                    :aria-label="
                      copiedTraceId
                        ? `${t('logs.traceId')}: ${t('common.copied')}`
                        : `${t('logs.traceId')}: ${t('common.copy')}`
                    "
                  >
                    <Check v-if="copiedTraceId" class="w-3.5 h-3.5 text-status-success" />
                    <Copy v-else class="w-3.5 h-3.5" />
                  </button>
                </TooltipTrigger>
                <TooltipContent>{{
                  copiedTraceId ? t("common.copied") : t("common.copy")
                }}</TooltipContent>
              </Tooltip>
              <Tooltip>
                <TooltipTrigger as-child>
                  <button
                    @click="applyTraceFilter"
                    class="hover:text-foreground transition-colors cursor-pointer shrink-0 flex items-center justify-center min-h-8 min-w-8 sm:min-h-6 sm:min-w-6 p-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring/50"
                    :aria-label="t('logs.filterByTrace')"
                  >
                    <Filter class="w-3.5 h-3.5" />
                  </button>
                </TooltipTrigger>
                <TooltipContent>{{ t("logs.filterByTrace") }}</TooltipContent>
              </Tooltip>
            </Badge>

            <!-- Provider handoff: the one functional magenta signal in the sheet. -->
            <Badge
              v-if="fallbackCount > 0"
              class="text-xs font-semibold py-0.5 px-2.5 border bg-corridor-magenta/12 border-corridor-magenta/30 text-corridor-magenta"
              :title="t('logs.fallbackAttempts')"
            >
              <CornerDownRight class="size-3 me-1" aria-hidden="true" />
              {{ t("logs.fallbackFilter") }}
              <span class="font-mono tabular-nums">{{ fallbackCount }}</span>
            </Badge>
          </div>
        </div>
      </SheetHeader>

      <!-- Subtle top loading indicator when stepping between logs -->
      <div v-if="loading" class="h-0.5 w-full overflow-hidden bg-primary/15 shrink-0">
        <div class="h-full w-1/3 bg-primary animate-pulse" />
      </div>

      <!-- Scrollable content area -->
      <div
        v-if="log"
        class="flex-1 overflow-y-auto p-4 sm:p-5 space-y-4 transition-opacity duration-150"
        :class="{ 'opacity-60 pointer-events-none': loading }"
      >
        <!-- Metrics spec sheet -->
        <LogDetailsMetrics :log="log" />

        <!-- Main Content: I/O tabs component -->
        <LogDetailsIO :log="log" />
      </div>
    </SheetContent>
  </Sheet>
</template>
