<script setup lang="ts">
import { useClipboard } from "@vueuse/core";
import {
  Activity,
  Check,
  Clock,
  Copy,
  CornerDownRight,
  Filter,
  Globe,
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
import type { LogRead } from "@/types/schemas";
import { formatDate } from "@/utils/format";

const props = defineProps<{
  log: LogRead | null;
  open: boolean;
}>();

const emit = defineEmits<{
  "update:open": [value: boolean];
  "filter-trace": [traceId: string];
}>();

const { t } = useI18n();
const { copy, copied: copiedId } = useClipboard({ legacy: true });
const { copy: copyTrace, copied: copiedTraceId } = useClipboard({ legacy: true });

const isAuditLog = computed(() => props.log?.log_type === "audit");
const isMcpLog = computed(() => props.log?.log_type === "mcp");
const isWebSearchLog = computed(() => props.log?.log_type === "web_search");
const isToolLog = computed(() => isMcpLog.value || isWebSearchLog.value);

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
    <SheetContent side="right" size="2xl" @open-auto-focus="handleOpenAutoFocus">
      <SheetHeader>
        <div class="flex flex-col gap-3 sm:gap-3.5">
          <div class="flex items-start sm:items-center gap-2.5 sm:gap-3">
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
                class="text-sm sm:text-base font-semibold text-foreground flex flex-wrap items-center gap-x-2 gap-y-1 outline-none"
              >
                <h2 ref="titleRef" tabindex="-1">
                  <span>{{ t("logs.viewDetails") }}</span>
                  <span
                    class="text-[11px] font-semibold text-muted-foreground uppercase tracking-wider bg-muted/50 px-2 py-0.5 rounded-full border border-border/45"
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
              <DialogDescription as-child class="text-xs mt-1">
                <div class="flex items-center gap-2 text-xs text-muted-foreground mt-1">
                  <Clock class="size-3.5 shrink-0" />
                  <span class="font-mono truncate">{{ formatDate(log?.timestamp) }}</span>
                </div>
              </DialogDescription>
            </div>
          </div>

          <!-- Request ID and HTTP status -->
          <div class="flex flex-wrap items-center gap-2">
            <span class="text-xs text-muted-foreground font-medium shrink-0"
              >{{ t("logs.requestId") }}:</span
            >
            <Badge
              variant="outline"
              class="font-mono text-xs bg-muted/35 text-muted-foreground py-1 sm:py-0.5 px-2.5 flex items-center gap-2 hover:border-muted-foreground/30 transition-colors border-border/55 min-h-8 sm:min-h-0 truncate max-w-full"
            >
              <span class="truncate">{{ log?.request_id }}</span>
              <Tooltip>
                <TooltipTrigger as-child>
                  <button
                    @click="copyId"
                    class="hover:text-foreground transition-colors cursor-pointer shrink-0 flex items-center justify-center min-h-8 min-w-8 sm:min-h-6 sm:min-w-6 p-1 sm:p-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring/50"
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
              class="font-mono text-xs bg-muted/35 text-muted-foreground py-1 sm:py-0.5 px-2.5 flex items-center gap-2 hover:border-muted-foreground/30 transition-colors border-border/55 min-h-8 sm:min-h-0 truncate max-w-full"
            >
              <span class="text-muted-foreground/70 shrink-0">{{ t("logs.traceId") }}:</span>
              <span class="truncate">{{ log.trace_id }}</span>
              <Tooltip>
                <TooltipTrigger as-child>
                  <button
                    @click="copyTraceId"
                    class="hover:text-foreground transition-colors cursor-pointer shrink-0 flex items-center justify-center min-h-8 min-w-8 sm:min-h-6 sm:min-w-6 p-1 sm:p-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring/50"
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
                    class="hover:text-foreground transition-colors cursor-pointer shrink-0 flex items-center justify-center min-h-8 min-w-8 sm:min-h-6 sm:min-w-6 p-1 sm:p-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring/50"
                    :aria-label="t('logs.filterByTrace')"
                  >
                    <Filter class="w-3.5 h-3.5" />
                  </button>
                </TooltipTrigger>
                <TooltipContent>{{ t("logs.filterByTrace") }}</TooltipContent>
              </Tooltip>
            </Badge>

            <Badge
              v-if="log?.status_code"
              :class="[
                'text-xs font-semibold py-0.5 px-2.5 font-mono border',
                log.status_code >= 200 && log.status_code < 300
                  ? 'bg-status-success/15 border-status-success/30 text-status-success'
                  : log.status_code >= 400 && log.status_code < 500
                    ? 'bg-status-warning/15 border-status-warning/30 text-status-warning'
                    : 'bg-status-error/15 border-status-error/30 text-status-error',
              ]"
            >
              HTTP {{ log.status_code }}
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

      <!-- Scrollable content area -->
      <div v-if="log" class="flex-1 overflow-y-auto p-4 sm:p-6 space-y-4 sm:space-y-6">
        <!-- Metrics spec sheet -->
        <LogDetailsMetrics :log="log" />

        <!-- Main Content: I/O tabs component -->
        <LogDetailsIO :log="log" />
      </div>
    </SheetContent>
  </Sheet>
</template>
