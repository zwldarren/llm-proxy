<script setup lang="ts">
import {
  Activity,
  Clock,
  Coins,
  Cpu,
  CornerDownRight,
  Globe,
  Search,
  Server,
  Shield,
  User,
  Wrench,
} from "@lucide/vue";
import { computed } from "vue";
import { useI18n } from "vue-i18n";
import StatusBadge from "@/components/common/StatusBadge.vue";
import MetricCell from "@/components/common/MetricCell.vue";
import { useAuditLabels } from "@/composables/useAuditLabels";
import { Badge } from "@/components/ui/badge";
import BrandMark from "@/components/common/BrandMark.vue";
import type { LogRead } from "@/types/schemas";
import { formatCost, formatDuration, formatTokens, getActor } from "@/utils/format";
import { providerIcon } from "@/utils/icons";
import { asString, contentScrubbed } from "@/utils/logFormat";
import { auditActionLabel as buildAuditActionLabel } from "@/utils/auditAction";
import {
  cachedTokens,
  completionTokens,
  costUsd,
  promptTokens,
  tokenBreakdown,
  ttftMs,
} from "@/utils/logEntryAccessors";

const props = defineProps<{
  log: LogRead;
}>();

const { t } = useI18n();

const isAuditLog = computed(() => props.log.log_type === "audit");
const isMcpLog = computed(() => props.log.log_type === "mcp");
const isWebSearchLog = computed(() => props.log.log_type === "web_search");
const isToolLog = computed(() => isMcpLog.value || isWebSearchLog.value);
const isStreaming = computed(() => props.log.log_metadata?.streaming === true);

// Audit semantic labels (backend-derived, with client-side fallback)
const { formatEventType, formatActionCategory, formatResourceType, formatOutcome, outcomeStatus } =
  useAuditLabels();

// Prefer the backend's curated action classification (action_category +
// resource_type) and fall back to endpoint-derived labels for legacy logs.
// The composition lives in utils/auditAction so the list and detail agree.
const auditActionLabel = computed(() =>
  buildAuditActionLabel(props.log, {
    translate: t,
    formatActionCategory,
    formatResourceType,
  })
);

// Provider model name (actual model sent to provider API)
const providerModelName = computed(() => {
  if (!props.log.log_metadata) return null;
  const val = props.log.log_metadata.provider_model_name;
  return typeof val === "string" ? val : null;
});

// TTFT, token chips and TPS all resolve through logEntryAccessors so the
// metrics panel agrees with the list rows and the response view. A missing
// count renders an em dash (formatTokens) and the tooltip says it was not reported,
// so a provider-reported zero is never mistaken for an absent measurement.
const tokenLabel = (value: number | null): string =>
  value == null ? t("logs.notReported") : formatTokens(value);

const tokenTitle = computed(
  () =>
    `${t("logs.inputTokens")}: ${tokenLabel(promptTokens(props.log))} | ` +
    `${t("logs.outputTokens")}: ${tokenLabel(completionTokens(props.log))}`
);

const costTitle = computed(() => (costUsd(props.log) == null ? t("logs.notReported") : undefined));

// Calculate TPS (tokens per second)
const tps = computed(() => {
  const completion = completionTokens(props.log);
  const responseTime = props.log.response_time_ms;
  if (!completion || !responseTime || responseTime <= 0) return null;
  return Math.round((completion / responseTime) * 1000);
});

// Cache savings
const cacheSavings = computed((): number | null => {
  const val = props.log.log_metadata?.cache_savings_usd;
  return typeof val === "number" ? val : null;
});

// MCP log metadata
const mcpMetadata = computed(() => {
  if (!isMcpLog.value || !props.log.log_metadata) return null;
  const meta = props.log.log_metadata as Record<string, unknown>;
  return {
    server: (meta.mcp_server as string) || props.log.model || "-",
    operation: meta.mcp_operation as string | undefined,
    resourceType: meta.mcp_resource_type as string | undefined,
    resourceName: meta.mcp_resource_name as string | undefined,
  };
});

// Format MCP operation type for display
const formatMcpOperation = (op: string | undefined): string => {
  if (!op) return "-";
  const mapping: Record<string, string> = {
    tool_call: t("logs.toolCall"),
    tool_list: t("logs.toolList"),
    resource_read: t("logs.resourceRead"),
    resource_list: t("logs.resourceList"),
    prompt_get: t("logs.promptGet"),
    prompt_list: t("logs.promptList"),
  };
  return mapping[op] || op;
};

// Web Search log metadata
const webSearchMetadata = computed(() => {
  if (!isWebSearchLog.value || !props.log.log_metadata) return null;
  const meta = props.log.log_metadata as Record<string, unknown>;
  return {
    query: asString(meta.web_search_query),
    queryScrubbed: contentScrubbed(meta.web_search_query),
    status: meta.web_search_status as string | undefined,
    resultCount: (meta.web_search_result_count as number) ?? 0,
    provider: meta.web_search_provider as string | undefined,
    maxUses: meta.web_search_max_uses as number | undefined,
    currentUse: meta.web_search_current_use as number | undefined,
  };
});

// Status code → semantic color (success / warning / error) for the hero number
const statusColorClass = computed(() => {
  const code = props.log.status_code;
  if (code && code >= 200 && code < 300) return "text-status-success";
  if (code && code >= 400 && code < 500) return "text-status-warning";
  if (code) return "text-status-error";
  return "text-muted-foreground";
});
</script>

<template>
  <!-- Editorial spec-sheet: one inset instrument panel with hairline-divided
       cells, deliberately flush inside the sheet instead of a card-in-card. -->
  <div class="rounded-lg border border-border/50 overflow-hidden bg-border/40">
    <div class="grid grid-cols-2 lg:grid-cols-4 gap-px">
      <!-- 1. PROXY LOG METRICS -->
      <template v-if="!isAuditLog && !isToolLog">
        <!-- Cell: Model & Provider -->
        <MetricCell :label="t('logs.model')">
          <template #icon><Cpu class="size-3 text-muted-foreground/50" /></template>
          <div class="flex flex-col gap-1 sm:gap-1.5 mt-1 min-w-0">
            <span
              class="text-xs sm:text-sm font-semibold truncate text-foreground"
              :title="log.model || ''"
            >
              {{ log.model || "—" }}
            </span>
            <div
              v-if="providerModelName && providerModelName !== log.model"
              class="flex items-center gap-1 text-[11px] text-muted-foreground font-mono"
              :title="t('logs.providerModel')"
            >
              <CornerDownRight class="size-3 text-muted-foreground/50 shrink-0" />
              <span class="truncate">{{ providerModelName }}</span>
            </div>
            <div v-if="log.provider" class="flex items-center gap-1.5 mt-0.5">
              <BrandMark
                size="xs"
                shape="pill"
                :icon="providerIcon({ type: log.provider })"
                :label="log.provider"
              />
              <span class="text-[11px] text-muted-foreground font-medium capitalize">{{
                log.provider
              }}</span>
            </div>
          </div>
        </MetricCell>

        <!-- Cell: Status & Request -->
        <MetricCell :label="t('logs.status')">
          <template #icon><Activity class="size-3 text-muted-foreground/50" /></template>
          <div class="flex flex-col gap-1 mt-1 min-w-0">
            <div class="flex items-center gap-2">
              <span :class="['text-metric', statusColorClass]">
                {{ log.status_code || "—" }}
              </span>
              <!-- Same chip the log list paints for a method: a neutral outline
                   Badge here made POST look like a different kind of token
                   from one screen to the next. -->
              <StatusBadge v-if="log.method" variant="http" :http-method="log.method">
                {{ log.method }}
              </StatusBadge>
            </div>
            <span
              class="text-[11px] text-muted-foreground truncate font-mono mt-0.5"
              :title="log.endpoint || ''"
            >
              {{ log.endpoint }}
            </span>
          </div>
        </MetricCell>

        <!-- Cell: Duration & Performance -->
        <MetricCell :label="t('logs.duration')">
          <template #icon><Clock class="size-3 text-muted-foreground/50" /></template>
          <div class="flex flex-col gap-1.5 mt-1">
            <span class="text-metric text-foreground">
              {{ formatDuration(log.response_time_ms) }}
            </span>
            <div class="flex items-center gap-1.5 flex-wrap">
              <span
                v-if="ttftMs(log) !== null"
                class="text-[11px] text-muted-foreground font-mono"
                :title="t('logs.ttft')"
              >
                TTFT {{ ttftMs(log) }}ms
              </span>
              <span
                v-if="ttftMs(log) !== null && tps !== null"
                class="text-[11px] text-muted-foreground"
                >·</span
              >
              <span
                v-if="tps !== null"
                class="text-[11px] text-muted-foreground font-mono"
                :title="t('logs.tps')"
              >
                {{ tps }} tok/s
              </span>
              <span
                v-if="isStreaming"
                class="text-[11px] bg-action-blue/10 border border-action-blue/20 text-action-blue font-medium px-1.5 py-0.5 rounded"
              >
                {{ t("logs.streamBadge") }}
              </span>
            </div>
          </div>
        </MetricCell>

        <!-- Cell: Tokens & Cost -->
        <MetricCell :label="t('logs.cost')">
          <template #icon><Coins class="size-3 text-muted-foreground/50" /></template>
          <div class="flex flex-col gap-1.5 mt-1">
            <span class="text-metric text-foreground" :title="costTitle">
              {{ formatCost(costUsd(log)) }}
            </span>
            <div class="flex items-center gap-1.5 flex-wrap">
              <span class="text-[11px] text-muted-foreground font-mono" :title="tokenTitle">
                {{ tokenBreakdown(log) }}
              </span>
              <span
                v-if="cacheSavings !== null"
                class="text-[11px] font-semibold bg-status-success/15 border border-status-success/30 text-status-success px-1.5 py-0.5 rounded"
                :title="`${t('logs.cacheSavings')}: -${formatCost(cacheSavings)}`"
              >
                {{ t("logs.saved") }} {{ formatCost(cacheSavings) }}
              </span>
              <span
                v-if="(cachedTokens(log) ?? 0) > 0"
                class="text-[11px] font-semibold bg-action-blue/15 border border-action-blue/30 text-action-blue px-1.5 py-0.5 rounded"
                :title="`${t('logs.cachedTokens')}: ${formatTokens(cachedTokens(log))}`"
              >
                {{ t("logs.cachedTokens") }} {{ formatTokens(cachedTokens(log)) }}
              </span>
            </div>
          </div>
        </MetricCell>
      </template>

      <!-- 2. AUDIT LOG METRICS -->
      <template v-else-if="isAuditLog">
        <!-- Cell: Action -->
        <MetricCell :label="t('logs.action')">
          <template #icon><Shield class="size-3 text-muted-foreground/50" /></template>
          <div class="flex flex-col gap-1.5 mt-1 min-w-0">
            <span
              class="text-xs sm:text-sm font-semibold font-mono truncate text-foreground"
              :title="auditActionLabel"
            >
              {{ auditActionLabel }}
            </span>
            <div class="flex items-center gap-1.5 flex-wrap">
              <StatusBadge v-if="log.method" variant="http" :http-method="log.method">
                {{ log.method }}
              </StatusBadge>
              <Badge v-if="log.event_type" variant="secondary" class="text-[11px] font-medium py-0">
                {{ formatEventType(log.event_type) }}
              </Badge>
            </div>
          </div>
        </MetricCell>

        <!-- Cell: Actor -->
        <MetricCell :label="t('logs.actor')">
          <template #icon><User class="size-3 text-muted-foreground/50" /></template>
          <div class="flex flex-col gap-1 mt-1 min-w-0">
            <span
              class="text-xs sm:text-sm font-semibold text-foreground truncate"
              :title="getActor(log)"
            >
              {{ getActor(log) }}
            </span>
            <span
              v-if="log.client_ip"
              class="text-[11px] text-muted-foreground font-mono truncate"
              :title="t('logs.ipAddress')"
            >
              {{ log.client_ip }}
            </span>
          </div>
        </MetricCell>

        <!-- Cell: Status -->
        <MetricCell :label="t('logs.status')">
          <template #icon><Activity class="size-3 text-muted-foreground/50" /></template>
          <div class="flex flex-col gap-1 mt-1 min-w-0">
            <span :class="['text-metric', statusColorClass]">
              {{ log.status_code || "—" }}
            </span>
            <StatusBadge
              v-if="log.outcome"
              variant="status"
              :status="outcomeStatus(log.outcome)"
              class="self-start mt-0.5"
            >
              {{ formatOutcome(log.outcome) }}
            </StatusBadge>
            <span
              class="text-[11px] text-muted-foreground truncate font-mono mt-0.5"
              :title="log.endpoint || ''"
            >
              {{ log.endpoint }}
            </span>
          </div>
        </MetricCell>

        <!-- Cell: Latency -->
        <MetricCell :label="t('logs.latency')">
          <template #icon><Clock class="size-3 text-muted-foreground/50" /></template>
          <div class="flex flex-col gap-1 mt-1">
            <span class="text-metric text-foreground">
              {{ formatDuration(log.response_time_ms) }}
            </span>
            <span class="text-[11px] text-muted-foreground font-mono">{{
              t("logs.duration")
            }}</span>
          </div>
        </MetricCell>
      </template>

      <!-- 3. MCP LOG METRICS -->
      <template v-else-if="isMcpLog && mcpMetadata">
        <!-- Cell: Server -->
        <MetricCell :label="t('logs.mcpServer')">
          <template #icon><Server class="size-3 text-muted-foreground/50" /></template>
          <div class="flex flex-col gap-1.5 mt-1 min-w-0">
            <span
              class="text-xs sm:text-sm font-semibold font-mono truncate text-foreground"
              :title="mcpMetadata.server"
            >
              {{ mcpMetadata.server }}
            </span>
            <span class="text-[11px] text-muted-foreground font-mono truncate">
              {{ t("logs.type") }}: {{ mcpMetadata.resourceType || "—" }}
            </span>
          </div>
        </MetricCell>

        <!-- Cell: Operation -->
        <MetricCell :label="t('logs.mcpOperation')">
          <template #icon><Wrench class="size-3 text-muted-foreground/50" /></template>
          <div class="flex flex-col gap-1.5 mt-1 min-w-0">
            <span class="text-xs sm:text-sm font-semibold text-foreground truncate">
              {{ formatMcpOperation(mcpMetadata.operation) }}
            </span>
            <span
              class="text-[11px] text-muted-foreground font-mono truncate max-w-full"
              :title="mcpMetadata.resourceName || ''"
            >
              {{ mcpMetadata.resourceName || "—" }}
            </span>
          </div>
        </MetricCell>

        <!-- Cell: Status -->
        <MetricCell :label="t('logs.status')">
          <template #icon><Activity class="size-3 text-muted-foreground/50" /></template>
          <div class="flex flex-col gap-1 mt-1">
            <span :class="['text-metric', statusColorClass]">
              {{ log.status_code || "—" }}
            </span>
            <span class="text-[11px] text-muted-foreground font-mono mt-0.5">
              {{ t("logs.httpCode") }}
            </span>
          </div>
        </MetricCell>

        <!-- Cell: Latency -->
        <MetricCell :label="t('logs.latency')">
          <template #icon><Clock class="size-3 text-muted-foreground/50" /></template>
          <div class="flex flex-col gap-1 mt-1">
            <span class="text-metric text-foreground">
              {{ formatDuration(log.response_time_ms) }}
            </span>
            <span class="text-[11px] text-muted-foreground font-mono">{{
              t("logs.duration")
            }}</span>
          </div>
        </MetricCell>
      </template>

      <!-- 4. WEB SEARCH LOG METRICS -->
      <template v-else-if="isWebSearchLog && webSearchMetadata">
        <!-- Cell: Search Query -->
        <MetricCell :label="t('logs.searchQuery')">
          <template #icon><Search class="size-3 text-muted-foreground/50" /></template>
          <div class="flex flex-col gap-1.5 mt-1 min-w-0">
            <span
              v-if="webSearchMetadata.query"
              class="text-xs sm:text-sm font-semibold font-mono truncate text-foreground"
              :title="webSearchMetadata.query"
            >
              {{ webSearchMetadata.query }}
            </span>
            <!-- The switch that removed the query is the only useful fact left, and
                 the I/O panel below spells it out in full. -->
            <span
              v-else-if="webSearchMetadata.queryScrubbed"
              class="text-xs text-muted-foreground leading-snug"
              :title="t('logs.webSearchQueryNotStoredHint')"
            >
              {{ t("logs.webSearchQueryNotStored") }}
            </span>
            <span v-else class="text-xs sm:text-sm font-semibold font-mono text-muted-foreground">
              —
            </span>
            <span
              v-if="!webSearchMetadata.queryScrubbed"
              class="text-[11px] text-muted-foreground font-mono truncate"
            >
              {{ t("logs.queryString") }}
            </span>
          </div>
        </MetricCell>

        <!-- Cell: Provider -->
        <MetricCell :label="t('logs.webSearchProvider')">
          <template #icon><Globe class="size-3 text-muted-foreground/50" /></template>
          <div class="flex flex-col gap-1.5 mt-1 min-w-0">
            <div class="flex items-center gap-1.5">
              <BrandMark
                size="xs"
                shape="pill"
                :icon="providerIcon({ type: log.provider || 'searxng' })"
                :label="log.provider || 'searxng'"
              />
              <span class="text-xs sm:text-sm font-semibold text-foreground capitalize truncate">{{
                log.provider || "searxng"
              }}</span>
            </div>
            <span class="text-[11px] text-muted-foreground font-mono">
              {{ t("logs.webSearchCount") }}: {{ webSearchMetadata.resultCount }}
            </span>
          </div>
        </MetricCell>

        <!-- Cell: Status -->
        <MetricCell :label="t('logs.webSearchStatus')">
          <template #icon><Activity class="size-3 text-muted-foreground/50" /></template>
          <div class="flex flex-col gap-1.5 mt-1 min-w-0">
            <StatusBadge
              v-if="webSearchMetadata.status"
              :status="webSearchMetadata.status === 'success' ? 'success' : 'error'"
              class="self-start"
            >
              {{ webSearchMetadata.status === "success" ? t("common.success") : t("common.error") }}
            </StatusBadge>
            <span v-else class="self-start text-xs text-muted-foreground">—</span>
            <span class="text-[11px] text-muted-foreground">
              {{ t("logs.httpCode") }}:
              <span class="font-mono">{{ log.status_code || "—" }}</span>
            </span>
          </div>
        </MetricCell>

        <!-- Cell: Latency -->
        <MetricCell :label="t('logs.latency')">
          <template #icon><Clock class="size-3 text-muted-foreground/50" /></template>
          <div class="flex flex-col gap-1 mt-1">
            <span class="text-metric text-foreground">
              {{ formatDuration(log.response_time_ms) }}
            </span>
            <span class="text-[11px] text-muted-foreground font-mono">{{
              t("logs.duration")
            }}</span>
          </div>
        </MetricCell>
      </template>
    </div>
  </div>
</template>
