<script setup lang="ts">
import { computed, ref } from "vue";
import { useI18n } from "vue-i18n";
import JsonViewer from "@/components/common/JsonViewer.vue";
import LogCollapsibleRow from "@/components/common/LogCollapsibleRow.vue";
import LogRequestView from "@/components/common/LogRequestView.vue";
import LogResponseView from "@/components/common/LogResponseView.vue";
import StatusBadge from "@/components/common/StatusBadge.vue";
import { Badge } from "@/components/ui/badge";
import type { LogRead } from "@/types/schemas";
import {
  bodySentinel,
  bodySentinelMessage,
  contentScrubbed,
  hasPayload,
  isRecord,
} from "@/utils/logFormat";
import { Brackets, Clock, Code, Database, Globe, Server, Terminal } from "@lucide/vue";

const props = withDefaults(
  defineProps<{
    log: LogRead;
    layout?: "split" | "stacked";
  }>(),
  { layout: "split" }
);

const ioGridClass = computed(() =>
  props.layout === "stacked" ? "grid-cols-1" : "grid-cols-1 lg:grid-cols-2"
);

const { t } = useI18n();

// Audit raw accordions
const showRawRequestHeaders = ref(false);
const showRawResponseHeaders = ref(false);

// Log type detection
const isMcpLog = computed(() => props.log?.log_type === "mcp");
const isWebSearchLog = computed(() => props.log?.log_type === "web_search");
const isAuditLog = computed(() => props.log?.log_type === "audit");

const hasRequestBody = computed(() => hasPayload(props.log?.request_body));

const hasResponseBody = computed(() => hasPayload(props.log?.response_body));

// MCP log data
const mcpMetadata = computed(() => {
  if (!isMcpLog.value || !props.log?.log_metadata) return null;
  const meta = props.log.log_metadata as Record<string, unknown>;
  // Body logging off replaces arguments/results with a sentinel object; keep
  // them out of the JSON viewer and explain the marker instead.
  const argumentsSentinel = bodySentinel(meta.mcp_arguments);
  const resultSentinel = bodySentinel(meta.mcp_result_summary);
  return {
    server: (meta.mcp_server as string) || props.log.model || "-",
    operation: meta.mcp_operation as string | undefined,
    resourceType: meta.mcp_resource_type as string | undefined,
    resourceName: meta.mcp_resource_name as string | undefined,
    arguments: isRecord(meta.mcp_arguments) && !argumentsSentinel ? meta.mcp_arguments : undefined,
    resultSummary:
      isRecord(meta.mcp_result_summary) && !resultSentinel ? meta.mcp_result_summary : undefined,
    argumentsSentinel,
    resultSentinel,
  };
});

// Web Search log data. Body logging off replaces query/results with a marker
// object, so guard the types instead of blindly casting.
const webSearchMetadata = computed(() => {
  if (!isWebSearchLog.value || !props.log?.log_metadata) return null;
  const meta = props.log.log_metadata as Record<string, unknown>;
  return {
    query: typeof meta.web_search_query === "string" ? meta.web_search_query : undefined,
    queryScrubbed: contentScrubbed(meta.web_search_query),
    status: meta.web_search_status as string | undefined,
    resultCount: meta.web_search_result_count as number | undefined,
    results: Array.isArray(meta.web_search_results) ? meta.web_search_results : undefined,
    provider: meta.web_search_provider as string | undefined,
    maxUses: meta.web_search_max_uses as number | undefined,
    currentUse: meta.web_search_current_use as number | undefined,
  };
});

// Format MCP operation type for display
const formatMcpOperation = (op: string | undefined): string => {
  if (!op) return "";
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
</script>

<template>
  <div v-if="log" class="space-y-6">
    <!-- 0. AUDIT LOG VIEW -->
    <template v-if="isAuditLog">
      <div class="grid gap-6 items-start io-column" :class="ioGridClass">
        <!-- A. Request Column -->
        <div class="space-y-4">
          <div class="flex items-center justify-between pb-2 border-b border-border/60">
            <h3 class="font-semibold text-base text-foreground flex items-center gap-2">
              <Database class="size-4 text-muted-foreground" />
              <span>{{ t("logs.request") }}</span>
            </h3>
          </div>

          <!-- Request parameters/Headers/Body -->
          <div class="space-y-4">
            <!-- Headers Accordion -->
            <LogCollapsibleRow
              :open="showRawRequestHeaders"
              chevron-position="end"
              button-class="w-full flex items-center justify-between p-3.5 text-xs font-semibold text-muted-foreground hover:bg-muted/20 transition-colors uppercase tracking-wider cursor-pointer max-sm:min-h-11"
              chevron-class="size-4 text-muted-foreground/60"
              content-class="p-3 border-t border-border/25"
              @toggle="showRawRequestHeaders = !showRawRequestHeaders"
            >
              <template #header>
                <Database class="size-3.5" />
                {{ t("logs.requestHeaders") }}
              </template>
              <JsonViewer :data="log.request_headers" maxHeight="max-h-60" flat />
            </LogCollapsibleRow>

            <!-- Request Body View -->
            <div class="space-y-2">
              <h4
                class="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground flex items-center gap-2"
              >
                <Code class="size-3.5" />
                {{ t("logs.requestBody") }}
              </h4>
              <div
                v-if="hasRequestBody"
                class="border border-border/50 rounded-lg overflow-hidden bg-background/45 p-3"
              >
                <JsonViewer :data="log.request_body" maxHeight="max-h-[500px]" :deep="3" flat />
              </div>
              <div
                v-else
                class="text-xs italic text-muted-foreground bg-muted/10 border border-dashed border-border/50 p-4 rounded-lg text-center"
              >
                {{ t("logs.noRequestBody") }}
              </div>
            </div>
          </div>
        </div>

        <!-- B. Response Column -->
        <div class="space-y-4">
          <div class="flex items-center justify-between pb-2 border-b border-border/60">
            <h3 class="font-semibold text-base text-foreground flex items-center gap-2">
              <Terminal class="size-4 text-muted-foreground" />
              <span>{{ t("logs.response") }}</span>
            </h3>
          </div>

          <!-- Response parameters/Headers/Body -->
          <div class="space-y-4">
            <!-- Headers Accordion -->
            <LogCollapsibleRow
              :open="showRawResponseHeaders"
              chevron-position="end"
              button-class="w-full flex items-center justify-between p-3.5 text-xs font-semibold text-muted-foreground hover:bg-muted/20 transition-colors uppercase tracking-wider cursor-pointer max-sm:min-h-11"
              chevron-class="size-4 text-muted-foreground/60"
              content-class="p-3 border-t border-border/25"
              @toggle="showRawResponseHeaders = !showRawResponseHeaders"
            >
              <template #header>
                <Database class="size-3.5" />
                {{ t("logs.responseHeaders") }}
              </template>
              <JsonViewer :data="log.response_headers" maxHeight="max-h-60" flat />
            </LogCollapsibleRow>

            <!-- Response Body View -->
            <div class="space-y-2">
              <h4
                class="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground flex items-center gap-2"
              >
                <Brackets class="size-3.5" />
                {{ t("logs.responseBody") }}
              </h4>
              <div
                v-if="hasResponseBody"
                class="border border-border/50 rounded-lg overflow-hidden bg-background/45 p-3"
              >
                <JsonViewer :data="log.response_body" maxHeight="max-h-[500px]" :deep="3" flat />
              </div>
              <div
                v-else
                class="text-xs italic text-muted-foreground bg-muted/10 border border-dashed border-border/50 p-4 rounded-lg text-center"
              >
                {{ t("logs.noResponseBody") }}
              </div>
            </div>
          </div>
        </div>
      </div>
    </template>

    <!-- 1. MCP LOG VIEW -->
    <template v-else-if="isMcpLog && mcpMetadata">
      <div class="space-y-4">
        <div class="flex items-center gap-2 pb-2 border-b border-border/60">
          <div class="icon-container icon-container-sm shrink-0 text-primary">
            <Server class="size-4" />
          </div>
          <h3 class="font-semibold text-base flex items-center gap-2">
            <span>{{ t("logs.mcpServer") }}</span>
          </h3>
          <Badge variant="secondary" class="font-medium">MCP</Badge>
        </div>

        <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
          <div
            class="bg-background/45 border border-border/50 rounded-lg p-4 flex flex-col gap-1.5"
          >
            <span
              class="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground"
              >{{ t("logs.server") }}</span
            >
            <span class="text-sm font-semibold font-mono text-foreground/90 truncate">{{
              mcpMetadata.server || "-"
            }}</span>
          </div>
          <div
            class="bg-background/45 border border-border/50 rounded-lg p-4 flex flex-col gap-1.5"
          >
            <span
              class="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground"
              >{{ t("logs.operation") }}</span
            >
            <span class="text-sm font-semibold text-foreground/90">{{
              formatMcpOperation(mcpMetadata.operation) || "-"
            }}</span>
          </div>
          <div
            class="bg-background/45 border border-border/50 rounded-lg p-4 flex flex-col gap-1.5"
          >
            <span
              class="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground"
              >{{ t("logs.resourceType") }}</span
            >
            <span class="text-sm font-semibold font-mono text-foreground/90 truncate">{{
              mcpMetadata.resourceType || "-"
            }}</span>
          </div>
          <div
            class="bg-background/45 border border-border/50 rounded-lg p-4 flex flex-col gap-1.5"
          >
            <span
              class="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground"
              >{{ t("logs.resourceName") }}</span
            >
            <span class="text-sm font-semibold font-mono text-foreground/90 truncate">{{
              mcpMetadata.resourceName || "-"
            }}</span>
          </div>
        </div>

        <div class="grid grid-cols-1 gap-6 mt-4">
          <!-- Arguments -->
          <JsonViewer
            v-if="mcpMetadata.arguments && Object.keys(mcpMetadata.arguments).length > 0"
            :data="mcpMetadata.arguments"
            :label="t('logs.mcpArguments')"
            max-height="max-h-[300px]"
          />
          <p
            v-else-if="mcpMetadata.argumentsSentinel"
            class="text-xs italic text-muted-foreground bg-muted/10 border border-dashed border-border/50 p-4 rounded-lg text-center"
          >
            {{ bodySentinelMessage(mcpMetadata.argumentsSentinel, t) }}
          </p>

          <!-- Result Summary -->
          <JsonViewer
            v-if="mcpMetadata.resultSummary && Object.keys(mcpMetadata.resultSummary).length > 0"
            :data="mcpMetadata.resultSummary"
            :label="t('logs.mcpResult')"
            max-height="max-h-[500px]"
          />
          <p
            v-else-if="mcpMetadata.resultSentinel"
            class="text-xs italic text-muted-foreground bg-muted/10 border border-dashed border-border/50 p-4 rounded-lg text-center"
          >
            {{ bodySentinelMessage(mcpMetadata.resultSentinel, t) }}
          </p>
        </div>
      </div>
    </template>

    <!-- 2. WEB SEARCH LOG VIEW -->
    <template v-else-if="isWebSearchLog && webSearchMetadata">
      <div class="space-y-4">
        <div class="flex items-center gap-2 pb-2 border-b border-border/60">
          <div class="icon-container icon-container-sm shrink-0 text-primary">
            <Globe class="size-4" />
          </div>
          <h3 class="font-semibold text-base flex items-center gap-2">
            <span>{{ t("logs.searchQuery") }}</span>
          </h3>
          <Badge variant="secondary" class="font-medium">{{ t("logs.webSearch") }}</Badge>
        </div>

        <div class="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div
            class="bg-background/45 border border-border/50 rounded-lg p-4 flex flex-col gap-1.5"
          >
            <span
              class="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground"
              >{{ t("logs.status") }}</span
            >
            <StatusBadge
              v-if="webSearchMetadata.status"
              :status="webSearchMetadata.status === 'success' ? 'success' : 'error'"
              class="self-start"
            >
              {{ webSearchMetadata.status === "success" ? t("common.success") : t("common.error") }}
            </StatusBadge>
            <span v-else class="self-start text-xs text-muted-foreground">—</span>
          </div>
          <div
            class="bg-background/45 border border-border/50 rounded-lg p-4 flex flex-col gap-1.5"
          >
            <span
              class="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground"
              >{{ t("logs.provider") }}</span
            >
            <span class="text-sm font-semibold font-mono text-foreground/90 capitalize">{{
              webSearchMetadata.provider || "-"
            }}</span>
          </div>
          <div
            class="bg-background/45 border border-border/50 rounded-lg p-4 flex flex-col gap-1.5"
          >
            <span
              class="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground"
              >{{ t("logs.resultCount") }}</span
            >
            <span class="text-sm font-semibold font-mono text-foreground/90">{{
              webSearchMetadata.resultCount ?? 0
            }}</span>
          </div>
        </div>

        <div
          v-if="webSearchMetadata.query"
          class="bg-background/45 border border-border/50 rounded-lg p-4"
        >
          <span class="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">{{
            t("logs.query")
          }}</span>
          <p class="text-sm font-semibold mt-1 text-foreground/90">
            {{ webSearchMetadata.query }}
          </p>
        </div>

        <!-- The row's content is missing rather than empty: name the switch that
             removed it instead of leaving a blank panel. -->
        <p
          v-else-if="webSearchMetadata.queryScrubbed"
          class="text-xs text-muted-foreground bg-muted/10 border border-border/50 px-3 py-2 rounded-lg"
        >
          {{ t("logs.webSearchQueryNotStoredHint") }}
        </p>

        <!-- Usage Info -->
        <div
          v-if="webSearchMetadata.maxUses !== undefined"
          class="flex items-center gap-2 text-xs text-muted-foreground bg-muted/10 border border-border/50 px-3 py-2 rounded-lg self-start inline-flex"
        >
          <Clock class="size-3.5" />
          <span>{{ t("logs.webSearchUsage") }}:</span>
          <span class="font-mono font-semibold"
            >{{ webSearchMetadata.currentUse ?? 0 }} / {{ webSearchMetadata.maxUses }}</span
          >
        </div>

        <!-- Search Results -->
        <JsonViewer
          v-if="webSearchMetadata.results && webSearchMetadata.results.length > 0"
          :data="webSearchMetadata.results"
          :label="t('logs.webSearchResults')"
          max-height="max-h-[500px]"
        />
      </div>
    </template>

    <!-- 3. STANDARD REQUEST/RESPONSE VIEW (chat, images, embeddings, audio) -->
    <template v-else>
      <div class="grid gap-6 items-start io-column" :class="ioGridClass">
        <LogRequestView :log="log" />
        <LogResponseView :log="log" />
      </div>
    </template>
  </div>
</template>

<style scoped>
/* CSS containment for independent layout regions */
.io-column {
  contain: content;
}
</style>
