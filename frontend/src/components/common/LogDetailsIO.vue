<script setup lang="ts">
import { AlertTriangle, Columns2, RefreshCw, RotateCcw, Rows2 } from "@lucide/vue";
import { useStorage } from "@vueuse/core";
import { computed, ref, watch } from "vue";
import { useI18n } from "vue-i18n";
import AttemptTimeline from "@/components/common/AttemptTimeline.vue";
import AuditInfoView from "@/components/common/AuditInfoView.vue";
import JsonViewer from "@/components/common/JsonViewer.vue";
import LogIOView from "@/components/common/LogIOView.vue";
import LogJudgePanel from "@/components/common/LogJudgePanel.vue";
import LogMetadataView from "@/components/common/LogMetadataView.vue";
import { Badge } from "@/components/ui/badge";
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import type {
  LogRead,
  LogRoutingMetadata,
  RetryAttempt,
  FallbackAttempt,
  RoutingJudgeMetadata,
} from "@/types/schemas";
import { bodySentinel, bodySentinelMessage } from "@/utils/logFormat";

const props = defineProps<{
  log: LogRead;
}>();

const { t } = useI18n();

// Body logging off (or an oversize/unreassembled body) makes the backend store
// a marker object in place of error_details payloads. Explain it rather than
// dumping the raw marker JSON.
const markerExplanation = (value: unknown): string | null =>
  bodySentinelMessage(bodySentinel(value), t) || null;

const errorDetails = computed<Record<string, unknown> | undefined>(() => {
  const details = props.log.log_metadata?.error_details;
  return details && typeof details === "object" ? (details as Record<string, unknown>) : undefined;
});
const originalErrorExplanation = computed(() =>
  markerExplanation(errorDetails.value?.original_error)
);
const responseBodyExplanation = computed(() =>
  markerExplanation(errorDetails.value?.response_body)
);

const isAuditLog = computed(() => props.log.log_type === "audit");
const isMcpLog = computed(() => props.log.log_type === "mcp");
const isWebSearchLog = computed(() => props.log.log_type === "web_search");
const isToolLog = computed(() => isMcpLog.value || isWebSearchLog.value);

// Request type detection
const requestType = computed<string>(() => {
  const rt = props.log.log_metadata?.request_type;
  return typeof rt === "string" ? rt : "chat";
});
const isSpeechRequest = computed(() => requestType.value === "speech");
const isTranscriptionRequest = computed(() => requestType.value === "transcription");
const isTranslationRequest = computed(() => requestType.value === "translation");
const isAudioRequest = computed(
  () => isSpeechRequest.value || isTranscriptionRequest.value || isTranslationRequest.value
);
const isEmbeddingRequest = computed(() => requestType.value === "embedding");
const isImageRequest = computed(
  () => requestType.value === "image_generation" || requestType.value === "image_edit"
);
const isNonChatProxy = computed(
  () => isAudioRequest.value || isEmbeddingRequest.value || isImageRequest.value
);

// Validated retry and fallback attempts with filtering for well-formed entries
// to prevent rendering errors from malformed backend data.
const validRetryAttempts = computed<RetryAttempt[]>(() => {
  const attempts = props.log.log_metadata?.retry_attempts;
  if (!Array.isArray(attempts)) return [];
  return attempts.filter(
    (a): a is RetryAttempt =>
      a !== null && typeof a === "object" && typeof (a as RetryAttempt).provider === "string"
  );
});

const validFallbackAttempts = computed<FallbackAttempt[]>(() => {
  const attempts = props.log.log_metadata?.fallback_attempts;
  if (!Array.isArray(attempts)) return [];
  return attempts.filter(
    (a): a is FallbackAttempt =>
      a !== null && typeof a === "object" && typeof (a as FallbackAttempt).provider === "string"
  );
});

// Routing metadata helpers
interface RoutingScorecard {
  model: string;
  served_quality?: string | null;
  reasoning_effort?: string | null;
  editorial?: number;
  predicted_cost?: number;
  total?: number;
  cost?: number;
  latency?: number;
  reliability?: number;
  predicted_quality?: number;
  quality_alignment?: number;
}

const routingMeta = computed<LogRoutingMetadata | null>(() => {
  if (isAuditLog.value || isToolLog.value) return null;
  const meta = props.log.log_metadata?.routing;
  if (!meta) return null;
  return meta;
});

const routingReasoning = computed(() => {
  const r = routingMeta.value?.reasoning;
  if (r && typeof r === "object" && "text" in r) {
    return (r as Record<string, unknown>).text;
  }
  return r;
});

const routingWeights = computed(() => {
  const value = routingMeta.value?.weights_used;
  return typeof value === "object" && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : undefined;
});

const routingSignalVotes = computed(() => {
  const value = routingMeta.value?.signal_votes;
  return typeof value === "object" && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : undefined;
});

const routingGuardrailNotes = computed(() => {
  const value = routingMeta.value?.guardrail_notes;
  return Array.isArray(value) ? (value as unknown[]) : undefined;
});

const routingScorecards = computed(() => {
  const value = routingMeta.value?.candidate_scorecards;
  return Array.isArray(value) ? (value as unknown as RoutingScorecard[]) : undefined;
});

const routingCascadeNotes = computed<string[]>(() => {
  const value = routingMeta.value?.cascade;
  if (!Array.isArray(value)) return [];
  return value.filter((item): item is string => typeof item === "string" && item.length > 0);
});

const formatUsdEstimate = (value: unknown): string => {
  if (typeof value !== "number" || !Number.isFinite(value)) return "\u2014";
  if (value === 0) return "$0";
  if (value < 0.0001) return `$${value.toExponential(2)}`;
  return `$${value.toFixed(6).replace(/0+$/, "").replace(/\.$/, "")}`;
};

const isSelectedScorecard = (score: RoutingScorecard): boolean => {
  const resolved = routingMeta.value?.resolved_model;
  return typeof resolved === "string" && resolved === score.model;
};
// The judge consultation is recorded whether or not diagnostics are on — it is
// how a shadow rollout is reviewed — so it renders outside the diagnostics gate.
// It lives in two places: nested under `routing.judge` on the request the judge
// served, and as `log_metadata.judge` on the judge call's own row (a `judge`
// log_type row has no routing metadata of its own).
const judgeCallMeta = computed<RoutingJudgeMetadata | null>(() => {
  const value = props.log.log_metadata?.judge;
  return value && typeof value === "object" ? (value as RoutingJudgeMetadata) : null;
});

const routingJudge = computed(() => routingMeta.value?.judge ?? judgeCallMeta.value);

// A judge call's own row has no routing metadata; a request the judge served
// keeps its routing tab and nests the verdict underneath. Pick the tab that
// actually has content to show.
const defaultTab = computed(() => {
  if (isAuditLog.value) return "audit";
  if (judgeCallMeta.value && !routingMeta.value) return "judge";
  return "io";
});

const activeTab = ref<string>(defaultTab.value);
watch(
  () => props.log.request_id,
  () => {
    activeTab.value = defaultTab.value;
  }
);

// Persisted Request/Response layout mode on desktop: side-by-side comparison vs
// full-width stacked reading for long prompts and agentic tool traces.
const ioLayout = useStorage<"split" | "stacked">("llm-proxy:log-io-layout", "split");
const canToggleIoLayout = computed(() => activeTab.value === "io" && !isToolLog.value);

const hasRoutingDiagnostics = computed(
  () =>
    (routingWeights.value && Object.keys(routingWeights.value).length > 0) ||
    (routingSignalVotes.value && Object.keys(routingSignalVotes.value).length > 0) ||
    (routingGuardrailNotes.value?.length ?? 0) > 0 ||
    (routingScorecards.value?.length ?? 0) > 0
);

function parseReasoningItem(raw: string): { key: string; value: string; active?: boolean } {
  const active = raw.includes("[active]");
  const cleanRaw = raw.replace("[active]", "").trim();
  const eqIdx = cleanRaw.indexOf("=");
  if (eqIdx !== -1) {
    return {
      key: cleanRaw.substring(0, eqIdx).trim(),
      value: cleanRaw.substring(eqIdx + 1).trim(),
      active,
    };
  }
  return { key: "", value: cleanRaw, active };
}

const parsedReasoning = computed(() => {
  const str = routingReasoning.value;
  if (!str || typeof str !== "string") return [];

  const items: { key: string; value: string; active?: boolean }[] = [];
  let current = "";
  let parenDepth = 0;

  for (let i = 0; i < str.length; i++) {
    const char = str[i];
    if (char === "(" || char === "[") {
      parenDepth++;
      current += char;
    } else if (char === ")" || char === "]") {
      parenDepth--;
      current += char;
    } else if (parenDepth === 0 && (char === "," || char === "|" || char === " ")) {
      if (current.trim()) {
        items.push(parseReasoningItem(current.trim()));
        current = "";
      }
    } else {
      current += char;
    }
  }

  if (current.trim()) {
    items.push(parseReasoningItem(current.trim()));
  }

  return items.filter((item) => item.key || item.value);
});

const formatRoutingValue = (value: unknown): string => {
  if (value === null || value === undefined) return "\u2014";
  if (typeof value === "number") return Number(value.toFixed(4)).toString();
  if (typeof value === "string") return value;
  return JSON.stringify(value);
};

// Local Logs detail tab: the 2px cobalt active underline is the one deliberate
// rule exception the design system grants the log console.
const detailTabClass =
  "rounded-none border-b-2 border-transparent bg-transparent px-1.5 sm:px-2 py-2.5 sm:py-3 text-xs sm:text-sm font-semibold text-muted-foreground transition-colors hover:text-foreground data-[state=active]:border-primary data-[state=active]:bg-transparent data-[state=active]:text-foreground shrink-0";

// Expose routing meta for parent to determine tab visibility
defineExpose({
  routingMeta,
  isAuditLog,
  isToolLog,
  isNonChatProxy,
});
</script>

<template>
  <!-- Error Banner -->
  <div
    v-if="log.error_message"
    role="alert"
    class="rounded-xl border border-status-error/25 bg-status-error/5 p-3 sm:p-4 space-y-3"
  >
    <h3 class="flex items-center gap-2 text-xs sm:text-sm font-semibold text-status-error">
      <AlertTriangle class="w-3.5 h-3.5 sm:w-4 sm:h-4 shrink-0" /> {{ t("logs.error") }}
    </h3>
    <p
      class="text-[11px] sm:text-xs text-foreground/90 font-mono max-h-32 sm:max-h-48 overflow-auto bg-background/60 p-2 sm:p-3 rounded-md"
    >
      {{ log.error_message }}
    </p>

    <!-- Enhanced Error Details -->
    <div v-if="log.log_metadata?.error_details" class="pt-2 border-t border-status-error/15">
      <h4
        class="text-[11px] sm:text-xs font-semibold text-muted-foreground uppercase tracking-wider mb-2"
      >
        {{ t("logs.errorDetails") }}
      </h4>
      <div class="grid grid-cols-1 sm:grid-cols-2 gap-x-4 gap-y-2 text-[11px] sm:text-xs">
        <!-- Provider Error Details -->
        <div v-if="log.log_metadata.error_details.provider_name" class="flex items-center gap-2">
          <span class="error-detail-label">{{ t("logs.provider") }}:</span>
          <span class="error-detail-value">{{ log.log_metadata.error_details.provider_name }}</span>
        </div>
        <div v-if="log.log_metadata.error_details.error_type" class="flex items-center gap-2">
          <span class="error-detail-label">{{ t("logs.errorType") }}:</span>
          <span class="error-detail-value">{{ log.log_metadata.error_details.error_type }}</span>
        </div>
        <div v-if="log.log_metadata.error_details.code" class="flex items-center gap-2">
          <span class="error-detail-label">{{ t("logs.errorCode") }}:</span>
          <span class="error-detail-value">{{ log.log_metadata.error_details.code }}</span>
        </div>
        <div v-if="log.log_metadata.error_details.param" class="flex items-center gap-2">
          <span class="error-detail-label">{{ t("logs.parameter") }}:</span>
          <span class="error-detail-value">{{ log.log_metadata.error_details.param }}</span>
        </div>
        <!-- HTTP Error Details -->
        <div v-if="log.log_metadata.error_details.status_code" class="flex items-center gap-2">
          <span class="error-detail-label">{{ t("logs.httpStatus") }}:</span>
          <span class="error-detail-value">{{ log.log_metadata.error_details.status_code }}</span>
        </div>
        <div v-if="log.log_metadata.error_details.method" class="flex items-center gap-2">
          <span class="error-detail-label">{{ t("logs.method") }}:</span>
          <span class="error-detail-value">{{ log.log_metadata.error_details.method }}</span>
        </div>
        <div v-if="log.log_metadata.error_details.url" class="flex items-start gap-2 md:col-span-2">
          <span class="error-detail-label">{{ t("logs.url") }}:</span>
          <span class="error-detail-value break-all">{{ log.log_metadata.error_details.url }}</span>
        </div>
        <!-- Original Error -->
        <div v-if="log.log_metadata.error_details.original_error" class="mt-2 md:col-span-2">
          <span class="error-detail-label">{{ t("logs.originalError") }}:</span>
          <p v-if="originalErrorExplanation" class="mt-1 text-xs text-muted-foreground italic">
            {{ originalErrorExplanation }}
          </p>
          <JsonViewer
            v-else
            :data="log.log_metadata.error_details.original_error"
            class="mt-1"
            max-height="max-h-96"
            flat
          />
        </div>
        <!-- Response Body -->
        <div v-if="log.log_metadata.error_details.response_body" class="mt-2 md:col-span-2">
          <span class="error-detail-label">{{ t("logs.responseBody") }}:</span>
          <p v-if="responseBodyExplanation" class="mt-1 text-xs text-muted-foreground italic">
            {{ responseBodyExplanation }}
          </p>
          <div v-else class="mt-1 rounded-md bg-background/60 p-3">
            <JsonViewer
              :data="log.log_metadata.error_details.response_body"
              :deep="2"
              max-height="max-h-96"
              flat
            />
          </div>
        </div>
        <!-- Streaming Error Details -->
        <div
          v-if="log.log_metadata.error_details.stream_error_type"
          class="flex items-center gap-2"
        >
          <span class="error-detail-label">{{ t("logs.streamErrorType") }}:</span>
          <span class="error-detail-value">{{
            log.log_metadata.error_details.stream_error_type
          }}</span>
        </div>
        <div
          v-if="log.log_metadata.error_details.stream_error_message"
          class="flex items-start gap-2 md:col-span-2"
        >
          <span class="error-detail-label">{{ t("logs.streamErrorMessage") }}:</span>
          <span class="error-detail-value break-all">{{
            log.log_metadata.error_details.stream_error_message
          }}</span>
        </div>
      </div>
    </div>

    <div v-if="log.error_stack_trace" class="pt-2 border-t border-status-error/15">
      <h4
        class="text-[11px] sm:text-xs font-semibold text-muted-foreground uppercase tracking-wider mb-2"
      >
        {{ t("logs.stackTrace") }}
      </h4>
      <pre
        class="text-[11px] sm:text-xs font-mono text-foreground/80 bg-background/60 p-2 sm:p-3 rounded-md max-h-48 sm:max-h-96 overflow-auto scrollbar-thin"
        >{{ log.error_stack_trace }}</pre>
    </div>
  </div>

  <!-- Fallback Attempts Timeline: provider handoffs are the magenta corridor. -->
  <AttemptTimeline
    :attempts="validFallbackAttempts"
    :icon="RotateCcw"
    :icon-animated="true"
    :title="t('logs.fallbackAttempts')"
    success-text="logs.fallbackCount"
    failure-text="logs.fallbackFailed"
    show-more-text="logs.showAllFallbacks"
    :status-code="log.status_code"
    tone="fallback"
  >
    <template #attempt-meta="{ attempt }">
      <span
        v-if="
          (attempt as FallbackAttempt).provider_type &&
          (attempt as FallbackAttempt).provider_type !== (attempt as FallbackAttempt).provider
        "
        class="font-mono text-[11px] text-corridor-magenta shrink-0 bg-corridor-magenta/12 px-1.5 py-0.5 rounded border border-corridor-magenta/30"
      >
        {{ (attempt as FallbackAttempt).provider_type }}
      </span>
    </template>
  </AttemptTimeline>

  <!-- Retry Attempts Timeline (same-provider retries stay amber) -->
  <AttemptTimeline
    :attempts="validRetryAttempts"
    :icon="RefreshCw"
    :title="t('logs.retryAttempts')"
    success-text="logs.retryCount"
    failure-text="logs.retryFailed"
    show-more-text="logs.showAllRetries"
    :status-code="log.status_code"
    tone="retry"
  >
    <template #attempt-meta="{ attempt }">
      <span
        class="font-mono text-[11px] text-action-amber shrink-0 bg-action-amber/12 px-1.5 py-0.5 rounded border border-action-amber/30"
      >
        {{
          t("logs.attemptLabel", {
            n: (attempt as RetryAttempt).attempt,
            total: (attempt as RetryAttempt).total,
          })
        }}
      </span>
    </template>
  </AttemptTimeline>

  <!-- Main Content Tabs -->
  <Tabs v-model="activeTab" :key="log.request_id" class="w-full">
    <div class="flex items-center justify-between gap-3 border-b border-border/60">
      <TabsList
        class="justify-start border-0 rounded-none h-auto p-0 bg-transparent gap-4 sm:gap-6 overflow-x-auto scrollbar-none"
      >
        <TabsTrigger v-if="isAuditLog" value="audit" :class="detailTabClass">{{
          t("logs.audit.infoTitle")
        }}</TabsTrigger>
        <TabsTrigger value="io" :class="detailTabClass">{{ t("logs.io") }}</TabsTrigger>
        <TabsTrigger v-if="routingMeta" value="routing" :class="detailTabClass">{{
          t("logs.routing.title")
        }}</TabsTrigger>
        <TabsTrigger v-if="judgeCallMeta && !routingMeta" value="judge" :class="detailTabClass">{{
          t("logs.routing.judge")
        }}</TabsTrigger>
        <TabsTrigger value="metadata" :class="detailTabClass">{{ t("logs.metadata") }}</TabsTrigger>
      </TabsList>

      <SegmentedControl
        v-if="canToggleIoLayout"
        :aria-label="t('logs.ioLayout')"
        size="sm"
        class="hidden lg:inline-flex shrink-0 mb-1"
      >
        <Tooltip>
          <TooltipTrigger as-child>
            <SegmentedControlItem
              :active="ioLayout === 'split'"
              :aria-label="t('logs.layoutSplit')"
              class="px-2"
              @click="ioLayout = 'split'"
            >
              <Columns2 class="size-3.5" />
            </SegmentedControlItem>
          </TooltipTrigger>
          <TooltipContent>{{ t("logs.layoutSplit") }}</TooltipContent>
        </Tooltip>
        <Tooltip>
          <TooltipTrigger as-child>
            <SegmentedControlItem
              :active="ioLayout === 'stacked'"
              :aria-label="t('logs.layoutStacked')"
              class="px-2"
              @click="ioLayout = 'stacked'"
            >
              <Rows2 class="size-3.5" />
            </SegmentedControlItem>
          </TooltipTrigger>
          <TooltipContent>{{ t("logs.layoutStacked") }}</TooltipContent>
        </Tooltip>
      </SegmentedControl>
    </div>

    <div class="mt-4">
      <!-- Audit structured information -->
      <TabsContent v-if="isAuditLog" value="audit" class="m-0 focus-visible:ring-0">
        <AuditInfoView :log="log" />
      </TabsContent>

      <!-- I/O View -->
      <TabsContent value="io" class="m-0 focus-visible:ring-0">
        <LogIOView :log="log" :layout="ioLayout" />
      </TabsContent>

      <!-- Routing View -->
      <TabsContent v-if="routingMeta" value="routing" class="m-0 focus-visible:ring-0 space-y-6">
        <!-- Summary Grid -->
        <div class="grid grid-cols-2 sm:grid-cols-4 gap-4">
          <div class="bg-background/45 border border-border/50 rounded-lg p-3 flex flex-col gap-1">
            <span class="text-[11px] text-muted-foreground uppercase tracking-wider font-semibold">
              {{ t("logs.routing.tier") }}
            </span>
            <div class="font-mono text-xs sm:text-sm font-semibold text-foreground">
              {{ routingMeta.tier || "\u2014" }}
            </div>
          </div>
          <div class="bg-background/45 border border-border/50 rounded-lg p-3 flex flex-col gap-1">
            <span class="text-[11px] text-muted-foreground uppercase tracking-wider font-semibold">
              {{ t("logs.routing.confidence") }}
            </span>
            <div class="font-mono text-xs sm:text-sm font-semibold text-foreground">
              {{ formatRoutingValue(routingMeta.confidence) }}
            </div>
          </div>
          <div class="bg-background/45 border border-border/50 rounded-lg p-3 flex flex-col gap-1">
            <span class="text-[11px] text-muted-foreground uppercase tracking-wider font-semibold">
              {{ t("logs.routing.complexity") }}
            </span>
            <div class="font-mono text-xs sm:text-sm font-semibold text-foreground">
              {{ formatRoutingValue(routingMeta.complexity) }}
            </div>
          </div>
          <div class="bg-background/45 border border-border/50 rounded-lg p-3 flex flex-col gap-1">
            <span class="text-[11px] text-muted-foreground uppercase tracking-wider font-semibold">
              {{ t("logs.routing.savings") }}
            </span>
            <div class="font-mono text-xs sm:text-sm font-semibold text-foreground">
              {{ formatRoutingValue(routingMeta.savings) }}
            </div>
          </div>
        </div>

        <!-- Cascade Escalation Corridor (magenta reserves route handoffs per DESIGN.md) -->
        <div
          v-if="routingCascadeNotes.length > 0"
          class="rounded-lg border border-corridor-magenta/30 bg-corridor-magenta/10 px-3.5 py-2.5 space-y-1.5"
        >
          <div class="flex items-center gap-2 text-xs font-semibold text-corridor-magenta">
            <RotateCcw class="size-3.5 shrink-0" aria-hidden="true" />
            <span>{{ t("logs.routing.cascadeTitle") }}</span>
          </div>
          <div class="flex flex-wrap gap-1.5">
            <Badge
              v-for="(step, idx) in routingCascadeNotes"
              :key="idx"
              variant="outline"
              class="font-mono text-[11px] border-corridor-magenta/35 bg-background/60 text-foreground"
            >
              {{ step }}
            </Badge>
          </div>
        </div>

        <!-- Decision Parameters (Parsed Reasoning) -->
        <div v-if="parsedReasoning && parsedReasoning.length > 0" class="space-y-2.5">
          <span class="text-xs text-muted-foreground uppercase tracking-wider font-semibold block">
            {{ t("logs.routing.decisionParameters") }}
          </span>
          <div class="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-3">
            <div
              v-for="item in parsedReasoning"
              :key="item.key || item.value"
              class="relative flex flex-col gap-1.5 p-3 rounded-lg border transition-all duration-200"
              :class="
                item.active
                  ? 'border-primary/45 bg-primary/15'
                  : 'border-border/50 bg-background/45 hover:border-border/60'
              "
            >
              <div class="flex items-center justify-between gap-2">
                <span
                  class="text-[11px] text-muted-foreground font-mono truncate uppercase tracking-wider font-semibold"
                  :title="item.key || t('logs.value')"
                >
                  {{ item.key || t("logs.value") }}
                </span>
                <Badge
                  v-if="item.active"
                  variant="outline"
                  class="text-[11px] h-4 py-0 px-1.5 bg-muted/20 border-border/50 text-muted-foreground uppercase tracking-wider font-semibold"
                >
                  {{ t("logs.active") }}
                </Badge>
              </div>
              <div
                class="text-xs font-mono font-medium truncate text-foreground mt-0.5"
                :title="item.value"
              >
                {{ item.value }}
              </div>
            </div>
          </div>
        </div>

        <!-- Raw Reasoning (if available) -->
        <div v-if="routingReasoning" class="space-y-1.5">
          <span class="text-xs text-muted-foreground uppercase tracking-wider font-semibold block">
            {{ t("logs.routing.rawReasoning") }}
          </span>
          <p
            class="text-code-xs text-foreground/90 bg-background/70 p-2.5 rounded-lg border border-border/50 leading-relaxed break-all"
          >
            {{ routingReasoning }}
          </p>
        </div>

        <!-- Routing judge consultation: recorded whether or not diagnostics are on -->
        <div v-if="routingJudge" class="border-t border-border/30 pt-5">
          <LogJudgePanel :judge="routingJudge" />
        </div>

        <!-- Verbose Diagnostics -->
        <template v-if="hasRoutingDiagnostics">
          <div class="border-t border-border/30 pt-5 space-y-5">
            <!-- Weights -->
            <div v-if="routingWeights && Object.keys(routingWeights).length > 0" class="space-y-2">
              <span
                class="text-xs text-muted-foreground uppercase tracking-wider font-semibold block"
              >
                {{ t("logs.routing.weights") }}
              </span>
              <div class="grid grid-cols-2 sm:grid-cols-4 gap-2">
                <div
                  v-for="(weight, key) in routingWeights"
                  :key="key"
                  class="bg-background/45 px-2.5 py-1.5 rounded-lg border border-border/50"
                >
                  <div class="text-[11px] text-muted-foreground capitalize">{{ key }}</div>
                  <div class="text-xs font-mono font-medium mt-0.5">
                    {{ formatRoutingValue(weight) }}
                  </div>
                </div>
              </div>
            </div>

            <!-- Signal votes -->
            <div
              v-if="routingSignalVotes && Object.keys(routingSignalVotes).length > 0"
              class="space-y-2"
            >
              <span
                class="text-xs text-muted-foreground uppercase tracking-wider font-semibold block"
              >
                {{ t("logs.routing.signalVotes") }}
              </span>
              <div class="grid grid-cols-1 sm:grid-cols-2 gap-2">
                <div
                  v-for="(vote, key) in routingSignalVotes"
                  :key="key"
                  class="bg-background/45 px-2.5 py-1.5 rounded-lg border border-border/50"
                >
                  <div class="text-[11px] text-muted-foreground capitalize">{{ key }}</div>
                  <div class="text-xs font-mono font-medium mt-0.5">
                    {{ formatRoutingValue(vote) }}
                  </div>
                </div>
              </div>
            </div>

            <!-- Guardrail notes -->
            <div v-if="routingGuardrailNotes && routingGuardrailNotes.length > 0" class="space-y-2">
              <span
                class="text-xs text-muted-foreground uppercase tracking-wider font-semibold block"
              >
                {{ t("logs.routing.guardrails") }}
              </span>
              <ul class="list-disc list-inside text-xs text-foreground/90 space-y-1 pl-1">
                <li v-for="(note, idx) in routingGuardrailNotes" :key="idx">{{ note }}</li>
              </ul>
            </div>

            <!-- Candidate scorecards -->
            <div v-if="routingScorecards && routingScorecards.length > 0" class="space-y-2">
              <span
                class="text-xs text-muted-foreground uppercase tracking-wider font-semibold block"
              >
                {{ t("logs.routing.candidateScores") }}
              </span>
              <div class="overflow-x-auto rounded-lg border border-border/50">
                <Table class="table-modern">
                  <TableHeader>
                    <TableRow>
                      <TableHead class="text-xs">{{ t("logs.routing.model") }}</TableHead>
                      <TableHead class="text-xs">{{ t("logs.routing.servedQuality") }}</TableHead>
                      <TableHead class="text-xs text-right">{{
                        t("logs.routing.total")
                      }}</TableHead>
                      <TableHead class="text-xs text-right">{{
                        t("logs.routing.prior")
                      }}</TableHead>
                      <TableHead class="text-xs text-right">{{
                        t("logs.routing.quality")
                      }}</TableHead>
                      <TableHead class="text-xs text-right">{{
                        t("logs.routing.estCost")
                      }}</TableHead>
                      <TableHead class="text-xs text-right">{{ t("logs.routing.cost") }}</TableHead>
                      <TableHead class="text-xs text-right">{{
                        t("logs.routing.latency")
                      }}</TableHead>
                      <TableHead class="text-xs text-right">{{
                        t("logs.routing.reliability")
                      }}</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    <TableRow
                      v-for="score in routingScorecards"
                      :key="`${score.model}:${score.reasoning_effort ?? ''}`"
                      :class="isSelectedScorecard(score) ? 'bg-primary/10' : ''"
                    >
                      <TableCell class="font-mono text-xs">
                        <div class="flex items-center gap-1.5">
                          <span :class="isSelectedScorecard(score) ? 'font-semibold' : ''">
                            {{ score.model }}
                          </span>
                          <Badge
                            v-if="score.reasoning_effort"
                            variant="outline"
                            class="h-4 px-1 py-0 font-mono text-[10px] text-muted-foreground"
                          >
                            {{ score.reasoning_effort }}
                          </Badge>
                          <Badge
                            v-if="isSelectedScorecard(score)"
                            variant="outline"
                            class="h-4 px-1.5 py-0 text-[10px] border-primary/40 bg-primary/15 text-primary"
                          >
                            {{ t("logs.routing.selectedBadge") }}
                          </Badge>
                        </div>
                      </TableCell>
                      <TableCell class="font-mono text-[11px] uppercase text-muted-foreground">
                        {{ score.served_quality || "\u2014" }}
                      </TableCell>
                      <TableCell class="text-xs font-mono text-right tabular-nums">{{
                        formatRoutingValue(score.total)
                      }}</TableCell>
                      <TableCell class="text-xs font-mono text-right tabular-nums">{{
                        formatRoutingValue(score.editorial)
                      }}</TableCell>
                      <TableCell class="text-xs font-mono text-right tabular-nums">
                        {{ formatRoutingValue(score.predicted_quality ?? score.quality_alignment) }}
                      </TableCell>
                      <TableCell class="text-xs font-mono text-right tabular-nums">{{
                        formatUsdEstimate(score.predicted_cost)
                      }}</TableCell>
                      <TableCell class="text-xs font-mono text-right tabular-nums">{{
                        formatRoutingValue(score.cost)
                      }}</TableCell>
                      <TableCell class="text-xs font-mono text-right tabular-nums">{{
                        formatRoutingValue(score.latency)
                      }}</TableCell>
                      <TableCell class="text-xs font-mono text-right tabular-nums">{{
                        formatRoutingValue(score.reliability)
                      }}</TableCell>
                    </TableRow>
                  </TableBody>
                </Table>
              </div>
            </div>
          </div>
        </template>

        <p v-else class="text-xs text-muted-foreground italic">
          {{ t("logs.routing.standardOnly") }}
        </p>
      </TabsContent>

      <!-- Judge Call View: the judge's own log row (log_type 'judge') has no
           routing metadata, so the same consultation panel gets its own tab,
           plus the request that triggered the call. -->
      <TabsContent
        v-if="judgeCallMeta && !routingMeta"
        value="judge"
        class="m-0 focus-visible:ring-0"
      >
        <LogJudgePanel
          :judge="judgeCallMeta"
          :parent-request-id="(log.log_metadata?.parent_request_id as string | undefined) ?? null"
          :requested-model="(log.log_metadata?.requested_model as string | undefined) ?? null"
          :resolved-model="(log.log_metadata?.resolved_model as string | undefined) ?? null"
        />
      </TabsContent>

      <!-- Metadata View -->
      <TabsContent value="metadata" class="m-0 focus-visible:ring-0">
        <LogMetadataView :log="log" />
      </TabsContent>
    </div>
  </Tabs>
</template>

<script lang="ts">
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
</script>

<style scoped>
@media (prefers-reduced-motion: reduce) {
  .animate-spin-slow {
    animation: none;
  }
}
</style>
