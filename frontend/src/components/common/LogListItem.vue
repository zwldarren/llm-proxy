<script setup lang="ts">
import {
  ChevronRight,
  Clock,
  Coins,
  CornerDownRight,
  DatabaseZap,
  KeyRound,
  Plug,
  RotateCcw,
  Search,
  Server,
  User,
  Zap,
  type LucideIcon,
} from "@lucide/vue";
import { computed, type ComputedRef } from "vue";
import { useI18n } from "vue-i18n";
import StatusBadge from "@/components/common/StatusBadge.vue";
import BrandMark from "@/components/common/BrandMark.vue";
import { useAuditLabels } from "@/composables/useAuditLabels";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  formatCost,
  formatDate,
  formatDuration,
  formatTokens,
  getActor,
  getStatusType,
  formatApiKeyName,
  type LogItem,
} from "@/utils/format";
import { sanitizeHighlightText } from "@/utils/sanitize";
import { providerIcon } from "@/utils/icons";
import { asString, contentScrubbed, shortEndpoint } from "@/utils/logFormat";
import { auditActionLabel } from "@/utils/auditAction";
import { durationTitleOrFailed, formatDurationOrFailed } from "@/components/logs/format";
import {
  cachedTokens,
  completionTokens,
  costUsd,
  promptTokens,
  tokenBreakdown,
  ttftMs,
} from "@/utils/logEntryAccessors";

interface MetricItem {
  icon: LucideIcon;
  label: string;
  value: string;
  mono?: boolean;
  truncate?: boolean;
  provider?: string;
  /** Hover text when the rendered value is abbreviated (e.g. the token breakdown). */
  title?: string;
}

interface Props {
  log: LogItem;
  searchQuery?: string;
  tab: "proxy" | "audit" | "mcp" | "websearch" | "judge";
}

const props = withDefaults(defineProps<Props>(), {
  searchQuery: "",
});

const emit = defineEmits<{
  viewDetails: [log: LogItem];
}>();

const { t } = useI18n();

// Token breakdown wording lives in logEntryAccessors so the table row, this
// card and the details panel always render the same figures.
const tokenLabel = (value: number | null): string =>
  value == null ? t("logs.notReported") : formatTokens(value);

const getTokenTooltip = (log: LogItem): string => {
  const parts = [
    `${t("logs.inputTokens")}: ${tokenLabel(promptTokens(log))}`,
    `${t("logs.outputTokens")}: ${tokenLabel(completionTokens(log))}`,
  ];
  const cached = cachedTokens(log);
  if (cached != null && cached > 0)
    parts.push(`${t("logs.cachedTokens")}: ${formatTokens(cached)}`);
  return parts.join(" | ");
};

const getMcpOperation = (log: LogItem): string => {
  return (log.log_metadata?.mcp_operation as string | undefined) || "-";
};

const getMcpResourceName = (log: LogItem): string => {
  return (log.log_metadata?.mcp_resource_name as string | undefined) || "-";
};

const getMcpServer = (log: LogItem): string => {
  return (log.log_metadata?.mcp_server as string | undefined) || log.model || "-";
};

const getWebSearchQuery = (log: LogItem): string => {
  return asString(log.log_metadata?.web_search_query) ?? "-";
};

const getWebSearchResultCount = (log: LogItem): number => {
  return (log.log_metadata?.web_search_result_count as number | undefined) || 0;
};

const getWebSearchStatus = (log: LogItem): string => {
  return (log.log_metadata?.web_search_status as string | undefined) || "unknown";
};

const getProviderModelName = (log: LogItem): string | null =>
  (log.log_metadata?.provider_model_name as string | undefined) || null;

const getRequestedModel = (log: LogItem): string | null =>
  (log.log_metadata?.routing?.requested_model as string | undefined) || null;

const getResolvedModel = (log: LogItem): string | null =>
  (log.log_metadata?.routing?.resolved_model as string | undefined) || log.model || null;

const displayPrimaryValue = computed(() => {
  const value = primaryContent.value.value?.trim();
  return value || props.log.provider || shortEndpoint(props.log.endpoint) || "-";
});

const getJwtUsername = (log: LogItem): string | null => log.user_identity || null;

// Audit semantic labels (backend-derived, with client-side fallback)
const { formatEventType, formatActionCategory, formatResourceType, formatOutcome, outcomeStatus } =
  useAuditLabels();

// Backend-aware action label for audit rows; the composition is shared with
// the table and the detail panel so all three name an event the same way.
const auditActionLabelText = (log: LogItem): string =>
  auditActionLabel(log, { translate: t, formatActionCategory, formatResourceType });

/**
 * Result of an audit operation, as the mobile card's first-line badge.
 * Prefers the backend `outcome`; legacy rows fall back to the status code.
 */
type StatusKind = "success" | "warning" | "error" | "unknown";

const auditOutcome = computed<{ status: StatusKind; label: string }>(() => {
  if (props.log.outcome) {
    return { status: outcomeStatus(props.log.outcome), label: formatOutcome(props.log.outcome) };
  }
  if (props.log.status_code === 499) {
    return { status: "unknown", label: formatOutcome("cancelled") };
  }
  const status = getStatusType(props.log.status_code);
  const label =
    status === "success"
      ? t("logs.audit.outcome_success")
      : status === "warning"
        ? t("logs.audit.outcome_failure")
        : status === "error"
          ? t("logs.audit.outcome_error")
          : "";
  return { status, label };
});

const primaryContent = computed(() => {
  switch (props.tab) {
    case "proxy":
    case "judge": {
      const requestedModel = getRequestedModel(props.log);
      const resolvedModel = getResolvedModel(props.log);
      const hasRoutingDisplay = requestedModel && resolvedModel && requestedModel !== resolvedModel;
      return {
        label: t("logs.model"),
        value: requestedModel || props.log.model,
        badge: true,
        subValue: hasRoutingDisplay ? resolvedModel : getProviderModelName(props.log),
      };
    }
    case "audit":
      return {
        label: t("logs.action"),
        value: auditActionLabelText(props.log),
        badge: false,
        subValue: props.log.event_type ? formatEventType(props.log.event_type) : null,
      };
    case "mcp":
      return {
        label: t("logs.mcpServer"),
        value: getMcpServer(props.log),
        badge: true,
        subValue: null,
      };
    case "websearch":
      return {
        label: t("logs.webSearchQuery"),
        // Scrubbed content is a state, not a missing value: naming it beats a bare dash.
        value: contentScrubbed(props.log.log_metadata?.web_search_query)
          ? t("logs.webSearchQueryNotStored")
          : getWebSearchQuery(props.log),
        badge: false,
        subValue: null,
      };
    default:
      return { label: "", value: "", badge: false, subValue: null };
  }
});

const secondaryMetrics: ComputedRef<MetricItem[]> = computed(() => {
  const metrics: MetricItem[] = [];

  switch (props.tab) {
    case "proxy":
    case "judge": {
      if (props.log.provider) {
        metrics.push({
          icon: Server,
          label: t("logs.provider"),
          value: props.log.provider,
          provider: props.log.provider,
        });
      }
      // Show API key or JWT user identity
      if (props.log.auth_method === "jwt") {
        metrics.push({
          icon: User,
          label: t("logs.user"),
          value: getJwtUsername(props.log) || "Admin",
        });
      } else if (props.log.api_key_name) {
        metrics.push({
          icon: KeyRound,
          label: t("logs.apiKey"),
          value: formatApiKeyName(props.log.api_key_name),
          mono: true,
        });
      }
      metrics.push({
        icon: Zap,
        label: t("logs.tokens"),
        value: tokenBreakdown(props.log),
        mono: true,
        title: getTokenTooltip(props.log),
      });
      if ((cachedTokens(props.log) ?? 0) > 0) {
        metrics.push({
          icon: DatabaseZap,
          label: t("logs.cachedShort"),
          value: formatTokens(cachedTokens(props.log)),
          mono: true,
        });
      }
      const ttft = ttftMs(props.log);
      if (ttft !== null) {
        metrics.push({
          icon: Clock,
          label: t("logs.ttft"),
          value: formatDuration(ttft),
          mono: true,
        });
      }
      const costValue = costUsd(props.log);
      if (costValue !== null) {
        metrics.push({
          icon: Coins,
          label: t("logs.cost"),
          value: formatCost(costValue),
          mono: true,
        });
      }
      break;
    }
    case "audit":
      metrics.push({
        icon: User,
        label: t("logs.actor"),
        value: getActor(props.log),
      });
      // The IP moved to the detail panel: on a phone the row has room for the
      // outcome or the address, and the outcome is what incident triage reads.
      metrics.push({
        icon: Zap,
        label: t("logs.resource"),
        value: shortEndpoint(props.log.endpoint),
        mono: true,
        truncate: true,
        title: props.log.endpoint,
      });
      break;
    case "mcp":
      metrics.push({
        icon: Plug,
        label: t("logs.mcpOperation"),
        value: getMcpOperation(props.log),
      });
      metrics.push({
        icon: Zap,
        label: t("logs.mcpResource"),
        value: getMcpResourceName(props.log),
        mono: true,
        truncate: true,
      });
      break;
    case "websearch":
      metrics.push({
        icon: Search,
        label: t("logs.webSearchProvider"),
        value: props.log.provider || "searxng",
        provider: props.log.provider || "searxng",
      });
      metrics.push({
        icon: Zap,
        label: t("logs.webSearchCount"),
        value: getWebSearchResultCount(props.log).toString(),
        mono: true,
      });
      break;
  }

  return metrics;
});

const handleViewDetails = () => {
  emit("viewDetails", props.log);
};

// Same-provider retries and provider handoffs are different detours: retries
// stay amber, fallbacks take the magenta corridor. The fallback count comes from
// the dedicated column when present (it survives metadata scrubbing and is what
// the list filter uses); legacy rows only have the metadata list.
const retryCount = computed(() => {
  const attempts = props.log.log_metadata?.retry_attempts;
  if (!Array.isArray(attempts)) return 0;
  return attempts.filter(({ retried }: { retried?: boolean }) => retried).length;
});

const fallbackCount = computed(() => {
  const attempts = props.log.log_metadata?.fallback_attempts;
  return props.log.fallback_count ?? (Array.isArray(attempts) ? attempts.length : 0);
});
</script>

<template>
  <article
    class="flight-card log-list-item group relative flex flex-col gap-2 p-3 transition-colors duration-200 cursor-pointer hover:border-border hover:bg-muted/35"
    :aria-label="`${t('logs.viewDetails')} - ${displayPrimaryValue}`"
    @click="handleViewDetails"
  >
    <header class="flex items-start justify-between gap-2">
      <div class="flex items-center gap-2 min-w-0 flex-1 flex-wrap">
        <time class="text-code-xs text-muted-foreground whitespace-nowrap shrink-0">
          {{ formatDate(log.timestamp) }}
        </time>
        <!-- On a phone the audit row's first line is the whole verdict: the
             method alone said nothing about whether the operation succeeded. -->
        <StatusBadge
          v-if="tab === 'audit' && log.status_code != null && auditOutcome.status !== 'unknown'"
          variant="status"
          :status="auditOutcome.status"
          :mono="true"
          class="shrink-0"
        >
          {{ log.method }} · {{ log.status_code }}
          <span v-if="auditOutcome.label"> {{ auditOutcome.label }}</span>
        </StatusBadge>
        <StatusBadge
          v-else
          :variant="tab === 'audit' ? 'http' : 'status'"
          :status="getStatusType(log.status_code)"
          :http-method="tab === 'audit' ? log.method : undefined"
          :mono="tab === 'proxy' || tab === 'judge'"
          class="shrink-0"
        >
          <template v-if="tab === 'websearch'">{{ getWebSearchStatus(log) }}</template>
          <template v-else-if="tab === 'audit'">{{ log.method }}</template>
          <template v-else>{{ log.status_code }}</template>
        </StatusBadge>
        <Badge
          v-if="fallbackCount > 0"
          class="text-xs bg-corridor-magenta/15 text-corridor-magenta border-corridor-magenta/30 shrink-0"
          :title="t('logs.fallbackAttempts')"
        >
          <CornerDownRight class="size-3 me-1.5" aria-hidden="true" />
          {{ t("logs.fallbackFilter") }} {{ fallbackCount }}
        </Badge>
        <Badge
          v-if="retryCount > 0"
          class="text-xs bg-action-amber/15 text-action-amber border-action-amber/30 shrink-0"
        >
          <RotateCcw class="size-3 me-1.5" aria-hidden="true" />
          {{ t("logs.retries", { count: retryCount }) }}
        </Badge>
      </div>
      <div class="flex items-center gap-1 shrink-0">
        <span
          class="flex items-center gap-1 text-code-xs text-muted-foreground"
          :title="durationTitleOrFailed(log, log.response_time_ms, t('logs.failed'))"
        >
          <Clock class="size-3.5" />
          <span>{{ formatDurationOrFailed(log, log.response_time_ms, t("logs.failed")) }}</span>
        </span>
      </div>
    </header>

    <div class="flex items-center gap-2 min-w-0">
      <span class="text-xs text-muted-foreground shrink-0">{{ primaryContent.label }}:</span>
      <div class="flex flex-col gap-0.5 min-w-0">
        <Badge
          v-if="primaryContent.badge && primaryContent.value?.trim()"
          variant="secondary"
          class="font-mono text-xs max-w-full self-start overflow-hidden"
        >
          <!-- eslint-disable-next-line vue/no-v-html -->
          <span
            class="truncate"
            v-html="sanitizeHighlightText(primaryContent.value, searchQuery)"
          ></span>
        </Badge>
        <!-- eslint-disable-next-line vue/no-v-html -->
        <span
          v-else
          class="text-sm font-medium truncate"
          :class="{
            'font-mono text-muted-foreground':
              primaryContent.badge && !primaryContent.value?.trim(),
          }"
          v-html="
            sanitizeHighlightText(
              primaryContent.badge
                ? primaryContent.subValue || log.provider || '-'
                : displayPrimaryValue,
              searchQuery
            )
          "
        ></span>
        <div
          v-if="
            primaryContent.subValue &&
            primaryContent.subValue !== primaryContent.value &&
            !(primaryContent.badge && !primaryContent.value?.trim())
          "
          class="flex items-center gap-1 text-xs text-muted-foreground font-mono pl-1 mt-1 min-w-0"
        >
          <CornerDownRight class="size-3 text-muted-foreground/50 shrink-0" />
          <span class="truncate">{{ primaryContent.subValue }}</span>
        </div>
      </div>
    </div>

    <!-- The two-column meta sheet collapses to one column when 200% text
         makes a 9rem column floor wider than half the card. A fixed
         `grid-cols-2` clipped the right column instead. -->
    <!-- Reserve space on the right for the absolutely positioned chevron. -->
    <div
      class="grid grid-cols-[repeat(auto-fit,minmax(9rem,1fr))] gap-x-4 gap-y-2 overflow-hidden pr-6"
    >
      <template v-for="metric in secondaryMetrics" :key="metric.label">
        <div class="flex items-center gap-1.5 min-w-0">
          <BrandMark
            v-if="metric.provider"
            size="xs"
            :icon="providerIcon({ type: metric.provider })"
            :label="metric.provider"
          />
          <component :is="metric.icon" v-else class="size-3.5 text-muted-foreground shrink-0" />
          <span class="text-xs text-muted-foreground shrink-0">{{ metric.label }}:</span>
          <span
            :class="[
              'text-xs truncate',
              metric.mono ? 'font-mono text-muted-foreground' : 'font-medium',
            ]"
            :title="metric.title ?? metric.value"
          >
            <span v-html="sanitizeHighlightText(metric.value, searchQuery)"></span>
          </span>
        </div>
      </template>
    </div>

    <div
      class="absolute right-2 top-1/2 -translate-y-1/2 opacity-0 group-hover:opacity-100 group-focus-within:opacity-100 [@media(hover:none)]:opacity-100 transition-opacity"
    >
      <Button
        size="icon"
        variant="ghost"
        class="h-11 w-11 min-h-11 min-w-11"
        :aria-label="t('logs.viewDetailsFor', { target: displayPrimaryValue })"
        @click.stop="handleViewDetails"
      >
        <ChevronRight class="size-5 text-muted-foreground" aria-hidden="true" />
      </Button>
    </div>
  </article>
</template>
