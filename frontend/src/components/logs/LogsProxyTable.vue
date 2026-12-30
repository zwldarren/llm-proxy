<script setup lang="ts">
import { CornerDownRight, Eye } from "@lucide/vue";
import { useI18n } from "vue-i18n";
import BrandMark from "@/components/common/BrandMark.vue";
import StatusBadge from "@/components/common/StatusBadge.vue";
import TableCellActions from "@/components/common/TableCellActions.vue";
import TableCellCode from "@/components/common/TableCellCode.vue";
import TableCellNumeric from "@/components/common/TableCellNumeric.vue";
import TableCellTimestamp from "@/components/common/TableCellTimestamp.vue";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import type { LogListItem as LogListItemType } from "@/types/schemas";
import {
  ABSENT_METRIC,
  formatApiKeyName,
  formatCost,
  formatCostWithPrecision,
  formatDate,
  formatTokens,
  getStatusType,
} from "@/utils/format";
import { providerIcon } from "@/utils/icons";
import {
  cachedTokens,
  completionTokens,
  costUsd,
  promptTokens,
  tokenBreakdown,
  ttftMs,
} from "@/utils/logEntryAccessors";
import { sanitizeHighlightText } from "@/utils/sanitize";
import { durationTitleOrFailed, formatDurationOrFailed, isFailedRequest } from "./format";

defineProps<{
  logs: LogListItemType[];
  searchQuery: string;
  detailLoadingId: string | null;
  rowActionLabel: (log: LogListItemType) => string;
}>();

const emit = defineEmits<{
  viewDetails: [log: LogListItemType];
}>();

const { t } = useI18n();

const getProviderModelName = (log: LogListItemType): string | null =>
  (log.log_metadata?.provider_model_name as string | undefined) || null;

// The dedicated column survives metadata scrubbing; legacy rows only carry the
// attempt list. Used by the table's magenta corridor marker.
const getFallbackCount = (log: LogListItemType): number => {
  const attempts = log.log_metadata?.fallback_attempts;
  return log.fallback_count ?? (Array.isArray(attempts) ? attempts.length : 0);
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

// TTFT only exists for a streamed response. A non-streaming call has no first
// token to time and a failed one never produced any, so the cell names the reason
// instead of showing the same dash for a measurement and for its absence.
const formatTTFT = (log: LogListItemType): string => {
  const ttft = ttftMs(log);
  if (ttft != null) return formatDurationOrFailed(log, ttft, t("logs.failed"));
  if (isFailedRequest(log)) return t("logs.failed");
  return log.log_metadata?.streaming === false ? t("logs.notStreamed") : ABSENT_METRIC;
};

const getTimingTooltip = (log: LogListItemType): string => {
  const ttft = ttftMs(log);
  const duration = log.response_time_ms;
  const isStreaming = log.log_metadata?.streaming as boolean | undefined;
  const failed = t("logs.failed");
  const ttftText = durationTitleOrFailed(log, ttft, failed);
  const durationText = durationTitleOrFailed(log, duration, failed);
  if (isStreaming) {
    return `TTFT: ${ttftText} | ${t("logs.duration")}: ${durationText}`;
  }
  return `${t("logs.duration")}: ${durationText}`;
};
</script>

<template>
  <!-- Proxy Logs Table. The judge tab reuses it: a judge call's row
       is a model call with the same columns (model, provider, tokens,
       cost), just a different log_type. -->
  <Table
    class="table-modern table-sticky-actions"
    container-class="@container h-full border-0 bg-transparent rounded-none overflow-x-auto"
  >
    <TableHeader class="config-thead">
      <TableRow class="hover:bg-transparent hover:border-l-transparent">
        <TableHead class="table-head-cell">{{ t("logs.timestamp") }}</TableHead>
        <TableHead class="text-xs hidden @min-[768px]:table-cell">{{ t("logs.apiKey") }}</TableHead>
        <TableHead class="text-xs">{{ t("logs.model") }}</TableHead>
        <TableHead class="text-xs hidden @min-[1180px]:table-cell">{{
          t("logs.provider")
        }}</TableHead>
        <TableHead>{{ t("logs.status") }}</TableHead>
        <TableHead class="hidden @min-[1180px]:table-cell">{{ t("logs.ttft") }}</TableHead>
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
        @click="emit('viewDetails', log)"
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
          <div class="flex flex-col gap-1 overflow-hidden min-w-0">
            <Badge
              v-if="log.model?.trim()"
              variant="secondary"
              class="font-mono self-start max-w-full overflow-hidden"
            >
              <!-- eslint-disable-next-line vue/no-v-html -->
              <span class="truncate" v-html="sanitizeHighlightText(log.model, searchQuery)"></span>
            </Badge>
            <span v-else class="pl-1 text-muted-foreground">{{ ABSENT_METRIC }}</span>
            <div
              v-if="getProviderModelName(log) && getProviderModelName(log) !== log.model"
              class="flex items-center gap-1 text-[11px] text-muted-foreground font-mono pl-1 min-w-0"
              :title="`${t('logs.providerModel')}: ${getProviderModelName(log)}`"
            >
              <CornerDownRight class="w-3 h-3 text-muted-foreground/50 shrink-0" />
              <span class="truncate">{{ getProviderModelName(log) }}</span>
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
              v-html="sanitizeHighlightText(log.provider, searchQuery)"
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
              class="inline-flex items-center gap-0.5 rounded border border-corridor-magenta/30 bg-corridor-magenta/12 px-1 py-px font-mono text-[11px] font-medium text-corridor-magenta"
              :title="t('logs.fallbackAttempts')"
              :aria-label="`${t('logs.fallbackAttempts')}: ${getFallbackCount(log)}`"
            >
              <CornerDownRight class="size-2.5" aria-hidden="true" />
              {{ getFallbackCount(log) }}
            </span>
          </div>
        </TableCell>
        <TableCellCode class="hidden @min-[1180px]:table-cell" :title="getTimingTooltip(log)">
          <!-- An unmeasured TTFT (non-streaming, failed) is muted so it
               reads as a state, not as a figure waiting to be filled. -->
          <span :class="{ 'text-muted-foreground/70': ttftMs(log) == null }">{{
            formatTTFT(log)
          }}</span>
        </TableCellCode>
        <TableCellCode :title="getTimingTooltip(log)">
          {{ formatDurationOrFailed(log, log.response_time_ms, t("logs.failed")) }}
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
              class="text-[11px] font-medium text-action-blue bg-action-blue/15 border border-action-blue/25 rounded px-1 py-px"
              :title="`${t('logs.cachedTokens')}: ${formatTokens(cachedTokens(log))}`"
            >
              {{ t("logs.cachedShort") }} {{ formatTokens(cachedTokens(log)) }}
            </span>
          </div>
        </TableCellNumeric>
        <TableCellNumeric class="hidden @min-[768px]:table-cell">
          <span
            :title="costUsd(log) != null ? formatCostWithPrecision(costUsd(log)!, 6) : undefined"
            :class="{ 'text-muted-foreground/70': costUsd(log) == null }"
          >
            {{ formatCost(costUsd(log)) }}
          </span>
        </TableCellNumeric>
        <TableCellActions>
          <!-- The row's keyboard path: a real button. Clicking the
               row still opens the same sheet for the mouse. -->
          <Button
            size="icon"
            variant="ghost"
            class="h-11 w-11 min-h-11 min-w-11"
            data-row-action
            :aria-label="rowActionLabel(log)"
            :disabled="detailLoadingId === log.request_id"
            @click.stop="emit('viewDetails', log)"
          >
            <Eye class="size-5 text-muted-foreground" aria-hidden="true" />
          </Button>
        </TableCellActions>
      </TableRow>
    </TableBody>
  </Table>
</template>
