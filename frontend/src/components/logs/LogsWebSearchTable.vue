<script setup lang="ts">
import { Eye, EyeOff } from "@lucide/vue";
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
import { formatDate, getStatusType } from "@/utils/format";
import { providerIcon } from "@/utils/icons";
import { asString, contentScrubbed } from "@/utils/logFormat";
import { sanitizeHighlightText } from "@/utils/sanitize";
import { durationTitleOrFailed, formatDurationOrFailed } from "./format";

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
</script>

<template>
  <Table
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
        <TableHead class="hidden @min-[768px]:table-cell w-px">{{ t("logs.duration") }}</TableHead>
        <TableHead class="w-full" aria-hidden="true"></TableHead>
        <TableHead class="w-16 text-right">{{ t("common.actions") }}</TableHead>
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
            v-html="sanitizeHighlightText(getWebSearchQuery(log), searchQuery)"
          ></span>
        </TableCell>
        <TableCell class="text-xs hidden @min-[640px]:table-cell">
          <div class="flex items-center gap-1.5">
            <BrandMark
              size="xs"
              :icon="providerIcon({ type: log.provider || 'searxng' })"
              :label="log.provider || 'searxng'"
            />
            <Badge variant="outline" class="font-mono">{{ log.provider || "searxng" }}</Badge>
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
        <TableCellCode
          class="hidden @min-[768px]:table-cell"
          :title="durationTitleOrFailed(log, log.response_time_ms, t('logs.failed'))"
        >
          {{ formatDurationOrFailed(log, log.response_time_ms, t("logs.failed")) }}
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
            @click.stop="emit('viewDetails', log)"
          >
            <Eye class="size-5 text-muted-foreground" aria-hidden="true" />
          </Button>
        </TableCellActions>
      </TableRow>
    </TableBody>
  </Table>
</template>
