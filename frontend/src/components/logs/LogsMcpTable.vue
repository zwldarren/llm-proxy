<script setup lang="ts">
import { Eye } from "@lucide/vue";
import { useI18n } from "vue-i18n";
import StatusBadge from "@/components/common/StatusBadge.vue";
import TableCellActions from "@/components/common/TableCellActions.vue";
import TableCellCode from "@/components/common/TableCellCode.vue";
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

const getMcpOperation = (log: LogListItemType): string =>
  (log.log_metadata?.mcp_operation as string | undefined) || "-";
const getMcpResourceName = (log: LogListItemType): string =>
  (log.log_metadata?.mcp_resource_name as string | undefined) || "-";
const getMcpServer = (log: LogListItemType): string =>
  (log.log_metadata?.mcp_server as string | undefined) || log.model || "-";
</script>

<template>
  <Table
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
        <TableHead class="hidden @min-[768px]:table-cell">{{ t("logs.mcpResource") }}</TableHead>
        <TableHead>{{ t("logs.status") }}</TableHead>
        <TableHead class="hidden @min-[768px]:table-cell">{{ t("logs.duration") }}</TableHead>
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
        <TableCell class="text-xs">
          <Badge variant="secondary" class="font-mono">
            <!-- eslint-disable-next-line vue/no-v-html -->
            <span v-html="sanitizeHighlightText(getMcpServer(log), searchQuery)"></span>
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
        <TableCellCode
          class="hidden @min-[768px]:table-cell"
          :title="durationTitleOrFailed(log, log.response_time_ms, t('logs.failed'))"
        >
          {{ formatDurationOrFailed(log, log.response_time_ms, t("logs.failed")) }}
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
            @click.stop="emit('viewDetails', log)"
          >
            <Eye class="size-5 text-muted-foreground" aria-hidden="true" />
          </Button>
        </TableCellActions>
      </TableRow>
    </TableBody>
  </Table>
</template>
