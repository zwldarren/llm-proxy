<script setup lang="ts">
import { Eye } from "@lucide/vue";
import { useI18n } from "vue-i18n";
import StatusBadge from "@/components/common/StatusBadge.vue";
import TableCellActions from "@/components/common/TableCellActions.vue";
import TableCellCode from "@/components/common/TableCellCode.vue";
import TableCellNumeric from "@/components/common/TableCellNumeric.vue";
import TableCellTimestamp from "@/components/common/TableCellTimestamp.vue";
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
import { formatDate, getActor, getStatusType } from "@/utils/format";
import { shortEndpoint } from "@/utils/logFormat";
import { sanitizeHighlightText } from "@/utils/sanitize";
import { durationTitleOrFailed, formatDurationOrFailed } from "./format";

defineProps<{
  logs: LogListItemType[];
  searchQuery: string;
  detailLoadingId: string | null;
  auditListAction: (log: LogListItemType) => string;
  rowActionLabel: (log: LogListItemType) => string;
}>();

const emit = defineEmits<{
  viewDetails: [log: LogListItemType];
}>();

const { t } = useI18n();
</script>

<template>
  <Table
    class="table-modern table-sticky-actions"
    container-class="@container h-full border-0 bg-transparent rounded-none overflow-x-auto"
  >
    <TableHeader class="config-thead">
      <TableRow class="hover:bg-transparent hover:border-l-transparent">
        <TableHead class="table-head-cell">{{ t("logs.timestamp") }}</TableHead>
        <TableHead class="text-xs">{{ t("logs.action") }}</TableHead>
        <TableHead class="text-xs hidden @min-[640px]:table-cell">{{ t("logs.actor") }}</TableHead>
        <TableHead class="text-xs hidden @min-[1024px]:table-cell">{{
          t("logs.ipAddress")
        }}</TableHead>
        <TableHead class="hidden @min-[768px]:table-cell">{{ t("logs.resource") }}</TableHead>
        <TableHead>{{ t("logs.result") }}</TableHead>
        <TableHead class="text-right hidden @min-[768px]:table-cell">{{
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
        @click="emit('viewDetails', log)"
        class="table-row-hover relative"
      >
        <TableCellTimestamp>{{ formatDate(log.timestamp) }}</TableCellTimestamp>
        <TableCell>
          <div class="flex items-center gap-2">
            <StatusBadge variant="http" :http-method="log.method">{{ log.method }}</StatusBadge>
            <span class="text-xs font-medium text-foreground">{{ auditListAction(log) }}</span>
          </div>
        </TableCell>
        <TableCell class="text-xs hidden @min-[640px]:table-cell">
          <!-- eslint-disable-next-line vue/no-v-html -->
          <span
            class="font-medium"
            v-html="sanitizeHighlightText(getActor(log), searchQuery)"
          ></span>
        </TableCell>
        <TableCell class="text-xs hidden @min-[1024px]:table-cell">
          <span class="font-mono text-muted-foreground">{{ log.client_ip || "—" }}</span>
        </TableCell>
        <TableCellCode class="hidden @min-[768px]:table-cell max-w-56">
          <span class="block truncate" :title="log.endpoint">{{
            shortEndpoint(log.endpoint)
          }}</span>
        </TableCellCode>
        <TableCell>
          <StatusBadge variant="status" :status="getStatusType(log.status_code)" mono>
            {{ log.status_code }}
          </StatusBadge>
        </TableCell>
        <TableCellNumeric
          class="hidden @min-[768px]:table-cell"
          :title="durationTitleOrFailed(log, log.response_time_ms, t('logs.failed'))"
        >
          {{ formatDurationOrFailed(log, log.response_time_ms, t("logs.failed")) }}
        </TableCellNumeric>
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
