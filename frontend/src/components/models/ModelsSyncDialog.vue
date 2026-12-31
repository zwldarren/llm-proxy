<script setup lang="ts">
import { RefreshCw, Search } from "@lucide/vue";
import { computed, onMounted, ref } from "vue";
import { useI18n } from "vue-i18n";
import { toast } from "vue-sonner";
import BrandMark from "@/components/common/BrandMark.vue";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Dialog, DialogContent, DialogFooter, DialogHeader } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { metadataApi, pricingApi } from "@/services/api/config";
import { modelIcon } from "@/utils/icons";
import { tierThresholdLabel } from "@/utils/pricingTiers";
import {
  applySourceToRow,
  buildSelectedUpdates,
  changedExtraChips,
  changedServiceTierChips,
  changedTierChips,
  fmtPrice,
  isActionable,
  isPureAddition,
  metaChanges,
  priceStatus,
  rowHasAnyDiff,
  isRowPureFill,
  samePrice,
  buildUnifiedRows,
} from "./syncReview";

import type { FilterKey, ReviewRow } from "./syncReview";
import type { SyncMetadataResult, SyncPricingResult } from "@/types/schemas";

/**
 * Unified models.dev review: pricing and capabilities side by side in one
 * table, one source selector per row, and a single one-click apply.
 */
defineOptions({ name: "ModelsSyncDialog" });

defineProps<{ open: boolean }>();
const emit = defineEmits<{
  "update:open": [value: boolean];
  applied: [];
}>();

const { t } = useI18n();

const pricingStatus = ref<"idle" | "loading" | "ready" | "error">("idle");
const metadataStatus = ref<"idle" | "loading" | "ready" | "error">("idle");
const pricingError = ref<string | null>(null);
const metadataError = ref<string | null>(null);

const rows = ref<ReviewRow[]>([]);
const activeFilter = ref<FilterKey>("changes");
const searchQuery = ref("");

const applying = ref(false);
const applyError = ref<string | null>(null);

const loading = computed(
  () => pricingStatus.value === "loading" || metadataStatus.value === "loading"
);
const bothFailed = computed(
  () => pricingStatus.value === "error" && metadataStatus.value === "error"
);
const failedSectionLabels = computed(() => {
  const labels: string[] = [];
  if (pricingStatus.value === "error") labels.push(t("models.sync.modePricing"));
  if (metadataStatus.value === "error") labels.push(t("models.sync.modeCapabilities"));
  return labels;
});

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

async function fetchPreview() {
  if (applying.value) return;
  pricingStatus.value = "loading";
  metadataStatus.value = "loading";
  pricingError.value = null;
  metadataError.value = null;
  applyError.value = null;

  const [pricingOutcome, metadataOutcome] = await Promise.allSettled([
    pricingApi.fetchPreview(),
    metadataApi.fetchPreview(),
  ]);

  let pricingResults: SyncPricingResult[] = [];
  let metadataResults: SyncMetadataResult[] | null = null;

  if (pricingOutcome.status === "fulfilled" && pricingOutcome.value.success) {
    pricingStatus.value = "ready";
    pricingResults = pricingOutcome.value.results;
  } else {
    pricingStatus.value = "error";
    pricingError.value =
      pricingOutcome.status === "rejected"
        ? errorMessage(pricingOutcome.reason)
        : pricingOutcome.value.error || t("models.pricingSync.fetchFailed");
  }

  if (metadataOutcome.status === "fulfilled" && metadataOutcome.value.success) {
    metadataStatus.value = "ready";
    metadataResults = metadataOutcome.value.results;
  } else {
    metadataStatus.value = "error";
    metadataError.value =
      metadataOutcome.status === "rejected"
        ? errorMessage(metadataOutcome.reason)
        : metadataOutcome.value.error || t("models.capabilitySync.fetchFailed");
  }

  rows.value = buildUnifiedRows(pricingResults, metadataResults);
  activeFilter.value = "changes";
}

onMounted(fetchPreview);

// ---- Source & price editing ----
function onSourceChange(row: ReviewRow, source: string) {
  applySourceToRow(row, source);
  editingCell.value = null;
}

const editingCell = ref<{ key: string; field: "input" | "output" } | null>(null);
const editingValue = ref("");

function startEdit(row: ReviewRow, field: "input" | "output") {
  if (!row.candidatePrice) return;
  editingCell.value = { key: row.key, field };
  const v = row.candidatePrice[field];
  editingValue.value = v === null ? "" : String(v);
}

function commitEdit(row: ReviewRow) {
  if (!editingCell.value || !row.candidatePrice) return;
  const raw = editingValue.value.trim();
  const parsed = raw === "" ? null : Number(raw);
  if (parsed === null || (Number.isFinite(parsed) && parsed >= 0)) {
    row.candidatePrice[editingCell.value.field] = parsed;
    editingCell.value = null;
  } else {
    const current = row.candidatePrice[editingCell.value.field];
    editingValue.value = current === null ? "" : String(current);
  }
}

function cancelEdit() {
  editingCell.value = null;
}

function pctChange(oldV: number | null, newV: number | null): string | null {
  if (oldV === null || newV === null || oldV === 0) return null;
  const pct = ((newV - oldV) / oldV) * 100;
  if (Math.abs(pct) < 0.05) return null;
  return `${pct > 0 ? "+" : ""}${pct.toFixed(0)}%`;
}

// ---- Filters & selection ----
function matchesSearch(row: ReviewRow): boolean {
  const q = searchQuery.value.trim().toLowerCase();
  if (!q) return true;
  return (
    row.modelName.toLowerCase().includes(q) ||
    row.provider.toLowerCase().includes(q) ||
    row.providerModelName.toLowerCase().includes(q)
  );
}

const filterCounts = computed(() => ({
  changes: rows.value.filter((r) => r.initialBucket === "changes").length,
  unchanged: rows.value.filter((r) => r.initialBucket === "unchanged").length,
  nodata: rows.value.filter((r) => r.initialBucket === "nodata").length,
}));

const filterOptions = computed(() => [
  {
    key: "changes" as const,
    label: t("models.pricingSync.tabChanges"),
    count: filterCounts.value.changes,
    visible: true,
  },
  {
    key: "unchanged" as const,
    label: t("models.pricingSync.tabUnchanged"),
    count: filterCounts.value.unchanged,
    visible: true,
  },
  {
    key: "nodata" as const,
    label: t("models.pricingSync.tabNoData"),
    count: filterCounts.value.nodata,
    visible: filterCounts.value.nodata > 0,
  },
]);

const selectableFilters = computed(() => filterOptions.value.filter((o) => o.visible));

const displayedRows = computed(() => {
  const base = rows.value.filter((r) => r.initialBucket === activeFilter.value);
  return base.filter(matchesSearch);
});

const visibleActionable = computed(() => displayedRows.value.filter(isActionable));
const allVisibleSelected = computed(
  () => visibleActionable.value.length > 0 && visibleActionable.value.every((r) => r.selected)
);
const someVisibleSelected = computed(() => visibleActionable.value.some((r) => r.selected));

function onSelectAll(checked: boolean | "indeterminate") {
  const value = checked === "indeterminate" ? false : Boolean(checked);
  for (const row of visibleActionable.value) row.selected = value;
}

const emptyStateMessage = computed(() => {
  if (rows.value.length === 0) {
    return {
      title: t("models.sync.noModelsTitle"),
      description: t("models.sync.noModelsDescription"),
    };
  }
  if (activeFilter.value === "changes") {
    return {
      title: t("models.sync.empty.upToDate"),
      description: t("models.sync.empty.upToDateDescription"),
    };
  }
  if (activeFilter.value === "unchanged") {
    return {
      title: t("models.sync.empty.unchanged"),
      description: t("models.sync.empty.unchangedDescription"),
    };
  }
  return {
    title: t("models.sync.empty.nodata"),
    description: t("models.sync.empty.nodataDescription"),
  };
});

// ---- One write for both payloads ----
const selectedUpdates = computed(() => buildSelectedUpdates(rows.value));
const pricingWriteCount = computed(() => selectedUpdates.value.pricingUpdates.length);
const metadataWriteCount = computed(() => selectedUpdates.value.metadataUpdates.length);
const totalApplicable = computed(() => pricingWriteCount.value + metadataWriteCount.value);
const blockedCount = computed(
  () => rows.value.filter((r) => !r.selected && rowHasAnyDiff(r) && !isRowPureFill(r)).length
);

const writeSummary = computed(() => {
  const parts: string[] = [];
  if (pricingWriteCount.value > 0) {
    parts.push(
      t("models.sync.parts.pricing", { count: pricingWriteCount.value }, pricingWriteCount.value)
    );
  }
  if (metadataWriteCount.value > 0) {
    parts.push(
      t(
        "models.sync.parts.capabilities",
        { count: metadataWriteCount.value },
        metadataWriteCount.value
      )
    );
  }
  return parts.join(" · ");
});

function close() {
  if (applying.value) return;
  emit("update:open", false);
}

function requestOpen(value: boolean) {
  if (!value && applying.value) return;
  emit("update:open", value);
}

async function applyAll() {
  if (applying.value || totalApplicable.value === 0) return;
  applying.value = true;
  applyError.value = null;

  const { pricingUpdates, metadataUpdates } = selectedUpdates.value;
  const [pricingOutcome, capabilitiesOutcome] = await Promise.allSettled([
    pricingUpdates.length > 0
      ? pricingApi.applyPricing({ updates: pricingUpdates })
      : Promise.resolve(null),
    metadataUpdates.length > 0
      ? metadataApi.applyMetadata({ updates: metadataUpdates })
      : Promise.resolve(null),
  ]);

  const pricing = pricingOutcome.status === "fulfilled" ? pricingOutcome.value : null;
  const capabilities =
    capabilitiesOutcome.status === "fulfilled" ? capabilitiesOutcome.value : null;
  const pricingApplied = pricing?.applied_count ?? 0;
  const capabilitiesApplied = capabilities?.applied_count ?? 0;

  const failures: string[] = [];
  if (pricingOutcome.status === "rejected" || (pricing?.failed_count ?? 0) > 0) {
    failures.push(
      t("models.sync.result.pricingFailed", {
        count: pricingOutcome.status === "rejected" ? pricingUpdates.length : pricing!.failed_count,
      })
    );
  }
  if (capabilitiesOutcome.status === "rejected" || (capabilities?.failed_count ?? 0) > 0) {
    failures.push(
      t("models.sync.result.capabilitiesFailed", {
        count:
          capabilitiesOutcome.status === "rejected"
            ? metadataUpdates.length
            : capabilities!.failed_count,
      })
    );
  }

  if (pricingApplied > 0 || capabilitiesApplied > 0) emit("applied");
  applying.value = false;

  if (failures.length > 0) {
    applyError.value = t("models.sync.result.errorHint", { failed: failures.join(", ") });
    toast.error(t("models.sync.result.titleFailed"), { description: applyError.value });
    return;
  }

  const summary = writeSummary.value;
  toast.success(t("models.sync.result.titleSuccess"), { description: summary });
  emit("update:open", false);
}
</script>

<template>
  <Dialog :open="open" @update:open="requestOpen">
    <DialogContent size="screen" layout="flush">
      <DialogHeader
        variant="band"
        :title="t('models.sync.title')"
        :description="t('models.sync.subtitle')"
      >
        <template #actions>
          <Button variant="outline" size="sm" :disabled="applying || loading" @click="fetchPreview">
            <RefreshCw class="h-3.5 w-3.5" :class="loading ? 'animate-spin' : ''" />
            {{ t("models.sync.refetch") }}
          </Button>
        </template>
      </DialogHeader>

      <!-- Toolbar: one filter + search across combined rows, no section tabs. -->
      <div class="flex flex-wrap items-center gap-3 border-b border-border px-6 py-2.5">
        <div class="flex items-center gap-2">
          <span class="text-xs text-muted-foreground">{{ t("models.sync.filterLabel") }}</span>
          <Select
            :model-value="activeFilter"
            @update:model-value="(v) => (activeFilter = String(v) as FilterKey)"
          >
            <SelectTrigger class="h-8 w-[200px] text-xs">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem v-for="option in selectableFilters" :key="option.key" :value="option.key">
                {{ option.label }} · {{ option.count }}
              </SelectItem>
            </SelectContent>
          </Select>
        </div>

        <div class="relative isolate ml-auto">
          <Search
            class="pointer-events-none absolute left-2.5 top-1/2 z-10 h-3.5 w-3.5 -translate-y-1/2 text-muted-foreground"
            aria-hidden="true"
          />
          <Input
            v-model="searchQuery"
            :placeholder="t('models.sync.searchPlaceholder')"
            class="h-8 w-64 pl-8 text-sm"
          />
        </div>
      </div>

      <div class="flex min-h-0 flex-1 flex-col overflow-hidden">
        <!-- Initial loading / both endpoints failed -->
        <div
          v-if="(loading && rows.length === 0) || bothFailed"
          class="flex flex-1 flex-col items-center justify-center gap-3 px-6 text-center"
        >
          <template v-if="bothFailed">
            <p class="max-w-md text-sm text-status-error">
              {{ pricingError ?? metadataError ?? t("models.sync.fetchFailed") }}
            </p>
            <Button variant="outline" size="sm" @click="fetchPreview">
              <RefreshCw class="h-3.5 w-3.5" />
              {{ t("common.retry") }}
            </Button>
          </template>
          <template v-else>
            <RefreshCw class="h-4 w-4 animate-spin text-muted-foreground" />
            <span class="text-sm text-muted-foreground">{{ t("models.sync.fetching") }}</span>
          </template>
        </div>

        <!-- Unified table -->
        <div v-else class="min-h-0 flex-1 overflow-auto">
          <Table
            v-if="displayedRows.length > 0"
            class="w-max min-w-full"
            container-class="border-0 bg-transparent rounded-none"
          >
            <TableHeader class="config-thead bg-card">
              <TableRow class="hover:border-l-transparent hover:bg-transparent">
                <TableHead class="w-10">
                  <Checkbox
                    v-if="visibleActionable.length > 0"
                    :model-value="
                      allVisibleSelected ? true : someVisibleSelected ? 'indeterminate' : false
                    "
                    :aria-label="t('models.pricingSync.selectAll')"
                    @update:model-value="onSelectAll"
                  />
                </TableHead>
                <TableHead class="min-w-[230px]">{{ t("models.pricingSync.colModel") }}</TableHead>
                <TableHead class="w-44">{{ t("models.pricingSync.colSource") }}</TableHead>
                <TableHead class="min-w-[230px]">{{ t("models.sync.colPrice") }}</TableHead>
                <TableHead class="min-w-[280px] max-w-[520px]">
                  {{ t("models.sync.modeCapabilities") }}
                </TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              <TableRow
                v-for="row in displayedRows"
                :key="row.key"
                class="data-[state=selected]:bg-primary/[0.06]"
                :data-state="row.selected ? 'selected' : undefined"
              >
                <TableCell class="align-top">
                  <Checkbox
                    v-if="isActionable(row)"
                    v-model="row.selected"
                    :aria-label="row.modelName"
                  />
                </TableCell>
                <TableCell class="align-top">
                  <div class="flex items-start gap-2.5">
                    <BrandMark
                      :icon="modelIcon({ name: row.modelName, provider: row.provider })"
                      :label="row.modelName"
                      size="xs"
                      class="mt-0.5"
                    />
                    <div class="min-w-0">
                      <div class="truncate font-mono text-[13px] font-medium">
                        {{ row.modelName }}
                      </div>
                      <div
                        v-if="row.provider"
                        class="truncate font-mono text-[11px] text-muted-foreground"
                      >
                        {{ row.provider }} · {{ row.providerModelName }}
                      </div>
                      <div
                        v-if="row.sourceOptions.length === 0"
                        class="mt-0.5 text-xs text-muted-foreground"
                      >
                        {{ t("models.capabilitySync.nodataHint") }}
                      </div>
                    </div>
                  </div>
                </TableCell>
                <TableCell class="align-top">
                  <Select
                    v-if="isActionable(row) && row.sourceOptions.length > 1"
                    :model-value="row.sourceKey ?? undefined"
                    :aria-label="`${t('models.pricingSync.colSource')} ${row.modelName}`"
                    @update:model-value="(v) => onSourceChange(row, String(v))"
                  >
                    <SelectTrigger class="h-8 w-full font-mono text-xs">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem
                        v-for="source in row.sourceOptions"
                        :key="source"
                        :value="source"
                        class="font-mono text-xs"
                      >
                        {{ source }}
                      </SelectItem>
                    </SelectContent>
                  </Select>
                  <span v-else class="font-mono text-xs text-muted-foreground">
                    {{ row.sourceKey ?? "—" }}
                  </span>
                </TableCell>

                <!-- Pricing: input/output on two compact lines, inline editable -->
                <TableCell class="align-top">
                  <div v-if="row.candidatePrice && row.mappingId !== null" class="space-y-1">
                    <div v-if="priceStatus(row) === 'new' || priceStatus(row) === 'changed'">
                      <Badge
                        variant="outline"
                        class="px-1.5 py-0 text-[11px]"
                        :class="
                          priceStatus(row) === 'new'
                            ? 'border-status-success/40 text-status-success'
                            : 'border-action-amber/40 text-action-amber'
                        "
                      >
                        {{
                          priceStatus(row) === "new"
                            ? t("models.pricingSync.badgeNew")
                            : t("models.pricingSync.badgeOverwrite")
                        }}
                      </Badge>
                    </div>

                    <!-- Input -->
                    <div class="flex flex-wrap items-center gap-1.5 text-data">
                      <span
                        class="w-12 shrink-0 text-[11px] whitespace-nowrap text-muted-foreground"
                      >
                        {{ t("models.sync.priceIn") }}
                      </span>
                      <template v-if="!samePrice(row.candidatePrice.input, row.oldPrice.input)">
                        <span class="text-xs text-muted-foreground">{{
                          fmtPrice(row.oldPrice.input)
                        }}</span>
                        <span class="text-xs text-muted-foreground">→</span>
                      </template>
                      <input
                        v-if="editingCell?.key === row.key && editingCell.field === 'input'"
                        v-model="editingValue"
                        type="number"
                        step="any"
                        min="0"
                        :aria-label="`${row.modelName} ${t('models.sync.priceIn')}`"
                        class="h-7 w-20 rounded border border-ring bg-background px-1.5 text-right font-mono text-data outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
                        autofocus
                        @blur="commitEdit(row)"
                        @keydown.enter="commitEdit(row)"
                        @keydown.esc="cancelEdit"
                      />
                      <button
                        v-else
                        type="button"
                        class="-mx-1 cursor-text rounded px-1 font-mono hover:bg-muted focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
                        :class="
                          samePrice(row.candidatePrice.input, row.oldPrice.input)
                            ? 'text-muted-foreground'
                            : row.oldPrice.input !== null &&
                                row.candidatePrice.input !== null &&
                                row.candidatePrice.input > row.oldPrice.input
                              ? 'text-action-amber'
                              : 'text-status-success'
                        "
                        @click="startEdit(row, 'input')"
                      >
                        {{ fmtPrice(row.candidatePrice.input) }}
                      </button>
                      <span
                        v-if="pctChange(row.oldPrice.input, row.candidatePrice.input)"
                        class="text-[11px]"
                        :class="
                          (row.candidatePrice.input ?? 0) > (row.oldPrice.input ?? 0)
                            ? 'text-action-amber'
                            : 'text-status-success'
                        "
                      >
                        {{ pctChange(row.oldPrice.input, row.candidatePrice.input) }}
                      </span>
                    </div>

                    <!-- Output -->
                    <div class="flex flex-wrap items-center gap-1.5 text-data">
                      <span
                        class="w-12 shrink-0 text-[11px] whitespace-nowrap text-muted-foreground"
                      >
                        {{ t("models.sync.priceOut") }}
                      </span>
                      <template v-if="!samePrice(row.candidatePrice.output, row.oldPrice.output)">
                        <span class="text-xs text-muted-foreground">{{
                          fmtPrice(row.oldPrice.output)
                        }}</span>
                        <span class="text-xs text-muted-foreground">→</span>
                      </template>
                      <input
                        v-if="editingCell?.key === row.key && editingCell.field === 'output'"
                        v-model="editingValue"
                        type="number"
                        step="any"
                        min="0"
                        :aria-label="`${row.modelName} ${t('models.sync.priceOut')}`"
                        class="h-7 w-20 rounded border border-ring bg-background px-1.5 text-right font-mono text-data outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
                        autofocus
                        @blur="commitEdit(row)"
                        @keydown.enter="commitEdit(row)"
                        @keydown.esc="cancelEdit"
                      />
                      <button
                        v-else
                        type="button"
                        class="-mx-1 cursor-text rounded px-1 font-mono hover:bg-muted focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
                        :class="
                          samePrice(row.candidatePrice.output, row.oldPrice.output)
                            ? 'text-muted-foreground'
                            : row.oldPrice.output !== null &&
                                row.candidatePrice.output !== null &&
                                row.candidatePrice.output > row.oldPrice.output
                              ? 'text-action-amber'
                              : 'text-status-success'
                        "
                        @click="startEdit(row, 'output')"
                      >
                        {{ fmtPrice(row.candidatePrice.output) }}
                      </button>
                      <span
                        v-if="pctChange(row.oldPrice.output, row.candidatePrice.output)"
                        class="text-[11px]"
                        :class="
                          (row.candidatePrice.output ?? 0) > (row.oldPrice.output ?? 0)
                            ? 'text-action-amber'
                            : 'text-status-success'
                        "
                      >
                        {{ pctChange(row.oldPrice.output, row.candidatePrice.output) }}
                      </span>
                    </div>

                    <!-- Changed extra rate dimensions only; unchanged chips are noise -->
                    <div
                      v-if="
                        changedExtraChips(row).length ||
                        changedTierChips(row).length ||
                        changedServiceTierChips(row).length
                      "
                      class="space-y-0.5 pt-0.5"
                    >
                      <div class="flex flex-wrap gap-1">
                        <span
                          v-for="chip in changedExtraChips(row)"
                          :key="chip.labelKey"
                          class="inline-flex items-center gap-1 rounded border border-border px-1.5 py-0.5 font-mono text-[11px] text-data"
                        >
                          <span class="font-sans text-muted-foreground">{{
                            t(chip.labelKey)
                          }}</span>
                          <span v-if="chip.oldV !== null" class="text-muted-foreground">
                            {{ fmtPrice(chip.oldV) }} →
                          </span>
                          <span>{{ fmtPrice(chip.newV) }}</span>
                        </span>
                      </div>
                      <div
                        v-for="tier in changedTierChips(row)"
                        :key="tier.key"
                        class="flex items-center gap-1 text-[11px] text-data"
                      >
                        <span class="text-muted-foreground">
                          {{ t("models.pricingSync.tierChip") }}
                          {{ tierThresholdLabel(t, tier.key) }}
                        </span>
                        <span v-if="tier.oldText" class="text-muted-foreground">
                          {{ tier.oldText }} →
                        </span>
                        <span class="text-action-amber">{{ tier.newText }}</span>
                      </div>
                      <div
                        v-for="mode in changedServiceTierChips(row)"
                        :key="mode.name"
                        class="flex items-center gap-1 text-[11px] text-data"
                      >
                        <span class="text-muted-foreground">
                          {{ t("models.pricingSync.serviceTierChip") }} {{ mode.name }}
                        </span>
                        <span v-if="mode.oldText" class="text-muted-foreground">
                          {{ mode.oldText }} →
                        </span>
                        <span class="text-action-amber">{{ mode.newText ?? "—" }}</span>
                      </div>
                    </div>
                  </div>
                  <span v-else class="text-xs text-muted-foreground">
                    {{ row.mappingId === null ? "—" : t("models.sync.noPriceForSource") }}
                  </span>
                </TableCell>

                <!-- Capabilities: changed fields from the same source -->
                <TableCell class="min-w-[280px] max-w-[520px] align-top">
                  <template v-if="row.hasMetadataPreview">
                    <div v-if="metaChanges(row).length" class="flex flex-wrap items-center gap-1">
                      <Badge
                        variant="outline"
                        class="px-1.5 py-0 text-[11px]"
                        :class="
                          isPureAddition(metaChanges(row))
                            ? 'border-status-success/40 text-status-success'
                            : 'border-action-amber/40 text-action-amber'
                        "
                      >
                        {{
                          isPureAddition(metaChanges(row))
                            ? t("models.capabilitySync.badgeFill")
                            : t("models.capabilitySync.badgeOverwrite")
                        }}
                      </Badge>
                      <span
                        v-for="change in metaChanges(row)"
                        :key="change.field"
                        class="inline-flex items-center gap-1 rounded border border-border px-1.5 py-0.5 text-[11px] text-data"
                      >
                        <span class="text-muted-foreground">{{ t(change.labelKey) }}</span>
                        <template v-if="!change.noOld">
                          <span class="text-muted-foreground">{{ change.oldLabel }}</span>
                          <span class="text-muted-foreground">→</span>
                        </template>
                        <span>{{ change.newLabel }}</span>
                      </span>
                    </div>
                    <span v-else class="text-xs text-muted-foreground">—</span>
                  </template>
                  <span v-else class="text-xs text-muted-foreground">—</span>
                </TableCell>
              </TableRow>
            </TableBody>
          </Table>

          <div v-else class="flex flex-col items-center gap-2 px-6 py-16 text-center">
            <p class="text-sm font-medium">{{ emptyStateMessage.title }}</p>
            <p class="max-w-sm text-sm text-muted-foreground">
              {{ emptyStateMessage.description }}
            </p>
          </div>
        </div>
      </div>

      <!-- One bottom bar, one click to write both price and capability updates. -->
      <DialogFooter variant="bar">
        <div class="flex w-full flex-wrap items-center justify-between gap-3">
          <div class="min-w-0 flex-1 space-y-0.5">
            <p class="text-sm">
              <template v-if="totalApplicable > 0">
                {{ writeSummary }}
              </template>
              <template v-else>{{ t("models.sync.selectionNone") }}</template>
            </p>
            <p class="text-xs text-muted-foreground">
              <span v-if="blockedCount > 0" class="text-status-warning">
                {{ t("models.sync.warnBlocked", { count: blockedCount }, blockedCount) }}
              </span>
              <span
                v-for="label in failedSectionLabels"
                :key="label"
                class="text-status-error"
                :class="blockedCount > 0 ? 'ml-2' : ''"
              >
                {{ t("models.sync.warnSectionFailed", { section: label }) }}
              </span>
              <span v-if="blockedCount === 0 && failedSectionLabels.length === 0">
                {{ t("models.sync.hint.review") }}
              </span>
            </p>
            <p v-if="applyError" role="alert" class="text-xs text-status-error">
              {{ applyError }}
            </p>
          </div>
          <div class="flex items-center gap-2">
            <Button variant="outline" :disabled="applying" @click="close">
              {{ t("common.cancel") }}
            </Button>
            <Button :disabled="totalApplicable === 0 || applying" @click="applyAll">
              <RefreshCw v-if="applying" class="h-4 w-4 animate-spin" aria-hidden="true" />
              {{
                applying
                  ? t("models.sync.applying")
                  : t("models.sync.apply", { count: totalApplicable }, totalApplicable)
              }}
            </Button>
          </div>
        </div>
      </DialogFooter>
    </DialogContent>
  </Dialog>
</template>
