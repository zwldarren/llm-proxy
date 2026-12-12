<script setup lang="ts">
import {
  AlertCircle,
  ArrowRight,
  CheckSquare,
  ChevronDown,
  Download,
  Loader2,
  RefreshCw,
  Search,
  SlidersHorizontal,
} from "@lucide/vue";
import { computed, ref, watch } from "vue";
import { useI18n } from "vue-i18n";
import { useRouter } from "vue-router";
import { toast } from "vue-sonner";
import BrandMark from "@/components/common/BrandMark.vue";
import { FILTER_CHIP_BASE, filterChipClass } from "@/components/models/chipStyles";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Dialog, DialogContent, DialogFooter, DialogHeader } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { NumberInput } from "@/components/ui/number-input";
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { configApi } from "@/services/api/config";
import { useModelStore } from "@/stores/models";
import { useProviderStore } from "@/stores/providers";
import type {
  ModelBatchImportConflictStrategy,
  ModelBatchImportItem,
  ModelRead,
  ProviderModelInfo,
} from "@/types/schemas";
import { getErrorMessage } from "@/utils/error";
import { formatContextLength } from "@/utils/format";
import { modelIcon, providerIcon } from "@/utils/icons";

defineOptions({ name: "ModelsImportDialog" });

const props = defineProps<{
  open: boolean;
  /** Optional provider to pre-select when opening the dialog. */
  initialProvider?: string;
}>();

const emit = defineEmits<{
  "update:open": [value: boolean];
  imported: [];
}>();

const { t } = useI18n();
const router = useRouter();
const modelStore = useModelStore();
const providerStore = useProviderStore();

type StatusFilter = "all" | "importable" | "existing";
type RowActionStatus = "new" | "attach" | "mapped" | "exists";

interface ImportCandidateRow {
  upstream: ProviderModelInfo;
  targetName: string;
  status: RowActionStatus;
  selectable: boolean;
  nameTooLong: boolean;
}

const selectedProvider = ref("");
const conflictStrategy = ref<ModelBatchImportConflictStrategy>("skip");
const namePrefix = ref("");
const stripOrgPrefix = ref(false);
const autoFillMetadata = ref(true);
const defaultPriority = ref<number>(0);
const defaultWeight = ref<number>(1);
const showAdvancedOptions = ref(false);

const searchQuery = ref("");
const statusFilter = ref<StatusFilter>("all");

const upstreamModels = ref<ProviderModelInfo[]>([]);
const isFetching = ref(false);
const fetchError = ref<string | null>(null);
const hasFetched = ref(false);
const isImporting = ref(false);

/** Tracks selected upstream model IDs. */
const selectedIds = ref<Set<string>>(new Set());

const providers = computed(() => providerStore.providers);

const existingModelMap = computed(() => {
  const map = new Map<string, ModelRead>();
  for (const m of modelStore.models) {
    map.set(m.name, m);
  }
  return map;
});

function computeTargetName(upstreamId: string): string {
  let base = upstreamId.trim();
  if (stripOrgPrefix.value) {
    const slashIdx = base.lastIndexOf("/");
    if (slashIdx >= 0 && slashIdx < base.length - 1) {
      base = base.slice(slashIdx + 1);
    }
  }
  const prefix = namePrefix.value.trim();
  return prefix ? `${prefix}${base}` : base;
}

const candidateRows = computed<ImportCandidateRow[]>(() => {
  const provName = selectedProvider.value;
  return upstreamModels.value.map((upstream) => {
    const targetName = computeTargetName(upstream.id);
    const nameTooLong = targetName.length > 100 || targetName.length === 0;
    const existing = existingModelMap.value.get(targetName);

    let status: RowActionStatus;
    if (!existing) {
      status = "new";
    } else {
      const alreadyHasProvider = existing.providers?.some((p) => p.provider_name === provName);
      if (alreadyHasProvider) {
        status = "mapped";
      } else if (conflictStrategy.value === "attach_provider") {
        status = "attach";
      } else {
        status = "exists";
      }
    }

    const selectable = !nameTooLong && (status === "new" || status === "attach");
    return { upstream, targetName, status, selectable, nameTooLong };
  });
});

const counts = computed(() => {
  let total = 0;
  let newCount = 0;
  let attachCount = 0;
  let existingCount = 0;
  for (const row of candidateRows.value) {
    total += 1;
    if (row.status === "new") newCount += 1;
    else if (row.status === "attach") attachCount += 1;
    else existingCount += 1;
  }
  return {
    total,
    newCount,
    attachCount,
    importableCount: newCount + attachCount,
    existingCount,
  };
});

const filteredRows = computed(() => {
  const query = searchQuery.value.trim().toLowerCase();
  return candidateRows.value.filter((row) => {
    if (statusFilter.value === "importable" && !row.selectable) return false;
    if (statusFilter.value === "existing" && row.selectable) return false;
    if (!query) return true;
    return (
      row.upstream.id.toLowerCase().includes(query) ||
      row.upstream.name.toLowerCase().includes(query) ||
      row.targetName.toLowerCase().includes(query) ||
      (row.upstream.owned_by?.toLowerCase().includes(query) ?? false) ||
      (row.upstream.description?.toLowerCase().includes(query) ?? false)
    );
  });
});

const selectableFilteredRows = computed(() => filteredRows.value.filter((r) => r.selectable));

const headerCheckboxState = computed<boolean | "indeterminate">(() => {
  const pool = selectableFilteredRows.value;
  if (pool.length === 0) return false;
  let count = 0;
  for (const r of pool) {
    if (selectedIds.value.has(r.upstream.id)) count += 1;
  }
  if (count === 0) return false;
  if (count === pool.length) return true;
  return "indeterminate";
});

const activeSelectionSummary = computed(() => {
  let newSelected = 0;
  let attachSelected = 0;
  const targetNames = new Set<string>();
  const duplicateUpstreamIds = new Set<string>();

  for (const row of candidateRows.value) {
    if (!row.selectable || !selectedIds.value.has(row.upstream.id)) continue;
    if (targetNames.has(row.targetName)) {
      duplicateUpstreamIds.add(row.upstream.id);
      continue;
    }
    targetNames.add(row.targetName);
    if (row.status === "new") newSelected += 1;
    else if (row.status === "attach") attachSelected += 1;
  }

  return {
    total: newSelected + attachSelected,
    newSelected,
    attachSelected,
    duplicateTargets: duplicateUpstreamIds.size,
    duplicateUpstreamIds,
  };
});

function selectAllImportable() {
  const next = new Set<string>();
  for (const row of candidateRows.value) {
    if (row.selectable) next.add(row.upstream.id);
  }
  selectedIds.value = next;
}

function selectAllNewOnly() {
  const next = new Set<string>();
  for (const row of candidateRows.value) {
    if (row.selectable && row.status === "new") next.add(row.upstream.id);
  }
  selectedIds.value = next;
}

function toggleAllVisible() {
  const pool = selectableFilteredRows.value;
  if (pool.length === 0) return;
  const allSelected = pool.every((r) => selectedIds.value.has(r.upstream.id));
  const next = new Set(selectedIds.value);
  for (const r of pool) {
    if (allSelected) next.delete(r.upstream.id);
    else next.add(r.upstream.id);
  }
  selectedIds.value = next;
}

function toggleRow(row: ImportCandidateRow) {
  if (!row.selectable) return;
  const next = new Set(selectedIds.value);
  if (next.has(row.upstream.id)) next.delete(row.upstream.id);
  else next.add(row.upstream.id);
  selectedIds.value = next;
}

function clearSelection() {
  selectedIds.value = new Set();
}

async function fetchUpstreamModels() {
  if (!selectedProvider.value) {
    upstreamModels.value = [];
    fetchError.value = null;
    hasFetched.value = false;
    return;
  }

  isFetching.value = true;
  fetchError.value = null;
  try {
    const response = await configApi.getProviderModels(selectedProvider.value);
    upstreamModels.value = response.models;
    hasFetched.value = true;
    // Pre-select every importable model so one click imports everything.
    selectAllImportable();
  } catch (e) {
    fetchError.value = getErrorMessage(e);
    upstreamModels.value = [];
    selectedIds.value = new Set();
  } finally {
    isFetching.value = false;
  }
}

watch(
  () => props.open,
  async (open) => {
    if (!open) return;
    if (!providerStore.ready && !providerStore.loading) {
      await providerStore.fetchProviders();
    }
    searchQuery.value = "";
    statusFilter.value = "all";
    const preferred =
      props.initialProvider && providers.value.some((p) => p.name === props.initialProvider)
        ? props.initialProvider
        : selectedProvider.value && providers.value.some((p) => p.name === selectedProvider.value)
          ? selectedProvider.value
          : (providers.value[0]?.name ?? "");

    if (preferred !== selectedProvider.value) {
      selectedProvider.value = preferred;
    } else if (preferred && !hasFetched.value) {
      void fetchUpstreamModels();
    }
  }
);

watch(selectedProvider, (next, prev) => {
  if (!props.open) return;
  if (next && next !== prev) {
    upstreamModels.value = [];
    hasFetched.value = false;
    void fetchUpstreamModels();
  }
});

// When switching conflict strategy to attach_provider, also select attachable rows
// so "Import All" naturally includes them; when switching back to skip, prune non-selectable.
watch(conflictStrategy, (strategy) => {
  const next = new Set<string>();
  for (const row of candidateRows.value) {
    if (!row.selectable) continue;
    if (
      selectedIds.value.has(row.upstream.id) ||
      (strategy === "attach_provider" && row.status === "attach")
    ) {
      next.add(row.upstream.id);
    }
  }
  selectedIds.value = next;
});

function perTokenToPerMillion(perToken?: number | null): number | null {
  if (typeof perToken !== "number" || !Number.isFinite(perToken) || perToken < 0) return null;
  return Number((perToken * 1_000_000).toFixed(6));
}

function formatPriceHint(upstream: ProviderModelInfo): string | null {
  const input = perTokenToPerMillion(upstream.pricing?.prompt);
  const output = perTokenToPerMillion(upstream.pricing?.completion);
  if (input === null && output === null) return null;
  const fmt = (v: number | null) => (v === null ? "—" : `$${v.toFixed(2)}`);
  return `${fmt(input)} / ${fmt(output)}`;
}

function buildImportItem(row: ImportCandidateRow): ModelBatchImportItem {
  const u = row.upstream;
  const item: ModelBatchImportItem = {
    name: row.targetName,
    provider_model_name: u.id,
  };

  if (autoFillMetadata.value) {
    if (u.description) item.description = u.description;
    if (typeof u.context_length === "number" && u.context_length > 0) {
      item.context_length = u.context_length;
    }
    const inputCost = perTokenToPerMillion(u.pricing?.prompt);
    const outputCost = perTokenToPerMillion(u.pricing?.completion);
    if (inputCost !== null) item.input_cost_per_1m = inputCost;
    if (outputCost !== null) item.output_cost_per_1m = outputCost;

    const inMods = u.architecture?.input_modalities ?? [];
    const outMods = u.architecture?.output_modalities ?? [];
    const params = u.supported_parameters ?? [];
    if (inMods.includes("image")) item.supports_images = true;
    if (inMods.includes("audio")) item.supports_audio_input = true;
    if (inMods.includes("video")) item.supports_video_input = true;
    if (outMods.includes("image")) item.supports_image_generation = true;
    if (outMods.includes("embeddings") || outMods.includes("embedding")) {
      item.supports_embedding = true;
    }
    if (params.includes("reasoning") || params.includes("include_reasoning")) {
      item.reasoning = true;
    }
    if (params.includes("tools")) item.tool_call = true;
    if (params.includes("structured_outputs") || params.includes("response_format")) {
      item.structured_output = true;
    }
  }

  return item;
}

async function runImport() {
  if (!selectedProvider.value || activeSelectionSummary.value.total === 0) return;
  isImporting.value = true;
  try {
    const seenTargets = new Set<string>();
    const items: ModelBatchImportItem[] = [];
    for (const row of candidateRows.value) {
      if (!row.selectable || !selectedIds.value.has(row.upstream.id)) continue;
      if (seenTargets.has(row.targetName)) continue;
      seenTargets.add(row.targetName);
      items.push(buildImportItem(row));
    }

    const res = await modelStore.batchImportModels({
      provider_name: selectedProvider.value,
      conflict_strategy: conflictStrategy.value,
      default_priority: Number.isFinite(defaultPriority.value)
        ? Math.max(0, defaultPriority.value)
        : 0,
      default_weight: Number.isFinite(defaultWeight.value) ? Math.max(0, defaultWeight.value) : 1,
      models: items,
    });

    const parts: string[] = [];
    if (res.created_count > 0) {
      parts.push(t("models.import.resultCreated", { count: res.created_count }));
    }
    if (res.attached_count > 0) {
      parts.push(t("models.import.resultAttached", { count: res.attached_count }));
    }
    if (res.skipped_count > 0) {
      parts.push(t("models.import.resultSkipped", { count: res.skipped_count }));
    }
    if (res.failed_count > 0) {
      parts.push(t("models.import.resultFailed", { count: res.failed_count }));
    }

    if (res.created_count > 0 || res.attached_count > 0) {
      toast.success(t("models.import.successTitle"), {
        description: parts.join(" · "),
      });
      emit("imported");
      emit("update:open", false);
    } else if (res.failed_count > 0) {
      toast.error(t("models.import.failedTitle"), {
        description: res.failed[0]?.reason || parts.join(" · "),
      });
    } else {
      toast.info(t("models.import.nothingChanged"), {
        description: parts.join(" · "),
      });
      emit("update:open", false);
    }
  } catch (e) {
    toast.error(t("models.import.failedTitle"), {
      description: getErrorMessage(e),
    });
  } finally {
    isImporting.value = false;
  }
}

function requestOpen(value: boolean) {
  if (!value && isImporting.value) return;
  emit("update:open", value);
}

function goToProviders() {
  emit("update:open", false);
  void router.push({ name: "providers" });
}
</script>

<template>
  <Dialog :open="open" @update:open="requestOpen">
    <DialogContent size="screen" layout="flush">
      <DialogHeader
        variant="band"
        :icon="Download"
        :title="t('models.import.title')"
        :description="t('models.import.description')"
      >
        <template #actions>
          <Button
            v-if="selectedProvider"
            variant="outline"
            size="sm"
            :disabled="isFetching || isImporting"
            @click="fetchUpstreamModels"
          >
            <RefreshCw class="h-3.5 w-3.5" :class="isFetching ? 'animate-spin' : ''" />
            {{ t("common.refresh") }}
          </Button>
        </template>
      </DialogHeader>

      <!-- Empty state when no providers are configured -->
      <div
        v-if="providers.length === 0"
        class="flex flex-1 flex-col items-center justify-center gap-3 px-6 py-12 text-center"
      >
        <p class="text-sm font-medium text-foreground">{{ t("models.noProvidersTitle") }}</p>
        <p class="max-w-md text-xs text-muted-foreground">{{ t("models.noProvidersHint") }}</p>
        <Button variant="outline" size="sm" @click="goToProviders">
          {{ t("models.configureProvider") }}
        </Button>
      </div>

      <template v-else>
        <!-- Controls band -->
        <div class="shrink-0 space-y-3 border-b border-border/60 bg-muted/10 px-4 py-3 sm:px-6">
          <!-- Primary row: provider selector + conflict strategy + prefix + strip toggle -->
          <div class="flex flex-wrap items-center gap-2.5">
            <div class="w-full sm:w-52">
              <Select v-model="selectedProvider" :disabled="isImporting">
                <SelectTrigger
                  class="h-9 w-full text-xs bg-background"
                  :aria-label="t('models.import.selectProvider')"
                >
                  <SelectValue :placeholder="t('placeholders.selectProvider')" />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem v-for="p in providers" :key="p.name" :value="p.name">
                    <span class="inline-flex items-center gap-2">
                      <BrandMark
                        :icon="providerIcon({ type: p.type, name: p.name, iconUrl: p.icon_url })"
                        :label="p.name"
                        size="xs"
                      />
                      <span class="truncate">{{ p.name }}</span>
                    </span>
                  </SelectItem>
                </SelectContent>
              </Select>
            </div>

            <SegmentedControl
              size="sm"
              :aria-label="t('models.import.conflictStrategy')"
              class="shrink-0"
            >
              <SegmentedControlItem
                :active="conflictStrategy === 'skip'"
                @click="conflictStrategy = 'skip'"
              >
                {{ t("models.import.conflictSkip") }}
              </SegmentedControlItem>
              <SegmentedControlItem
                :active="conflictStrategy === 'attach_provider'"
                @click="conflictStrategy = 'attach_provider'"
              >
                {{ t("models.import.conflictAttach") }}
              </SegmentedControlItem>
            </SegmentedControl>

            <div class="flex items-center gap-2">
              <Input
                v-model="namePrefix"
                :placeholder="t('models.import.prefixPlaceholder')"
                :aria-label="t('models.import.prefixLabel')"
                class="h-9 w-44 font-mono text-xs"
              />
            </div>

            <label
              class="inline-flex h-9 cursor-pointer select-none items-center gap-2 rounded-md border border-border/60 bg-muted/15 px-2.5 text-xs text-foreground hover:bg-muted/25"
            >
              <Switch v-model="stripOrgPrefix" />
              <span>{{ t("models.import.stripOrgPrefix") }}</span>
            </label>

            <Button
              :variant="showAdvancedOptions ? 'secondary' : 'ghost'"
              size="sm"
              class="h-9 gap-1.5 text-xs ml-auto"
              :class="
                showAdvancedOptions
                  ? 'text-foreground'
                  : 'text-muted-foreground hover:text-foreground'
              "
              :aria-expanded="showAdvancedOptions"
              @click="showAdvancedOptions = !showAdvancedOptions"
            >
              <SlidersHorizontal class="size-3.5" />
              {{ t("models.import.moreOptions") }}
              <ChevronDown
                class="size-3.5 transition-transform duration-150"
                :class="showAdvancedOptions ? 'rotate-180' : ''"
                aria-hidden="true"
              />
            </Button>
          </div>

          <!-- Optional advanced defaults row -->
          <div
            v-if="showAdvancedOptions"
            class="flight-card flex flex-wrap items-center gap-4 px-3 py-2.5 text-xs"
          >
            <div class="flex items-center gap-2">
              <Label for="import-priority" class="text-xs text-muted-foreground whitespace-nowrap">
                {{ t("models.priority") }}
              </Label>
              <NumberInput
                id="import-priority"
                v-model.number="defaultPriority"
                class="h-8 w-20 text-xs text-center"
                min="0"
              />
            </div>
            <div class="flex items-center gap-2">
              <Label for="import-weight" class="text-xs text-muted-foreground whitespace-nowrap">
                {{ t("models.weight") }}
              </Label>
              <NumberInput
                id="import-weight"
                v-model.number="defaultWeight"
                class="h-8 w-20 text-xs text-center"
                min="0"
                step="0.5"
              />
            </div>
            <label class="inline-flex cursor-pointer items-center gap-2 select-none">
              <Switch v-model="autoFillMetadata" />
              <span class="text-foreground">{{ t("models.import.autoFillMetadata") }}</span>
            </label>
          </div>

          <!-- Search + status filter + quick selection -->
          <div v-if="upstreamModels.length > 0" class="flex flex-wrap items-center gap-2">
            <div class="relative isolate min-w-[200px] flex-1">
              <Search
                class="pointer-events-none absolute left-3 top-1/2 z-10 size-3.5 -translate-y-1/2 text-muted-foreground"
              />
              <Input
                v-model="searchQuery"
                :placeholder="t('models.searchModels')"
                :aria-label="t('models.searchModels')"
                class="h-9 pl-8 text-xs border-border/50 bg-background/60 hover:bg-background/80 focus:bg-background"
              />
            </div>

            <div class="flex items-center gap-1">
              <button
                type="button"
                :class="[FILTER_CHIP_BASE, filterChipClass(statusFilter === 'all')]"
                :aria-pressed="statusFilter === 'all'"
                @click="statusFilter = 'all'"
              >
                {{ t("models.import.filterAll") }} (<span class="font-mono tabular-nums">{{
                  counts.total
                }}</span
                >)
              </button>
              <button
                type="button"
                :class="[FILTER_CHIP_BASE, filterChipClass(statusFilter === 'importable')]"
                :aria-pressed="statusFilter === 'importable'"
                @click="statusFilter = 'importable'"
              >
                {{ t("models.import.filterImportable") }} (<span class="font-mono tabular-nums">{{
                  counts.importableCount
                }}</span
                >)
              </button>
              <button
                type="button"
                :class="[FILTER_CHIP_BASE, filterChipClass(statusFilter === 'existing')]"
                :aria-pressed="statusFilter === 'existing'"
                @click="statusFilter = 'existing'"
              >
                {{ t("models.import.filterExisting") }} (<span class="font-mono tabular-nums">{{
                  counts.existingCount
                }}</span
                >)
              </button>
            </div>

            <div class="flex items-center gap-1.5 sm:ml-auto">
              <Button
                variant="outline"
                size="sm"
                class="h-8 text-xs"
                :disabled="counts.newCount === 0"
                @click="selectAllNewOnly"
              >
                <CheckSquare class="size-3.5" />
                {{ t("models.import.selectAllNew") }}
              </Button>
              <Button
                v-if="selectedIds.size > 0"
                variant="ghost"
                size="sm"
                class="h-8 text-xs text-muted-foreground"
                @click="clearSelection"
              >
                {{ t("models.batch.clearSelection") }}
              </Button>
            </div>
          </div>
        </div>

        <!-- Scrollable preview list -->
        <div class="flex min-h-0 flex-1 flex-col overflow-hidden">
          <div
            v-if="isFetching && upstreamModels.length === 0"
            class="flex flex-1 flex-col items-center justify-center gap-2 py-12 text-muted-foreground"
          >
            <Loader2 class="size-5 animate-spin" />
            <span class="text-sm">{{ t("models.loadingModels") }}</span>
          </div>

          <div
            v-else-if="fetchError"
            class="flex flex-1 flex-col items-center justify-center gap-3 px-6 py-12 text-center"
          >
            <AlertCircle class="size-6 text-status-error" />
            <p class="max-w-md text-sm text-foreground">{{ fetchError }}</p>
            <Button variant="outline" size="sm" @click="fetchUpstreamModels">
              <RefreshCw class="size-3.5" />
              {{ t("common.retry") }}
            </Button>
          </div>

          <div
            v-else-if="hasFetched && upstreamModels.length === 0"
            class="flex flex-1 items-center justify-center py-12 text-sm text-muted-foreground"
          >
            {{ t("models.noModelsAvailable") }}
          </div>

          <div v-else class="min-h-0 flex-1 overflow-auto">
            <Table class="table-modern" container-class="border-0 bg-transparent rounded-none">
              <TableHeader class="config-thead bg-card">
                <TableRow class="bg-transparent hover:bg-transparent">
                  <TableHead class="w-10">
                    <Checkbox
                      :model-value="headerCheckboxState"
                      :disabled="selectableFilteredRows.length === 0"
                      :aria-label="t('models.batch.selectAll')"
                      @update:model-value="toggleAllVisible"
                    />
                  </TableHead>
                  <TableHead>{{ t("models.import.colModel") }}</TableHead>
                  <TableHead class="w-32">{{ t("models.import.colStatus") }}</TableHead>
                  <TableHead class="hidden w-24 text-right sm:table-cell">
                    {{ t("models.contextShort") }}
                  </TableHead>
                  <TableHead class="hidden w-36 text-right md:table-cell">
                    {{ t("models.import.colPricing") }}
                  </TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                <TableRow
                  v-for="row in filteredRows"
                  :key="row.upstream.id"
                  :class="[
                    row.selectable ? 'cursor-pointer' : 'opacity-55',
                    row.selectable && selectedIds.has(row.upstream.id)
                      ? 'bg-primary/[0.06] hover:bg-primary/[0.09]'
                      : '',
                  ]"
                  @click="toggleRow(row)"
                >
                  <TableCell @click.stop>
                    <Checkbox
                      :model-value="row.selectable && selectedIds.has(row.upstream.id)"
                      :disabled="!row.selectable"
                      :aria-label="row.targetName"
                      @update:model-value="toggleRow(row)"
                    />
                  </TableCell>
                  <TableCell>
                    <div class="flex items-center gap-2.5 min-w-0">
                      <BrandMark
                        :icon="modelIcon({ name: row.upstream.id, provider: selectedProvider })"
                        :label="row.targetName"
                        size="sm"
                      />
                      <div class="min-w-0 flex-1">
                        <div class="flex flex-wrap items-center gap-1.5">
                          <span class="font-mono text-[13px] font-medium text-foreground truncate">
                            {{ row.targetName }}
                          </span>
                          <span
                            v-if="row.targetName !== row.upstream.id"
                            class="inline-flex items-center gap-1 font-mono text-[11px] text-muted-foreground truncate"
                          >
                            <ArrowRight class="size-3 shrink-0" />
                            {{ row.upstream.id }}
                          </span>
                        </div>
                        <p
                          v-if="row.upstream.description || row.upstream.owned_by"
                          class="mt-0.5 truncate text-xs text-muted-foreground max-w-xl"
                        >
                          <span v-if="row.upstream.owned_by" class="font-mono text-[11px]">
                            {{ row.upstream.owned_by }}
                          </span>
                          <span
                            v-if="row.upstream.owned_by && row.upstream.description"
                            class="mx-1.5 text-border"
                          >
                            ·
                          </span>
                          <span v-if="row.upstream.description">{{
                            row.upstream.description
                          }}</span>
                        </p>
                      </div>
                    </div>
                  </TableCell>
                  <TableCell>
                    <div class="flex flex-wrap items-center gap-1">
                      <Badge
                        v-if="row.nameTooLong"
                        variant="outline"
                        class="rounded-full border-status-error/30 bg-status-error/15 text-status-error text-[11px]"
                      >
                        {{ t("models.import.statusTooLong") }}
                      </Badge>
                      <Badge
                        v-else-if="activeSelectionSummary.duplicateUpstreamIds.has(row.upstream.id)"
                        variant="outline"
                        class="rounded-full border-status-warning/30 bg-status-warning/15 text-status-warning text-[11px]"
                      >
                        {{ t("models.import.statusDuplicate") }}
                      </Badge>
                      <Badge
                        v-else-if="row.status === 'new'"
                        variant="outline"
                        class="rounded-full border-status-success/30 bg-status-success/15 text-status-success text-[11px]"
                      >
                        {{ t("models.import.statusNew") }}
                      </Badge>
                      <Badge
                        v-else-if="row.status === 'attach'"
                        variant="outline"
                        class="rounded-full border-action-blue/30 bg-action-blue/15 text-action-blue text-[11px]"
                      >
                        {{ t("models.import.statusAttach") }}
                      </Badge>
                      <Badge
                        v-else-if="row.status === 'mapped'"
                        variant="outline"
                        class="rounded-full border-border bg-muted/50 text-muted-foreground text-[11px]"
                      >
                        {{ t("models.import.statusMapped") }}
                      </Badge>
                      <Badge
                        v-else
                        variant="outline"
                        class="rounded-full border-border bg-muted/50 text-muted-foreground text-[11px]"
                      >
                        {{ t("models.import.statusExists") }}
                      </Badge>
                    </div>
                  </TableCell>
                  <TableCell class="hidden text-right font-mono text-xs tabular-nums sm:table-cell">
                    {{
                      row.upstream.context_length
                        ? formatContextLength(row.upstream.context_length)
                        : "—"
                    }}
                  </TableCell>
                  <TableCell
                    class="hidden text-right font-mono text-xs tabular-nums text-muted-foreground md:table-cell"
                  >
                    {{ formatPriceHint(row.upstream) ?? "—" }}
                  </TableCell>
                </TableRow>
                <TableRow v-if="filteredRows.length === 0">
                  <TableCell :colspan="5" class="py-10 text-center text-sm text-muted-foreground">
                    {{ t("models.noModelsFound") }}
                  </TableCell>
                </TableRow>
              </TableBody>
            </Table>
          </div>
        </div>
      </template>

      <DialogFooter variant="bar">
        <div class="flex w-full flex-wrap items-center justify-between gap-3">
          <div class="min-w-0 flex-1 space-y-0.5">
            <p class="text-sm tabular-nums">
              <template v-if="activeSelectionSummary.total > 0">
                {{
                  t("models.import.selectionSummary", {
                    total: activeSelectionSummary.total,
                    newCount: activeSelectionSummary.newSelected,
                    attachCount: activeSelectionSummary.attachSelected,
                  })
                }}
              </template>
              <template v-else>
                {{ t("models.import.selectionNone") }}
              </template>
            </p>
            <p
              v-if="activeSelectionSummary.duplicateTargets > 0"
              class="text-xs text-status-warning"
            >
              {{
                t("models.import.duplicateTargetWarning", {
                  count: activeSelectionSummary.duplicateTargets,
                })
              }}
            </p>
          </div>
          <div class="flex items-center gap-2">
            <Button variant="outline" :disabled="isImporting" @click="requestOpen(false)">
              {{ t("common.cancel") }}
            </Button>
            <Button
              :disabled="isImporting || activeSelectionSummary.total === 0 || !selectedProvider"
              @click="runImport"
            >
              <Loader2 v-if="isImporting" class="size-4 animate-spin" />
              <Download v-else class="size-4" />
              {{
                isImporting
                  ? t("models.import.importing")
                  : t("models.import.confirmImport", { count: activeSelectionSummary.total })
              }}
            </Button>
          </div>
        </div>
      </DialogFooter>
    </DialogContent>
  </Dialog>
</template>
