<script setup lang="ts">
import {
  Box,
  Check,
  ChevronDown,
  ChevronRight,
  Download,
  Edit,
  FoldVertical,
  MoreHorizontal,
  Plus,
  RefreshCw,
  SlidersHorizontal,
  Trash2,
  UnfoldVertical,
  X,
} from "@lucide/vue";
import { computed, onMounted, ref, watch } from "vue";
import { useI18n } from "vue-i18n";
import { useRoute, useRouter } from "vue-router";
import { toast } from "vue-sonner";
import ConfirmDialog from "@/components/common/ConfirmDialog.vue";
import BrandMark from "@/components/common/BrandMark.vue";
import EmptyState from "@/components/common/EmptyState.vue";
import EmptyFilterResults from "@/components/common/EmptyFilterResults.vue";
import FilterBar from "@/components/common/FilterBar.vue";
import TableSkeleton from "@/components/common/TableSkeleton.vue";
import EmptyTableRow from "@/components/common/EmptyTableRow.vue";
import PageHeader from "@/components/common/PageHeader.vue";
import SortableHead from "@/components/common/SortableHead.vue";
import ViewToggle from "@/components/common/ViewToggle.vue";
import {
  ModelGroupHeader,
  ModelListItem,
  ModelListHead,
  ModelIcon,
  ModelPricingCell,
  ModelStatusChip,
  ModelProviderList,
  ModelContextCell,
  ModelTierChip,
} from "@/components/models";
import { FILTER_CHIP_BASE, filterChipClass } from "@/components/models/chipStyles";
import type { ModelListColumn } from "@/components/models/ModelListHead.vue";
import ModelFormSheet from "@/components/models/ModelFormSheet.vue";
import ModelProviderEditSheet from "@/components/models/ModelProviderEditSheet.vue";
import ModelsBatchEditDialog from "@/components/models/ModelsBatchEditDialog.vue";
import ModelsImportDialog from "@/components/models/ModelsImportDialog.vue";
import ModelsSyncDialog from "@/components/models/ModelsSyncDialog.vue";
import { CAPABILITY_META, CAPABILITY_ORDER } from "@/components/plaza/capabilities";
import CapabilityIcons from "@/components/plaza/CapabilityIcons.vue";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { useErrorHandler } from "@/composables/useErrorHandler";
import { useModelForm, type ModelFieldErrors } from "@/composables/useModelForm";
import { useModelGroups, type ModelGroup } from "@/composables/useModelGroups";
import { useModelSelection } from "@/composables/useModelSelection";
import { useModelTable } from "@/composables/useModelTable";
import { useViewMode } from "@/composables/useViewMode";
import { smartRoutingApi } from "@/services/api/config";
import { useModelStore } from "@/stores/models";
import { useProviderStore } from "@/stores/providers";
import { STORAGE_KEYS } from "@/constants/storageKeys";

import { providerIcon } from "@/utils/icons";

import type { ModelRead, ModelRoutingProfileRead } from "@/types/schemas";

// Rendered inside views/ModelsView.vue (the role dispatcher), which owns the
// "ModelsView" name that App.vue's KeepAlive include list matches on.
defineOptions({ name: "ModelsAdminView" });

const { t } = useI18n();
const router = useRouter();
const route = useRoute();
const { handleSaveError, handleDeleteError } = useErrorHandler();
const modelStore = useModelStore();
const providerStore = useProviderStore();

const showCreateDialog = ref(false);
const showSyncDialog = ref(false);
const showImportDialog = ref(false);
const showBatchEditDialog = ref(false);
const showBatchDeleteDialog = ref(false);
const isBatchDeleting = ref(false);
const showDeleteDialog = ref(false);
const deletingModelName = ref("");
const isDeleting = ref(false);
const isEditing = ref(false);
const editingModelName = ref("");
const isSaving = ref(false);
const viewMode = useViewMode(STORAGE_KEYS.MODELS_VIEW_MODE);
const skipStagger = ref(false);

const models = computed(() => modelStore.models);
const providers = computed(() => providerStore.providers);
// The provider list starts empty while its first fetch is in flight; the
// "no providers" callout must not flash for an instance that has them. A
// finished (even failed) load counts as ready, so a fetch failure is not a
// silently dead Add mapping button.
const providersReady = computed(() => providerStore.ready || !providerStore.loading);
const isLoading = computed(() => modelStore.loading && !modelStore.ready);

const {
  searchQuery,
  sortField,
  sortDir,
  onSort,
  selectedProviderFilter,
  availableProviders,
  filteredAndSortedModels,
  clearFilters,
  handleProviderFilter,
} = useModelTable(models);

const {
  groupMode,
  isGrouped,
  groups,
  isGroupCollapsed,
  toggleGroup,
  expandAllGroups,
  collapseAllGroups,
  allGroupsCollapsed,
} = useModelGroups({
  models: filteredAndSortedModels,
  providers,
  selectedProviderFilter,
  searchQuery,
});

// Keep entrance stagger to first load; switching group or view mode stays instant.
watch([groupMode, viewMode], () => {
  skipStagger.value = true;
});

const {
  selectedList,
  selectedCount,
  hasSelection,
  isSelected,
  toggleOne,
  selectionStateFor,
  selectedCountIn,
  toggleMany,
  selectAll,
  clearSelection,
} = useModelSelection(models);

interface RenderGroupSection {
  key: string;
  renderHeader: boolean;
  group?: ModelGroup;
  models: ModelRead[];
}

const renderSections = computed<RenderGroupSection[]>(() => {
  if (!isGrouped.value) {
    return [
      {
        key: "__flat__",
        renderHeader: false,
        models: filteredAndSortedModels.value,
      },
    ];
  }
  return groups.value.map((group) => ({
    key: group.key,
    renderHeader: true,
    group,
    models: group.models,
  }));
});

/** Ordered list of visible model names for Shift+Click range selection. */
const visibleOrderedNames = computed(() => {
  if (!isGrouped.value) return filteredAndSortedModels.value.map((m) => m.name);
  const ordered: string[] = [];
  for (const g of groups.value) {
    if (isGroupCollapsed(g.key)) continue;
    for (const m of g.models) ordered.push(m.name);
  }
  return ordered;
});

const visibleUniqueNames = computed(() =>
  Array.from(new Set(filteredAndSortedModels.value.map((m) => m.name)))
);

const visibleSelectionState = computed(() => selectionStateFor(visibleUniqueNames.value));
const selectedInVisibleCount = computed(() => selectedCountIn(visibleUniqueNames.value));

const selectedModelObjects = computed(() => {
  const nameSet = new Set(selectedList.value);
  return models.value.filter((m) => nameSet.has(m.name));
});

const batchDeletePreview = computed(() => {
  const names = selectedList.value;
  if (names.length <= 3) return names.join(", ");
  return `${names.slice(0, 3).join(", ")} (+${names.length - 3})`;
});

const pendingTableShift = ref(false);

function handleRowToggleSelect(name: string, shiftKey = false) {
  toggleOne(name, visibleOrderedNames.value, shiftKey);
}

function handleTableCheckboxChange(name: string) {
  const shift = pendingTableShift.value;
  pendingTableShift.value = false;
  handleRowToggleSelect(name, shift);
}

function groupDisplayLabel(group: ModelGroup): string {
  return group.fallbackLabelKey ? t(group.fallbackLabelKey) : group.label;
}

function groupModelNames(group: ModelGroup): string[] {
  return group.models.map((m) => m.name);
}

function toggleExpandCollapseAll() {
  if (allGroupsCollapsed.value) expandAllGroups();
  else collapseAllGroups();
}

const confirmBatchDelete = async () => {
  const names = [...selectedList.value];
  if (names.length === 0) return;
  isBatchDeleting.value = true;
  try {
    const res = await modelStore.batchDeleteModels(names);
    showBatchDeleteDialog.value = false;
    clearSelection();
    toast.success(t("common.success"), {
      description: t("models.batch.deleteSuccess", { count: res.deleted_count }),
    });
  } catch (e) {
    handleDeleteError(e);
  } finally {
    isBatchDeleting.value = false;
  }
};

const modelForm = useModelForm();
const {
  form: newModel,
  parameterOverrides,
  showProviderEditDialog,
  editingProviderIndex,
  editingProviderData,
  saveProviderEdit,
  openForCreate,
  openForEdit,
  validate,
  buildPayload,
} = modelForm;

const routingProfiles = ref<Record<string, ModelRoutingProfileRead>>({});

async function fetchRoutingProfiles() {
  try {
    const status = await smartRoutingApi.getStatus();
    routingProfiles.value = status.profiles ?? {};
  } catch {
    // Non-blocking: list and editor work without derived profiles.
  }
}

const editingRoutingProfile = computed(() =>
  isEditing.value && editingModelName.value
    ? (routingProfiles.value[editingModelName.value] ?? null)
    : null
);

function tableTierTooltip(model: ModelRead): string {
  const profile = routingProfiles.value[model.name];
  if (!profile) return t("models.autoEligible");
  const sourceLabel =
    profile.quality_tier_source === "manual"
      ? t("models.routingSourceManual")
      : profile.quality_tier_source === "benchmark"
        ? t("models.routingSourceBenchmark")
        : t("models.routingSourcePrice");
  if (profile.synced_overall_prior != null) {
    return `${t("models.autoEligible")} · ${sourceLabel} (${profile.synced_overall_prior.toFixed(2)})`;
  }
  return `${t("models.autoEligible")} · ${sourceLabel}`;
}

// Provider rows link here with ?provider=<name>; mirror it into the quick filter
// so the landing list is already scoped to that provider.
function applyProviderFromQuery() {
  const provider = route.query.provider;
  if (typeof provider === "string" && provider) selectedProviderFilter.value = provider;
}

watch(() => route.query.provider, applyProviderFromQuery);

onMounted(() => {
  applyProviderFromQuery();
  modelStore.fetchModels();
  providerStore.fetchProviders();
  void fetchRoutingProfiles();
});

/**
 * Unsaved-edit guard for the model sheet. That sheet carries pricing tiers,
 * service tiers, per-provider cost overrides, parameter overrides and the
 * capability switches, so Cancel — or Escape, or a click on the overlay —
 * could throw away a dozen edits with nothing said. The snapshot is taken when
 * the sheet opens and compared on every close attempt.
 */
const formSnapshot = ref<string | null>(null);
const showDiscardConfirm = ref(false);

const serializeDraft = () =>
  JSON.stringify({ model: newModel.value, overrides: parameterOverrides.value });

const isFormDirty = computed(
  () => formSnapshot.value !== null && serializeDraft() !== formSnapshot.value
);

const seedDraftSnapshot = () => {
  formSnapshot.value = serializeDraft();
};

const requestCloseSheet = () => {
  if (isFormDirty.value) {
    showDiscardConfirm.value = true;
    return;
  }
  formSnapshot.value = null;
  showCreateDialog.value = false;
};

const discardAndClose = () => {
  showDiscardConfirm.value = false;
  formSnapshot.value = null;
  showCreateDialog.value = false;
};

/** Sheet visibility with the closing direction routed through the guard. */
const sheetOpen = computed({
  get: () => showCreateDialog.value,
  set: (value: boolean) => {
    if (value) showCreateDialog.value = true;
    else requestCloseSheet();
  },
});

const hasRoutingInfo = (model: ModelRead): boolean => Boolean(model.auto_eligible);

// Fixed display order so capability icons don't shuffle between rows.
const sortedCapabilities = (model: ModelRead) =>
  CAPABILITY_ORDER.filter((cap) => model.capabilities?.includes(cap));

// Text equivalent for the icon-only capability rail and the routing status dot.
const capabilitySummary = (model: ModelRead): string =>
  t("models.capabilitiesSummary", {
    list: sortedCapabilities(model)
      .map((cap) => t(CAPABILITY_META[cap].labelKey))
      .join(", "),
  });

/**
 * List-mode column header: same grammar as the table's SortableHeads, so both
 * view modes sort and scan identically. The name cell is indented by the row
 * icon's footprint (pl-11 = 32px icon + 12px gap); the tail spacer matches the
 * rows' two-icon actions cluster.
 */
const listColumns = computed<ModelListColumn[]>(() => [
  {
    label: t("models.name"),
    cellClass: "flex min-w-0 flex-1 pl-11",
    sortKey: "name",
  },
  {
    label: t("models.contextShort"),
    cellClass: "model-col-ctx hidden justify-end lg:flex",
    sortKey: "context_length",
  },
  {
    label: t("models.inputShort"),
    cellClass: "model-col-price hidden justify-end sm:flex",
    sortKey: "input_cost",
  },
  {
    label: t("models.outputShort"),
    cellClass: "model-col-price hidden justify-end sm:flex",
    sortKey: "output_cost",
  },
  {
    label: t("models.cachedShort"),
    cellClass: "model-col-price hidden justify-end lg:flex",
    sortKey: "cached_read",
  },
]);

const modelValidationErrors = ref<ModelFieldErrors>({});

const openCreateDialog = () => {
  isEditing.value = false;
  editingModelName.value = "";
  modelValidationErrors.value = {};
  openForCreate();
  seedDraftSnapshot();
  showCreateDialog.value = true;
};

/**
 * Leave the create sheet for the provider page. The sheet has nothing valid to
 * save yet (every model needs a provider mapping), so the unsaved-edit guard
 * does not apply: jumping here is the fix for the empty mapping selector.
 */
const goToProviders = () => {
  formSnapshot.value = null;
  showCreateDialog.value = false;
  void router.push({ name: "providers" });
};

const openEditDialog = (model: ModelRead) => {
  isEditing.value = true;
  editingModelName.value = model.name;
  modelValidationErrors.value = {};
  openForEdit(model);
  seedDraftSnapshot();
  showCreateDialog.value = true;
};

const saveModel = async () => {
  const errors = validate();
  if (Object.keys(errors).length > 0) {
    // ModelFormSheet switches to the first error's tab and marks fields inline;
    // a toast here would be the only feedback on the wrong tab and vanish.
    modelValidationErrors.value = errors;
    return;
  }
  modelValidationErrors.value = {};

  isSaving.value = true;
  try {
    const payload = buildPayload();
    if (isEditing.value) {
      await modelStore.updateModel(editingModelName.value, payload);
    } else {
      await modelStore.createModel(payload);
    }

    showCreateDialog.value = false;
    formSnapshot.value = null;
    void fetchRoutingProfiles();
    toast.success(t("common.success"), {
      description: isEditing.value ? t("models.updateSuccess") : t("models.createSuccess"),
    });
  } catch (e) {
    handleSaveError(e);
  } finally {
    isSaving.value = false;
  }
};

const openDeleteDialog = (name: string) => {
  deletingModelName.value = name;
  showDeleteDialog.value = true;
};

const confirmDelete = async () => {
  const name = deletingModelName.value;
  // The dialog stays up for the round trip: closing it first left a confirm
  // button that still looked armed while the delete was in flight.
  isDeleting.value = true;
  try {
    await modelStore.deleteModel(name);
    showDeleteDialog.value = false;
    toast.success(t("common.success"), {
      description: t("models.deleteSuccess"),
    });
  } catch (e) {
    handleDeleteError(e);
  } finally {
    isDeleting.value = false;
  }
};
</script>

<template>
  <AppLayout layoutMode="full">
    <template #header>
      <header class="config-header-bar py-4">
        <PageHeader :title="t('models.title')" :description="t('models.description')" :icon="Box">
          <!-- An empty model list shows its only Add action in the empty state;
               the header keeps the working-set actions once rows exist. -->
          <template v-if="models.length > 0 || isLoading" #actions>
            <!-- Desktop/tablet: show secondary working-set actions inline -->
            <span
              class="hidden sm:inline-flex"
              :title="providers.length === 0 ? t('models.noProvidersTitle') : undefined"
              :class="providers.length === 0 ? 'cursor-not-allowed' : ''"
            >
              <Button
                variant="outline"
                size="sm"
                :disabled="providers.length === 0 && !isLoading"
                :class="{ 'pointer-events-none': providers.length === 0 && !isLoading }"
                @click="showImportDialog = true"
              >
                <Download class="w-4 h-4" />
                {{ t("models.import.trigger") }}
              </Button>
            </span>
            <span
              class="hidden sm:inline-flex"
              :title="models.length === 0 ? t('models.sync.noModelsTitle') : undefined"
              :class="models.length === 0 ? 'cursor-not-allowed' : ''"
            >
              <Button
                variant="outline"
                size="sm"
                :disabled="models.length === 0 && !isLoading"
                :class="{ 'pointer-events-none': models.length === 0 && !isLoading }"
                @click="showSyncDialog = true"
              >
                <RefreshCw class="w-4 h-4" />
                {{ t("models.sync.trigger") }}
              </Button>
            </span>

            <!-- Mobile: fold secondary actions into a compact menu so the header stays one row -->
            <DropdownMenu>
              <DropdownMenuTrigger as-child>
                <Button
                  variant="outline"
                  size="icon"
                  class="h-9 w-9 sm:hidden"
                  :aria-label="t('common.actions')"
                >
                  <MoreHorizontal class="size-4" />
                </Button>
              </DropdownMenuTrigger>
              <DropdownMenuContent align="end">
                <DropdownMenuItem
                  :disabled="providers.length === 0 && !isLoading"
                  @select="showImportDialog = true"
                >
                  <Download class="size-4" />
                  {{ t("models.import.trigger") }}
                </DropdownMenuItem>
                <DropdownMenuItem
                  :disabled="models.length === 0 && !isLoading"
                  @select="showSyncDialog = true"
                >
                  <RefreshCw class="size-4" />
                  {{ t("models.sync.trigger") }}
                </DropdownMenuItem>
              </DropdownMenuContent>
            </DropdownMenu>

            <Button size="sm" @click="openCreateDialog">
              <Plus class="w-4 h-4" />
              {{ t("models.addModel") }}
            </Button>
          </template>
        </PageHeader>
      </header>
    </template>

    <!-- Toolbar band (flush). One band holds the filter row and the provider
         quick-filter chips: a second stacked band costs another hairline plus
         its own padding for a single row of controls and splits one filter
         reading order into two. -->
    <div v-if="models.length > 0 || isLoading" class="config-toolbar py-3">
      <FilterBar
        v-model:search-query="searchQuery"
        :search-placeholder="t('common.searchPlaceholder')"
        :result-count="filteredAndSortedModels.length"
        :total-count="models.length"
        @clear-filters="clearFilters"
      >
        <div class="flex w-full items-center gap-2 sm:w-auto">
          <SegmentedControl
            :aria-label="t('models.groups.groupBy')"
            size="toolbar"
            class="flex-1 sm:flex-initial"
          >
            <SegmentedControlItem
              :active="groupMode === 'provider'"
              class="flex-1 sm:flex-initial"
              @click="groupMode = 'provider'"
            >
              {{ t("models.groups.byProvider") }}
            </SegmentedControlItem>
            <SegmentedControlItem
              :active="groupMode === 'brand'"
              class="flex-1 sm:flex-initial"
              @click="groupMode = 'brand'"
            >
              {{ t("models.groups.byBrand") }}
            </SegmentedControlItem>
            <SegmentedControlItem
              :active="groupMode === 'none'"
              class="flex-1 sm:flex-initial"
              @click="groupMode = 'none'"
            >
              {{ t("models.groups.flat") }}
            </SegmentedControlItem>
          </SegmentedControl>

          <Tooltip v-if="isGrouped && groups.length > 0">
            <TooltipTrigger as-child>
              <Button
                variant="outline"
                size="icon"
                class="h-10 w-10 shrink-0"
                :aria-label="
                  allGroupsCollapsed ? t('models.groups.expandAll') : t('models.groups.collapseAll')
                "
                @click="toggleExpandCollapseAll"
              >
                <UnfoldVertical v-if="allGroupsCollapsed" class="size-4" />
                <FoldVertical v-else class="size-4" />
              </Button>
            </TooltipTrigger>
            <TooltipContent>
              {{
                allGroupsCollapsed ? t("models.groups.expandAll") : t("models.groups.collapseAll")
              }}
            </TooltipContent>
          </Tooltip>

          <ViewToggle v-model="viewMode" />
        </div>
      </FilterBar>

      <!-- Provider quick-filter chips: the mark and mono name keep a provider
           row scannable without spending a column on a logo. -->
      <div
        v-if="availableProviders.length > 0"
        class="mt-3 flex flex-nowrap items-center gap-2 overflow-x-auto scrollbar-none sm:flex-wrap"
      >
        <span
          class="mr-1 text-[11px] font-medium uppercase tracking-[0.05em] text-muted-foreground shrink-0"
          >{{ t("models.filterByProvider") }}</span
        >
        <button
          type="button"
          :class="[FILTER_CHIP_BASE, filterChipClass(selectedProviderFilter === '')]"
          :aria-pressed="selectedProviderFilter === ''"
          @click="selectedProviderFilter = ''"
        >
          {{ t("models.allProviders") }}
        </button>
        <button
          v-for="provider in availableProviders"
          :key="provider"
          type="button"
          :class="[FILTER_CHIP_BASE, filterChipClass(selectedProviderFilter === provider)]"
          :aria-pressed="selectedProviderFilter === provider"
          @click="handleProviderFilter(provider)"
        >
          <BrandMark :icon="providerIcon({ name: provider })" :label="provider" size="xs" />
          <span class="font-mono">{{ provider }}</span>
        </button>
      </div>
    </div>

    <!-- Batch action bar (flush tonal step; appears only while models are selected) -->
    <div
      v-if="hasSelection"
      class="flex flex-none flex-wrap items-center justify-between gap-2 border-b border-border/60 bg-muted/40 px-4 py-2 sm:px-6"
      role="region"
      :aria-label="t('models.batch.barLabel')"
    >
      <div class="flex flex-wrap items-center gap-2">
        <span class="font-mono text-xs font-medium text-foreground tabular-nums">
          {{ t("models.batch.selectedCount", { count: selectedCount }) }}
        </span>
        <Button
          v-if="visibleUniqueNames.length > selectedInVisibleCount"
          variant="ghost"
          size="sm"
          class="h-7 px-2 text-xs text-muted-foreground hover:text-foreground"
          @click="selectAll(visibleUniqueNames)"
        >
          {{ t("models.batch.selectAllFiltered", { count: visibleUniqueNames.length }) }}
        </Button>
        <Button
          variant="ghost"
          size="sm"
          class="h-7 px-2 text-xs text-muted-foreground hover:text-foreground"
          @click="clearSelection"
        >
          <X class="size-3.5" />
          {{ t("models.batch.clearSelection") }}
        </Button>
      </div>
      <div class="flex items-center gap-2">
        <Button
          variant="outline"
          size="sm"
          class="h-8 gap-1.5 text-xs"
          @click="showBatchEditDialog = true"
        >
          <SlidersHorizontal class="size-3.5" />
          {{ t("models.batch.editSelected") }}
        </Button>
        <Button
          variant="destructive"
          size="sm"
          class="h-8 gap-1.5 text-xs"
          @click="showBatchDeleteDialog = true"
        >
          <Trash2 class="size-3.5" />
          {{ t("models.batch.deleteSelected") }}
        </Button>
      </div>
    </div>

    <!-- Content area -->
    <div class="config-content">
      <div v-if="isLoading && models.length === 0" class="h-full animate-fade-in">
        <TableSkeleton />
      </div>
      <div
        v-else-if="models.length === 0"
        class="h-full flex items-center justify-center animate-fade-in px-6"
      >
        <EmptyState :text="t('models.noModels')" :aria-label="t('models.noModels')">
          <div class="mt-4 flex flex-wrap items-center justify-center gap-3">
            <Button v-if="providers.length > 0" variant="outline" @click="showImportDialog = true">
              <Download class="w-4 h-4" />
              {{ t("models.import.trigger") }}
            </Button>
            <Button size="sm" @click="openCreateDialog">
              <Plus class="w-4 h-4" />
              {{ t("models.addModel") }}
            </Button>
          </div>
        </EmptyState>
      </div>
      <template v-else>
        <!-- Table view (default) -->
        <Table
          v-if="viewMode === 'table'"
          class="table-modern table-sticky-actions"
          container-class="h-full border-0 bg-transparent rounded-none overflow-x-auto @container"
        >
          <TableHeader class="config-thead">
            <TableRow class="bg-transparent hover:bg-transparent hover:border-l-transparent">
              <TableHead class="w-10">
                <Checkbox
                  :model-value="visibleSelectionState"
                  :disabled="visibleUniqueNames.length === 0"
                  :aria-label="t('models.batch.selectAll')"
                  @update:model-value="toggleMany(visibleUniqueNames)"
                />
              </TableHead>
              <SortableHead
                :label="t('models.name')"
                sort-key="name"
                :active-field="sortField"
                :active-dir="sortDir"
                @sort="onSort"
              />
              <TableHead>{{ t("models.providers") }}</TableHead>
              <SortableHead
                :label="t('models.contextShort')"
                sort-key="context_length"
                align="right"
                :active-field="sortField"
                :active-dir="sortDir"
                @sort="onSort"
              />
              <SortableHead
                :label="t('models.inputCostShort')"
                sort-key="input_cost"
                align="right"
                :active-field="sortField"
                :active-dir="sortDir"
                @sort="onSort"
              />
              <SortableHead
                :label="t('models.outputCostShort')"
                sort-key="output_cost"
                align="right"
                :active-field="sortField"
                :active-dir="sortDir"
                @sort="onSort"
              />
              <SortableHead
                :label="t('models.cachedReadCostShort')"
                sort-key="cached_read"
                align="right"
                :active-field="sortField"
                :active-dir="sortDir"
                class="hidden @min-[1100px]:table-cell"
                @sort="onSort"
              />
              <TableHead class="w-24 text-right">{{ t("common.actions") }}</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody :class="skipStagger ? '' : 'row-stagger'">
            <template v-for="section in renderSections" :key="section.key">
              <!-- Collapsible group header row -->
              <TableRow
                v-if="section.renderHeader && section.group"
                data-group-header
                class="bg-muted/30 hover:bg-muted/45"
              >
                <TableCell class="w-10 py-2" @click.stop>
                  <Checkbox
                    :model-value="selectionStateFor(groupModelNames(section.group))"
                    :aria-label="
                      t('models.groups.selectGroup', { group: groupDisplayLabel(section.group) })
                    "
                    @update:model-value="toggleMany(groupModelNames(section.group))"
                  />
                </TableCell>
                <TableCell :colspan="7" class="p-0">
                  <button
                    type="button"
                    class="flex w-full items-center gap-2 px-4 py-2 text-left focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-inset focus-visible:ring-ring/50"
                    :aria-expanded="!isGroupCollapsed(section.group.key)"
                    @click="toggleGroup(section.group.key)"
                  >
                    <ChevronRight
                      v-if="isGroupCollapsed(section.group.key)"
                      class="size-4 shrink-0 text-muted-foreground"
                      aria-hidden="true"
                    />
                    <ChevronDown
                      v-else
                      class="size-4 shrink-0 text-muted-foreground"
                      aria-hidden="true"
                    />
                    <BrandMark
                      v-if="section.group.icon"
                      :icon="section.group.icon"
                      :label="groupDisplayLabel(section.group)"
                      size="xs"
                    />
                    <span class="text-xs font-semibold text-foreground">
                      {{ groupDisplayLabel(section.group) }}
                    </span>
                    <span
                      class="rounded-full bg-muted px-2 py-0.5 font-mono text-[11px] font-medium text-muted-foreground tabular-nums"
                    >
                      <template v-if="selectedCountIn(groupModelNames(section.group)) > 0">
                        {{ selectedCountIn(groupModelNames(section.group)) }} /
                        {{ section.group.models.length }}
                      </template>
                      <template v-else>{{ section.group.models.length }}</template>
                    </span>
                  </button>
                </TableCell>
              </TableRow>

              <template v-if="!section.group || !isGroupCollapsed(section.group.key)">
                <TableRow
                  v-for="model in section.models"
                  :key="`${section.key}:${model.id}`"
                  class="group"
                  :class="isSelected(model.name) ? 'bg-primary/[0.06] hover:bg-primary/[0.09]' : ''"
                >
                  <TableCell
                    class="w-10"
                    @pointerdown="pendingTableShift = $event.shiftKey"
                    @click.stop
                  >
                    <Checkbox
                      :model-value="isSelected(model.name)"
                      :aria-label="t('models.batch.selectModel', { name: model.name })"
                      @update:model-value="handleTableCheckboxChange(model.name)"
                    />
                  </TableCell>
                  <!-- Name: icon + name + status + capabilities + routing -->
                  <TableCell class="font-medium">
                    <div class="flex items-center gap-2.5 min-w-0">
                      <ModelIcon
                        :name="model.name"
                        :provider="model.providers?.[0]?.provider_name"
                        :icon-url="model.icon_url"
                        size="sm"
                      />
                      <Tooltip>
                        <TooltipTrigger as-child>
                          <span class="truncate font-mono text-[13px]">{{ model.name }}</span>
                        </TooltipTrigger>
                        <TooltipContent>{{ model.name }}</TooltipContent>
                      </Tooltip>
                      <ModelStatusChip v-if="model.status" :status="model.status" />
                      <CapabilityIcons
                        :capabilities="sortedCapabilities(model)"
                        aria-hidden="true"
                      />
                      <span v-if="sortedCapabilities(model).length" class="sr-only">{{
                        capabilitySummary(model)
                      }}</span>
                      <!-- Smart routing: eligible marker + tier + assigned modes -->
                      <div
                        v-if="hasRoutingInfo(model)"
                        class="flex items-center gap-1.5 whitespace-nowrap shrink-0"
                      >
                        <Tooltip>
                          <TooltipTrigger as-child>
                            <span
                              tabindex="0"
                              role="img"
                              :aria-label="tableTierTooltip(model)"
                              class="inline-flex items-center justify-center size-4 rounded-full bg-status-success/15 text-status-success shrink-0 focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
                            >
                              <Check class="size-2.5" aria-hidden="true" />
                            </span>
                          </TooltipTrigger>
                          <TooltipContent>{{ tableTierTooltip(model) }}</TooltipContent>
                        </Tooltip>
                        <ModelTierChip
                          v-if="
                            model.quality_tier ||
                            routingProfiles[model.name]?.effective_quality_tier
                          "
                          :tier="
                            model.quality_tier ||
                            routingProfiles[model.name]?.effective_quality_tier
                          "
                          :auto="!model.quality_tier"
                        />
                        <span
                          v-if="model.routing_assignments?.length"
                          class="font-mono text-[11px] text-muted-foreground"
                        >
                          {{ model.routing_assignments.join(", ") }}
                        </span>
                      </div>
                    </div>
                  </TableCell>
                  <!-- Providers: quiet mono text, click to filter -->
                  <TableCell>
                    <ModelProviderList
                      class="text-xs"
                      :providers="model.providers || []"
                      @filter="handleProviderFilter"
                    />
                  </TableCell>
                  <!-- Total context length -->
                  <TableCell class="text-right">
                    <ModelContextCell :context-length="model.context_length" />
                  </TableCell>
                  <TableCell class="text-right">
                    <ModelPricingCell :model="model" field="input" />
                  </TableCell>
                  <TableCell class="text-right">
                    <ModelPricingCell :model="model" field="output" />
                  </TableCell>
                  <TableCell class="text-right hidden @min-[1100px]:table-cell">
                    <ModelPricingCell :model="model" field="cached" />
                  </TableCell>
                  <TableCell class="text-right">
                    <div
                      class="flex items-center justify-end gap-1 opacity-100 transition-opacity [@media(hover:hover)]:opacity-0 [@media(hover:hover)]:group-hover:opacity-100 [@media(hover:hover)]:group-focus-within:opacity-100"
                    >
                      <Button
                        variant="ghost"
                        size="icon"
                        class="h-9 w-9"
                        :disabled="isLoading"
                        :aria-label="t('common.editNamed', { name: model.name })"
                        @click="openEditDialog(model)"
                      >
                        <Edit class="w-4 h-4" />
                      </Button>
                      <Button
                        variant="ghost"
                        size="icon"
                        class="h-9 w-9 text-muted-foreground hover:text-destructive hover:bg-destructive/10"
                        :disabled="isLoading"
                        :aria-label="t('common.deleteNamed', { name: model.name })"
                        @click="openDeleteDialog(model.name)"
                      >
                        <Trash2 class="w-4 h-4" />
                      </Button>
                    </div>
                  </TableCell>
                </TableRow>
              </template>
            </template>
            <EmptyTableRow
              v-if="filteredAndSortedModels.length === 0"
              :colspan="8"
              @clear="clearFilters"
            />
          </TableBody>
        </Table>

        <!-- List view: same column grammar as the table — a pinned sortable
             header (ModelListHead) over fixed-width data columns in each row -->
        <div v-else class="config-scroll">
          <EmptyFilterResults v-if="filteredAndSortedModels.length === 0" @clear="clearFilters" />
          <template v-else>
            <ModelListHead
              :columns="listColumns"
              :active-field="sortField"
              :active-dir="sortDir"
              tail-class="model-col-actions hidden sm:block"
              @sort="onSort"
            >
              <template #lead>
                <Checkbox
                  :model-value="visibleSelectionState"
                  :disabled="visibleUniqueNames.length === 0"
                  :aria-label="t('models.batch.selectAll')"
                  @update:model-value="toggleMany(visibleUniqueNames)"
                />
              </template>
            </ModelListHead>
            <div class="config-list" :class="skipStagger ? '' : 'list-stagger'">
              <template v-for="section in renderSections" :key="section.key">
                <ModelGroupHeader
                  v-if="section.renderHeader && section.group"
                  :label="groupDisplayLabel(section.group)"
                  :count="section.group.models.length"
                  :selected-count="selectedCountIn(groupModelNames(section.group))"
                  :selection-state="selectionStateFor(groupModelNames(section.group))"
                  :collapsed="isGroupCollapsed(section.group.key)"
                  :icon="section.group.icon"
                  @toggle-collapse="toggleGroup(section.group.key)"
                  @toggle-select="toggleMany(groupModelNames(section.group))"
                />
                <template v-if="!section.group || !isGroupCollapsed(section.group.key)">
                  <ModelListItem
                    v-for="model in section.models"
                    :key="`${section.key}:${model.id}`"
                    :model="model"
                    :routing-profile="routingProfiles[model.name] ?? null"
                    :is-loading="isLoading"
                    selectable
                    :selected="isSelected(model.name)"
                    @edit="openEditDialog(model)"
                    @delete="openDeleteDialog(model.name)"
                    @filter-provider="handleProviderFilter"
                    @toggle-select="handleRowToggleSelect(model.name, $event)"
                  />
                </template>
              </template>
            </div>
          </template>
        </div>
      </template>
    </div>

    <!-- Delete Confirmation Dialog -->
    <ConfirmDialog
      v-model:open="showDeleteDialog"
      :title="t('dialogs.confirmDeleteTitle')"
      :description="t('dialogs.confirmDelete', { name: deletingModelName })"
      :confirm-text="t('common.delete')"
      :cancel-text="t('common.cancel')"
      :loading="isDeleting"
      @confirm="confirmDelete"
    />

    <!-- Batch Delete Confirmation Dialog -->
    <ConfirmDialog
      v-model:open="showBatchDeleteDialog"
      :title="t('models.batch.deleteConfirmTitle', { count: selectedCount })"
      :description="
        t('models.batch.deleteConfirmDescription', {
          count: selectedCount,
          preview: batchDeletePreview,
        })
      "
      :confirm-text="t('models.batch.deleteConfirmAction', { count: selectedCount })"
      :cancel-text="t('common.cancel')"
      :loading="isBatchDeleting"
      @confirm="confirmBatchDelete"
    />

    <!-- Discard guard for the model sheet. -->
    <ConfirmDialog
      v-model:open="showDiscardConfirm"
      :title="t('models.discardChangesTitle')"
      :description="t('models.discardChangesConfirmation')"
      :confirm-text="t('models.discardAndClose')"
      :cancel-text="t('common.stay')"
      @confirm="discardAndClose"
    />

    <!-- Upstream provider bulk import dialog -->
    <ModelsImportDialog
      v-model:open="showImportDialog"
      :initial-provider="selectedProviderFilter || undefined"
    />

    <!-- Batch edit selected models dialog -->
    <ModelsBatchEditDialog
      v-model:open="showBatchEditDialog"
      :selected-models="selectedModelObjects"
      @applied="
        clearSelection();
        void fetchRoutingProfiles();
      "
    />

    <!-- Sync dialog (models.dev: pricing + capabilities) -->
    <ModelsSyncDialog
      v-model:open="showSyncDialog"
      @applied="
        modelStore.fetchModels();
        void fetchRoutingProfiles();
      "
    />

    <ModelFormSheet
      v-model:open="sheetOpen"
      :is-editing="isEditing"
      :is-saving="isSaving"
      :is-loading="isLoading"
      :providers="providers"
      :providers-ready="providersReady"
      :model-form="modelForm"
      :validation-errors="modelValidationErrors"
      :routing-profile="editingRoutingProfile"
      @close="requestCloseSheet"
      @save="saveModel"
      @go-to-providers="goToProviders"
    />

    <ModelProviderEditSheet
      v-model:open="showProviderEditDialog"
      :provider-data="editingProviderData"
      :providers="providers"
      @cancel="
        showProviderEditDialog = false;
        editingProviderIndex = null;
      "
      @save="saveProviderEdit"
    />
  </AppLayout>
</template>
