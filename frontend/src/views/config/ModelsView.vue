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
  Settings,
  SlidersHorizontal,
  Trash2,
  UnfoldVertical,
  X,
} from "@lucide/vue";
import { computed, onMounted, ref, watch } from "vue";
import { useI18n } from "vue-i18n";
import { useRouter } from "vue-router";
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
  CapabilityToggle,
  ModelStatusChip,
  ModelProviderList,
  ModelContextCell,
  ModelTierChip,
} from "@/components/models";
import { FILTER_CHIP_BASE, filterChipClass } from "@/components/models/chipStyles";
import type { ModelListColumn } from "@/components/models/ModelListHead.vue";
import ModelsBatchEditDialog from "@/components/models/ModelsBatchEditDialog.vue";
import ModelsImportDialog from "@/components/models/ModelsImportDialog.vue";
import ModelsSyncDialog from "@/components/models/ModelsSyncDialog.vue";
import PricingTierEditor from "@/components/models/PricingTierEditor.vue";
import PricingTimeWindowEditor from "@/components/models/PricingTimeWindowEditor.vue";
import ServiceTierPricingEditor from "@/components/models/ServiceTierPricingEditor.vue";
import {
  BOUND_CAPABILITIES,
  INFO_CAPABILITIES,
  CAPABILITY_META,
  CAPABILITY_ORDER,
} from "@/components/plaza/capabilities";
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
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { Sheet, SheetContent, SheetFooter, SheetHeader } from "@/components/ui/sheet";
import { NumberInput } from "@/components/ui/number-input";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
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
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { useErrorHandler } from "@/composables/useErrorHandler";
import { useModelForm } from "@/composables/useModelForm";
import { useModelGroups, type ModelGroup } from "@/composables/useModelGroups";
import { useModelSelection } from "@/composables/useModelSelection";
import { useModelTable } from "@/composables/useModelTable";
import { useViewMode } from "@/composables/useViewMode";
import { useModelStore } from "@/stores/models";
import { useProviderStore } from "@/stores/providers";
import { STORAGE_KEYS } from "@/constants/storageKeys";
import { ROUTING_MODES } from "@/constants/model";

import ParameterOverridesBuilder from "@/components/config/ParameterOverridesBuilder.vue";
import ProviderModelSelector from "@/components/common/ProviderModelSelector.vue";
import { modelIcon, providerIcon } from "@/utils/icons";

import type { ModelRead } from "@/types/schemas";

// Rendered inside views/ModelsView.vue (the role dispatcher), which owns the
// "ModelsView" name that App.vue's KeepAlive include list matches on.
defineOptions({ name: "ModelsAdminView" });

const { t } = useI18n();
const router = useRouter();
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

const {
  form: newModel,
  parameterOverrides,
  getCapability,
  setCapability,
  showProviderEditDialog,
  editingProviderIndex,
  editingProviderData,
  addProvider,
  removeProvider,
  openProviderEditDialog,
  saveProviderEdit,
  descriptionModel,
  statusModel,
  familyModel,
  knowledgeModel,
  releaseDateModel,
  openForCreate,
  openForEdit,
  validate,
  buildPayload,
} = useModelForm();

onMounted(() => {
  modelStore.fetchModels();
  providerStore.fetchProviders();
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

const openCreateDialog = () => {
  isEditing.value = false;
  editingModelName.value = "";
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
  openForEdit(model);
  seedDraftSnapshot();
  showCreateDialog.value = true;
};

const saveModel = async () => {
  const errorKey = validate();
  if (errorKey) {
    toast.error(t(errorKey));
    return;
  }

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
                      <CapabilityIcons :capabilities="sortedCapabilities(model)" />
                      <!-- Smart routing: eligible marker + tier + assigned modes -->
                      <div
                        v-if="hasRoutingInfo(model)"
                        class="flex items-center gap-1.5 whitespace-nowrap shrink-0"
                      >
                        <Tooltip>
                          <TooltipTrigger as-child>
                            <span
                              class="inline-flex items-center justify-center size-4 rounded-full bg-status-success/15 text-status-success shrink-0"
                            >
                              <Check class="size-2.5" />
                            </span>
                          </TooltipTrigger>
                          <TooltipContent>{{ t("models.autoEligible") }}</TooltipContent>
                        </Tooltip>
                        <ModelTierChip v-if="model.quality_tier" :tier="model.quality_tier" />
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
      @applied="clearSelection()"
    />

    <!-- Sync dialog (models.dev: pricing + capabilities) -->
    <ModelsSyncDialog v-model:open="showSyncDialog" @applied="modelStore.fetchModels()" />

    <!-- Create/Edit Sheet (slides in from the right) -->
    <Sheet v-model:open="sheetOpen">
      <SheetContent side="right" size="xl">
        <SheetHeader
          :icon="Box"
          :title="isEditing ? t('models.editModel') : t('models.addModel')"
          :description="
            isEditing ? t('models.editModelDescription') : t('models.addModelDescription')
          "
        />

        <Tabs default-value="general" class="flex-1 flex flex-col min-h-0 w-full">
          <div class="px-4 sm:px-6 pt-4 shrink-0">
            <TabsList class="grid h-auto w-full grid-cols-2 gap-1 sm:grid-cols-3 lg:grid-cols-6">
              <TabsTrigger value="general">{{ t("common.general") }}</TabsTrigger>
              <TabsTrigger value="capabilities">{{ t("common.capabilities") }}</TabsTrigger>
              <TabsTrigger value="pricing">{{ t("common.pricing") }}</TabsTrigger>
              <TabsTrigger value="routing">{{ t("common.routing") }}</TabsTrigger>
              <TabsTrigger value="overrides">{{ t("common.overrides") }}</TabsTrigger>
              <TabsTrigger value="advanced">{{ t("common.advanced") }}</TabsTrigger>
            </TabsList>
          </div>

          <div class="flex-1 overflow-y-auto px-4 sm:px-6 py-4">
            <TabsContent value="general" class="space-y-4 mt-0">
              <div class="grid gap-2">
                <Label for="modelName"
                  >{{ t("models.modelName") }} <span class="text-status-error">*</span></Label
                >
                <Input
                  id="modelName"
                  v-model="newModel.name"
                  :placeholder="t('placeholders.modelName')"
                />
                <p class="text-[11px] text-muted-foreground">
                  {{ t("models.modelNameHelperText") }}
                </p>
              </div>

              <div class="space-y-3">
                <!-- A model without an upstream cannot route. The mapping row's
                     provider selector used to appear empty with no explanation. -->
                <div
                  v-if="providersReady && providers.length === 0"
                  class="flex flex-col gap-3 rounded-lg border border-border/60 bg-muted/20 p-3.5 sm:flex-row sm:items-center sm:justify-between"
                >
                  <div class="min-w-0">
                    <p class="text-sm font-medium text-foreground">
                      {{ t("models.noProvidersTitle") }}
                    </p>
                    <p class="mt-0.5 text-xs leading-normal text-muted-foreground">
                      {{ t("models.noProvidersHint") }}
                    </p>
                  </div>
                  <Button variant="outline" size="sm" class="shrink-0" @click="goToProviders">
                    {{ t("models.configureProvider") }}
                  </Button>
                </div>

                <div class="flex items-center justify-between">
                  <Label class="text-sm font-medium"
                    >{{ t("models.providers") }} <span class="text-status-error">*</span></Label
                  >
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    :disabled="providers.length === 0"
                    @click="addProvider"
                    class="h-7 text-[11px]"
                  >
                    <Plus class="w-3 h-3 mr-1" />
                    {{ t("models.addProvider") }}
                  </Button>
                </div>

                <div class="flight-card overflow-hidden">
                  <div
                    v-if="newModel.providers.length > 0"
                    class="hidden gap-3 border-b border-border/60 bg-muted/30 px-3 py-2 text-[11px] font-medium uppercase tracking-wider text-muted-foreground sm:grid"
                    :class="
                      newModel.providers.length > 1
                        ? 'sm:grid-cols-[1.5fr_2fr_72px_72px_88px]'
                        : 'sm:grid-cols-[1.5fr_2fr_72px_88px]'
                    "
                  >
                    <div>{{ t("models.provider") }}</div>
                    <div>{{ t("models.providerModelName") }}</div>
                    <div class="text-center">{{ t("models.priority") }}</div>
                    <div v-if="newModel.providers.length > 1" class="text-center">
                      {{ t("models.weight") }}
                    </div>
                    <div class="text-right">{{ t("common.actions") }}</div>
                  </div>

                  <div class="divide-y divide-border/60 border-b border-border/60">
                    <div
                      v-for="(p, index) in newModel.providers"
                      :key="index"
                      class="grid grid-cols-1 items-center gap-3 px-3 py-3 transition-colors hover:bg-muted/20"
                      :class="
                        newModel.providers.length > 1
                          ? 'sm:grid-cols-[1.5fr_2fr_72px_72px_88px]'
                          : 'sm:grid-cols-[1.5fr_2fr_72px_88px]'
                      "
                    >
                      <div class="space-y-1 sm:space-y-0">
                        <span
                          class="text-[11px] text-muted-foreground uppercase font-medium sm:hidden"
                        >
                          {{ t("models.provider") }}
                        </span>
                        <Select
                          v-model="p.provider_name"
                          @update:model-value="p.provider_model_name = ''"
                        >
                          <SelectTrigger
                            class="h-8 text-xs bg-background"
                            :aria-label="`${t('models.provider')} ${index + 1}`"
                          >
                            <SelectValue :placeholder="t('placeholders.selectProvider')" />
                          </SelectTrigger>
                          <SelectContent>
                            <SelectItem
                              v-for="providerOption in providers"
                              :key="providerOption.name"
                              :value="providerOption.name"
                            >
                              {{ providerOption.name }}
                            </SelectItem>
                          </SelectContent>
                        </Select>
                      </div>

                      <div class="space-y-1 sm:space-y-0">
                        <span
                          class="text-[11px] text-muted-foreground uppercase font-medium sm:hidden"
                        >
                          {{ t("models.providerModelName") }}
                        </span>
                        <ProviderModelSelector
                          v-model="p.provider_model_name"
                          :provider-name="p.provider_name"
                          :placeholder="t('models.selectProviderModel')"
                          :disabled="!p.provider_name"
                        />
                      </div>

                      <div class="space-y-1 sm:space-y-0">
                        <span
                          class="text-[11px] text-muted-foreground uppercase font-medium sm:hidden block"
                        >
                          {{ t("models.priority") }}
                        </span>
                        <NumberInput
                          v-model.number="p.priority"
                          class="h-8 text-xs text-center"
                          :placeholder="t('placeholders.priority')"
                          :aria-label="`${t('models.priority')} ${index + 1}`"
                          min="0"
                        />
                      </div>

                      <div v-if="newModel.providers.length > 1" class="space-y-1 sm:space-y-0">
                        <span
                          class="text-[11px] text-muted-foreground uppercase font-medium sm:hidden block"
                        >
                          {{ t("models.weight") }}
                        </span>
                        <NumberInput
                          v-model.number="p.weight"
                          class="h-8 text-xs text-center"
                          :placeholder="t('placeholders.weight')"
                          :aria-label="t('models.weight')"
                          min="0"
                          step="0.5"
                        />
                      </div>

                      <div
                        class="flex items-center justify-end gap-1.5 pt-2 sm:pt-0 border-t sm:border-t-0 border-border/50"
                      >
                        <Tooltip>
                          <TooltipTrigger as-child>
                            <Button
                              type="button"
                              variant="ghost"
                              size="icon"
                              class="h-8 w-8 text-muted-foreground hover:text-foreground hover:bg-muted/80"
                              :aria-label="t('models.editProvider')"
                              @click="openProviderEditDialog(index)"
                            >
                              <Settings class="w-4 h-4" />
                            </Button>
                          </TooltipTrigger>
                          <TooltipContent>{{ t("models.editProvider") }}</TooltipContent>
                        </Tooltip>
                        <Button
                          type="button"
                          variant="ghost"
                          size="icon"
                          class="h-8 w-8 text-muted-foreground hover:text-destructive hover:bg-destructive/10"
                          :aria-label="
                            p.provider_name
                              ? t('models.removeMappingNamed', { name: p.provider_name })
                              : t('models.removeMapping')
                          "
                          @click="removeProvider(index)"
                        >
                          <X class="w-4 h-4" aria-hidden="true" />
                        </Button>
                      </div>
                    </div>
                  </div>

                  <div
                    v-if="newModel.providers.length === 0"
                    class="py-8 text-center text-xs text-muted-foreground"
                  >
                    {{ t("models.noProvidersConfigured") }}
                  </div>
                </div>
                <div class="space-y-1">
                  <p class="text-[11px] text-muted-foreground">
                    {{ t("models.priorityHelp") }}
                  </p>
                  <p v-if="newModel.providers.length > 1" class="text-[11px] text-muted-foreground">
                    {{ t("models.weightHelp") }}
                  </p>
                </div>
              </div>
            </TabsContent>

            <TabsContent value="capabilities" class="space-y-6 mt-0">
              <!-- Feature-bound capabilities: these gate proxy behavior -->
              <div class="space-y-4">
                <div>
                  <h2 class="text-sm font-semibold text-foreground border-b border-border/60 pb-2">
                    {{ t("models.capBoundHeader") }}
                  </h2>
                  <p class="text-[11px] text-muted-foreground leading-normal mt-1.5">
                    {{ t("models.capBoundHint") }}
                  </p>
                </div>
                <div class="flight-card divide-y divide-border/60 px-4">
                  <CapabilityToggle
                    v-for="cap in BOUND_CAPABILITIES"
                    :key="cap"
                    :model-value="getCapability(cap)"
                    :label="t(CAPABILITY_META[cap].labelKey)"
                    :icon="CAPABILITY_META[cap].icon"
                    :help-text="t('models.capBoundHelp.' + cap)"
                    @update:model-value="setCapability(cap, $event)"
                  />
                </div>
              </div>

              <!-- Informational models.dev attributes: display-only -->
              <div class="space-y-4">
                <div>
                  <h2 class="text-sm font-semibold text-foreground border-b border-border/60 pb-2">
                    {{ t("models.capInfoHeader") }}
                  </h2>
                  <p class="text-[11px] text-muted-foreground leading-normal mt-1.5">
                    {{ t("models.capInfoHint") }}
                  </p>
                </div>
                <div class="flight-card divide-y divide-border/60 px-4">
                  <CapabilityToggle
                    v-for="cap in INFO_CAPABILITIES"
                    :key="cap"
                    :model-value="getCapability(cap)"
                    :label="t(CAPABILITY_META[cap].labelKey)"
                    :icon="CAPABILITY_META[cap].icon"
                    :field="cap"
                    :help-text="t('models.capInfoHelp.' + cap)"
                    @update:model-value="setCapability(cap, $event)"
                  />
                </div>
              </div>
            </TabsContent>

            <TabsContent value="pricing" class="space-y-4 mt-0">
              <div class="mb-4 rounded-lg border border-border/60 bg-muted/25 px-3.5 py-2.5">
                <p class="text-xs text-muted-foreground leading-relaxed">
                  {{ t("models.defaultPricingNote") }}
                </p>
              </div>
              <div class="grid grid-cols-1 gap-4 sm:grid-cols-2">
                <div class="grid gap-2">
                  <Label for="inputCost">
                    {{ t("models.costDimInput") }}
                    <span class="ml-1 font-normal text-muted-foreground"
                      >· {{ t("models.perMillionTokens") }}</span
                    >
                  </Label>
                  <div class="relative">
                    <div
                      class="absolute inset-y-0 left-0 z-10 flex items-center pl-3 pointer-events-none"
                    >
                      <span class="text-muted-foreground sm:text-sm">$</span>
                    </div>

                    <NumberInput
                      id="inputCost"
                      v-model.number="newModel.input_cost_per_1m"
                      step="0.01"
                      placeholder="0.0"
                      class="pl-7"
                    />
                  </div>
                </div>
                <div class="grid gap-2">
                  <Label for="outputCost">
                    {{ t("models.costDimOutput") }}
                    <span class="ml-1 font-normal text-muted-foreground"
                      >· {{ t("models.perMillionTokens") }}</span
                    >
                  </Label>
                  <div class="relative">
                    <div
                      class="absolute inset-y-0 left-0 z-10 flex items-center pl-3 pointer-events-none"
                    >
                      <span class="text-muted-foreground sm:text-sm">$</span>
                    </div>

                    <NumberInput
                      id="outputCost"
                      v-model.number="newModel.output_cost_per_1m"
                      step="0.01"
                      placeholder="0.0"
                      class="pl-7"
                    />
                  </div>
                </div>
                <div class="grid gap-2">
                  <Label for="reasoningCost">
                    {{ t("models.costDimReasoning") }}
                    <span class="ml-1 font-normal text-muted-foreground"
                      >· {{ t("models.perMillionTokens") }}</span
                    >
                  </Label>
                  <div class="relative">
                    <div
                      class="absolute inset-y-0 left-0 z-10 flex items-center pl-3 pointer-events-none"
                    >
                      <span class="text-muted-foreground sm:text-sm">$</span>
                    </div>

                    <NumberInput
                      id="reasoningCost"
                      v-model.number="newModel.reasoning_cost_per_1m"
                      step="0.01"
                      placeholder="0.0"
                      class="pl-7"
                    />
                  </div>
                </div>
                <div class="grid gap-2">
                  <Label for="cachedReadCost">
                    {{ t("models.costDimCachedRead") }}
                    <span class="ml-1 font-normal text-muted-foreground"
                      >· {{ t("models.perMillionTokens") }}</span
                    >
                  </Label>
                  <div class="relative">
                    <div
                      class="absolute inset-y-0 left-0 z-10 flex items-center pl-3 pointer-events-none"
                    >
                      <span class="text-muted-foreground sm:text-sm">$</span>
                    </div>

                    <NumberInput
                      id="cachedReadCost"
                      v-model.number="newModel.cached_read_cost_per_1m"
                      step="0.01"
                      placeholder="0.0"
                      class="pl-7"
                    />
                  </div>
                </div>
                <div class="grid gap-2">
                  <Label for="cachedWriteCost">
                    {{ t("models.costDimCachedWrite") }}
                    <span class="ml-1 font-normal text-muted-foreground"
                      >· {{ t("models.perMillionTokens") }}</span
                    >
                  </Label>
                  <div class="relative">
                    <div
                      class="absolute inset-y-0 left-0 z-10 flex items-center pl-3 pointer-events-none"
                    >
                      <span class="text-muted-foreground sm:text-sm">$</span>
                    </div>

                    <NumberInput
                      id="cachedWriteCost"
                      v-model.number="newModel.cached_write_cost_per_1m"
                      step="0.01"
                      placeholder="0.0"
                      class="pl-7"
                    />
                  </div>
                </div>
                <div class="grid gap-2">
                  <Label for="cachedWriteLongCost">
                    {{ t("models.costDimCachedWriteLong") }}
                    <span class="ml-1 font-normal text-muted-foreground"
                      >· {{ t("models.perMillionTokens") }}</span
                    >
                  </Label>
                  <div class="relative">
                    <div
                      class="absolute inset-y-0 left-0 z-10 flex items-center pl-3 pointer-events-none"
                    >
                      <span class="text-muted-foreground sm:text-sm">$</span>
                    </div>

                    <NumberInput
                      id="cachedWriteLongCost"
                      v-model.number="newModel.cached_write_long_cost_per_1m"
                      step="0.01"
                      placeholder="0.0"
                      class="pl-7"
                    />
                  </div>
                </div>
                <div class="grid gap-2">
                  <Label for="audioInputCost">
                    {{ t("models.costDimAudioInput") }}
                    <span class="ml-1 font-normal text-muted-foreground"
                      >· {{ t("models.perMillionTokens") }}</span
                    >
                  </Label>
                  <div class="relative">
                    <div
                      class="absolute inset-y-0 left-0 z-10 flex items-center pl-3 pointer-events-none"
                    >
                      <span class="text-muted-foreground sm:text-sm">$</span>
                    </div>

                    <NumberInput
                      id="audioInputCost"
                      v-model.number="newModel.audio_input_cost_per_1m"
                      step="0.01"
                      placeholder="0.0"
                      class="pl-7"
                    />
                  </div>
                </div>
                <div class="grid gap-2">
                  <Label for="audioOutputCost">
                    {{ t("models.costDimAudioOutput") }}
                    <span class="ml-1 font-normal text-muted-foreground"
                      >· {{ t("models.perMillionTokens") }}</span
                    >
                  </Label>
                  <div class="relative">
                    <div
                      class="absolute inset-y-0 left-0 z-10 flex items-center pl-3 pointer-events-none"
                    >
                      <span class="text-muted-foreground sm:text-sm">$</span>
                    </div>

                    <NumberInput
                      id="audioOutputCost"
                      v-model.number="newModel.audio_output_cost_per_1m"
                      step="0.01"
                      placeholder="0.0"
                      class="pl-7"
                    />
                  </div>
                </div>
              </div>

              <PricingTierEditor v-model="newModel.pricing_tiers" />
              <PricingTimeWindowEditor v-model="newModel.pricing_time_windows" />
              <ServiceTierPricingEditor v-model="newModel.service_tier_pricing" />

              <!-- Other pricing dimensions (non-token modalities) -->
              <div class="border-t border-border pt-4 mt-2">
                <div class="mb-3">
                  <p class="text-sm font-medium">
                    {{ t("models.otherPricingDimensions") }}
                  </p>
                  <p class="text-[11px] text-muted-foreground">
                    {{ t("models.otherPricingDimensionsHelp") }}
                  </p>
                </div>
                <div class="grid grid-cols-1 gap-4 sm:grid-cols-2">
                  <div class="grid gap-2">
                    <Label for="imageInputCost">
                      {{ t("models.costDimImageInput") }}
                      <span class="ml-1 font-normal text-muted-foreground"
                        >· {{ t("models.perMillionTokens") }}</span
                      >
                    </Label>
                    <div class="relative">
                      <div
                        class="absolute inset-y-0 left-0 z-10 flex items-center pl-3 pointer-events-none"
                      >
                        <span class="text-muted-foreground sm:text-sm">$</span>
                      </div>
                      <NumberInput
                        id="imageInputCost"
                        v-model.number="newModel.image_input_cost_per_1m"
                        :min="0"
                        step="0.01"
                        placeholder="0.0"
                        class="pl-7"
                      />
                    </div>
                  </div>
                  <div class="grid gap-2">
                    <Label for="costPerImage">
                      {{ t("models.costDimImageGen") }}
                      <span class="ml-1 font-normal text-muted-foreground"
                        >· {{ t("models.perImage") }}</span
                      >
                    </Label>
                    <div class="relative">
                      <div
                        class="absolute inset-y-0 left-0 z-10 flex items-center pl-3 pointer-events-none"
                      >
                        <span class="text-muted-foreground sm:text-sm">$</span>
                      </div>
                      <NumberInput
                        id="costPerImage"
                        v-model.number="newModel.cost_per_image"
                        :min="0"
                        step="0.01"
                        placeholder="0.0"
                        class="pl-7"
                      />
                    </div>
                  </div>
                  <div class="grid gap-2">
                    <Label for="audioCostPerMinute">
                      {{ t("models.costDimAudioStt") }}
                      <span class="ml-1 font-normal text-muted-foreground"
                        >· {{ t("models.perMinute") }}</span
                      >
                    </Label>
                    <div class="relative">
                      <div
                        class="absolute inset-y-0 left-0 z-10 flex items-center pl-3 pointer-events-none"
                      >
                        <span class="text-muted-foreground sm:text-sm">$</span>
                      </div>
                      <NumberInput
                        id="audioCostPerMinute"
                        v-model.number="newModel.audio_cost_per_minute"
                        :min="0"
                        step="0.01"
                        placeholder="0.0"
                        class="pl-7"
                      />
                    </div>
                  </div>
                  <div class="grid gap-2">
                    <Label for="ttsCostPer1mChars">
                      {{ t("models.costDimTts") }}
                      <span class="ml-1 font-normal text-muted-foreground"
                        >· {{ t("models.perMillionChars") }}</span
                      >
                    </Label>
                    <div class="relative">
                      <div
                        class="absolute inset-y-0 left-0 z-10 flex items-center pl-3 pointer-events-none"
                      >
                        <span class="text-muted-foreground sm:text-sm">$</span>
                      </div>
                      <NumberInput
                        id="ttsCostPer1mChars"
                        v-model.number="newModel.tts_cost_per_1m_chars"
                        :min="0"
                        step="0.01"
                        placeholder="0.0"
                        class="pl-7"
                      />
                    </div>
                  </div>
                  <div class="grid gap-2">
                    <Label for="webSearchCostPer1k">
                      {{ t("models.costDimWebSearch") }}
                      <span class="ml-1 font-normal text-muted-foreground"
                        >· {{ t("models.per1kSearches") }}</span
                      >
                    </Label>
                    <div class="relative">
                      <div
                        class="absolute inset-y-0 left-0 z-10 flex items-center pl-3 pointer-events-none"
                      >
                        <span class="text-muted-foreground sm:text-sm">$</span>
                      </div>
                      <NumberInput
                        id="webSearchCostPer1k"
                        v-model.number="newModel.web_search_cost_per_1k"
                        :min="0"
                        step="0.01"
                        placeholder="0.0"
                        class="pl-7"
                      />
                    </div>
                  </div>
                </div>
              </div>
            </TabsContent>

            <TabsContent value="overrides" class="space-y-4 mt-0">
              <div class="grid gap-2">
                <Label class="text-sm font-medium">{{ t("models.parameterOverrides") }}</Label>
                <p class="text-[11px] text-muted-foreground">
                  {{ t("models.parameterOverridesHelp") }}
                </p>
                <ParameterOverridesBuilder v-model="parameterOverrides" />
              </div>
            </TabsContent>

            <!-- Smart Routing -->
            <TabsContent value="routing" class="space-y-5 mt-0">
              <p class="text-xs text-muted-foreground leading-relaxed">
                {{ t("models.routingTabHelp") }}
              </p>

              <h2 class="text-sm font-semibold text-foreground border-b border-border/60 pb-2">
                {{ t("models.routingEligibilityHeader") }}
              </h2>

              <!-- Auto-Eligible -->
              <div class="flex items-start justify-between gap-4">
                <div class="space-y-0.5">
                  <Label class="text-sm font-medium">{{ t("models.autoEligible") }}</Label>
                  <p class="text-xs text-muted-foreground leading-relaxed">
                    {{ t("models.autoEligibleHelp") }}
                  </p>
                </div>
                <Switch v-model="newModel.auto_eligible" class="mt-0.5" />
              </div>

              <h2
                class="text-sm font-semibold text-foreground border-b border-border/60 pb-2 pt-1"
                :class="{ 'opacity-50': !newModel.auto_eligible }"
              >
                {{ t("models.routingProfileHeader") }}
              </h2>

              <!-- Quality Tier -->
              <div class="grid gap-2" :class="{ 'opacity-50': !newModel.auto_eligible }">
                <Label for="qualityTier">
                  {{ t("models.qualityTier") }}
                  <!-- A literal asterisk, as every other required field in this
                       sheet uses; a CSS ::after is not read out at all. -->
                  <span class="text-status-error">*</span>
                </Label>
                <Select v-model="newModel.quality_tier" :disabled="!newModel.auto_eligible">
                  <SelectTrigger id="qualityTier" class="h-9">
                    <SelectValue :placeholder="t('models.qualityTierSelect')" />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="ECONOMY">{{ t("models.qualityTierEconomy") }}</SelectItem>
                    <SelectItem value="BALANCED">{{ t("models.qualityTierBalanced") }}</SelectItem>
                    <SelectItem value="PREMIUM">{{ t("models.qualityTierPremium") }}</SelectItem>
                  </SelectContent>
                </Select>
                <p class="text-xs text-muted-foreground leading-relaxed">
                  {{ t("models.qualityTierHelp") }}
                </p>
              </div>

              <!-- Routing Assignments -->
              <div class="grid gap-2" :class="{ 'opacity-50': !newModel.auto_eligible }">
                <Label id="routing-assignments-label">{{ t("models.routingAssignments") }}</Label>
                <p class="text-xs text-muted-foreground leading-relaxed">
                  {{ t("models.routingAssignmentsHelp") }}
                </p>
                <div
                  class="flex flex-wrap gap-2 pt-0.5"
                  role="group"
                  aria-labelledby="routing-assignments-label"
                >
                  <button
                    type="button"
                    v-for="mode in ROUTING_MODES"
                    :key="mode"
                    :disabled="!newModel.auto_eligible"
                    :aria-pressed="!!newModel.routing_assignments?.includes(mode)"
                    :class="[
                      'inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1.5 text-xs font-medium transition-colors cursor-pointer touch-target max-sm:min-h-11 focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50',
                      filterChipClass(!!newModel.routing_assignments?.includes(mode)),
                      !newModel.auto_eligible
                        ? 'opacity-50 cursor-not-allowed pointer-events-none'
                        : '',
                    ]"
                    @click="
                      newModel.routing_assignments = (newModel.routing_assignments || []).includes(
                        mode
                      )
                        ? (newModel.routing_assignments || []).filter((m) => m !== mode)
                        : [...(newModel.routing_assignments || []), mode]
                    "
                  >
                    <Check
                      v-if="newModel.routing_assignments?.includes(mode)"
                      class="size-3"
                      aria-hidden="true"
                    />
                    {{
                      {
                        fast: t("smartRouting.modeFast"),
                        auto: t("smartRouting.modeAuto"),
                        best: t("smartRouting.modeBest"),
                      }[mode]
                    }}
                  </button>
                </div>
              </div>
            </TabsContent>

            <TabsContent value="advanced" class="space-y-6 mt-0">
              <!-- Section 1: Model Profile (description, links) -->
              <div class="flight-card space-y-4 p-4">
                <h2 class="text-sm font-semibold text-foreground border-b border-border/60 pb-2">
                  {{ t("models.tabProfileHeader") }}
                </h2>

                <!-- Description -->
                <div class="grid gap-2">
                  <Label for="modelDescription" class="text-xs font-medium text-foreground">
                    {{ t("models.modelDescription") }}
                  </Label>
                  <Textarea
                    id="modelDescription"
                    v-model="descriptionModel"
                    :placeholder="t('models.descriptionPlaceholder')"
                    rows="3"
                    class="resize-y text-sm"
                  />
                  <p class="text-[11px] text-muted-foreground leading-normal">
                    {{ t("models.descriptionHelp") }}
                  </p>
                </div>

                <!-- Homepage URL -->
                <div class="grid gap-2">
                  <Label for="modelHomepageUrl" class="text-xs font-medium text-foreground">
                    {{ t("models.homepageUrl") }}
                  </Label>
                  <Input
                    id="modelHomepageUrl"
                    v-model="newModel.homepage_url"
                    :placeholder="t('models.homepageUrlPlaceholder')"
                    class="h-9"
                  />
                  <p class="text-[11px] text-muted-foreground leading-normal">
                    {{ t("models.homepageUrlHelp") }}
                  </p>
                </div>
              </div>

              <!-- Section 2: Limits (models.dev limit.*) -->
              <div class="flight-card space-y-4 p-4">
                <div>
                  <h2 class="text-sm font-semibold text-foreground border-b border-border/60 pb-2">
                    {{ t("models.limitsHeader") }}
                  </h2>
                  <p class="text-[11px] text-muted-foreground leading-normal mt-1.5">
                    {{ t("models.limitsHint") }}
                  </p>
                </div>
                <div class="grid gap-4 sm:grid-cols-2 items-start">
                  <div class="grid gap-2">
                    <Label for="modelContextLength" class="text-xs font-medium text-foreground">
                      {{ t("models.contextLength") }}
                    </Label>
                    <NumberInput
                      id="modelContextLength"
                      v-model.number="newModel.context_length"
                      :placeholder="t('models.contextLengthPlaceholder')"
                      :min="0"
                      class="h-9"
                    />
                    <p class="text-[11px] text-muted-foreground leading-normal">
                      {{ t("models.contextLengthHelp") }}
                    </p>
                  </div>
                  <div class="grid gap-2">
                    <Label for="modelMaxOutputTokens" class="text-xs font-medium text-foreground">
                      {{ t("models.maxOutputTokens") }}
                    </Label>
                    <NumberInput
                      id="modelMaxOutputTokens"
                      v-model.number="newModel.max_output_tokens"
                      :placeholder="t('models.maxOutputTokensPlaceholder')"
                      :min="0"
                      class="h-9"
                    />
                    <p class="text-[11px] text-muted-foreground leading-normal">
                      {{ t("models.maxOutputTokensHelp") }}
                    </p>
                  </div>
                </div>
              </div>

              <!-- Section 3: Classification (models.dev metadata) -->
              <div class="flight-card space-y-4 p-4">
                <div>
                  <h2 class="text-sm font-semibold text-foreground border-b border-border/60 pb-2">
                    {{ t("models.classificationHeader") }}
                  </h2>
                  <p class="text-[11px] text-muted-foreground leading-normal mt-1.5">
                    {{ t("models.classificationHint") }}
                  </p>
                </div>
                <div class="grid gap-4 sm:grid-cols-2 items-start">
                  <div class="grid gap-2">
                    <Label for="modelStatus" class="text-xs font-medium text-foreground">
                      {{ t("models.modelStatus") }}
                    </Label>
                    <Select v-model="statusModel">
                      <SelectTrigger id="modelStatus" class="h-9 bg-background">
                        <SelectValue :placeholder="t('models.modelStatusNone')" />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="none">{{ t("models.modelStatusNone") }}</SelectItem>
                        <SelectItem value="beta">{{ t("models.lifecycleBeta") }}</SelectItem>
                        <SelectItem value="deprecated">{{
                          t("models.lifecycleDeprecated")
                        }}</SelectItem>
                      </SelectContent>
                    </Select>
                    <p class="text-[11px] text-muted-foreground leading-normal">
                      {{ t("models.modelStatusHelp") }}
                    </p>
                  </div>
                  <div class="grid gap-2">
                    <Label for="modelFamily" class="text-xs font-medium text-foreground">
                      {{ t("models.modelFamily") }}
                    </Label>
                    <Input
                      id="modelFamily"
                      v-model="familyModel"
                      placeholder="claude-sonnet"
                      class="h-9"
                    />
                    <p class="text-[11px] text-muted-foreground leading-normal">
                      {{ t("models.modelFamilyHelp") }}
                    </p>
                  </div>
                  <div class="grid gap-2">
                    <Label for="modelKnowledge" class="text-xs font-medium text-foreground">
                      {{ t("models.knowledgeCutoff") }}
                    </Label>
                    <Input id="modelKnowledge" v-model="knowledgeModel" type="date" class="h-9" />
                    <p class="text-[11px] text-muted-foreground leading-normal">
                      {{ t("models.knowledgeHelp") }}
                    </p>
                  </div>
                  <div class="grid gap-2">
                    <Label for="modelReleaseDate" class="text-xs font-medium text-foreground">
                      {{ t("models.releaseDate") }}
                    </Label>
                    <Input
                      id="modelReleaseDate"
                      v-model="releaseDateModel"
                      type="date"
                      class="h-9"
                    />
                    <p class="text-[11px] text-muted-foreground leading-normal">
                      {{ t("models.releaseDateHelp") }}
                    </p>
                  </div>
                </div>
              </div>

              <!-- Section 4: Visual Settings -->
              <div class="flight-card space-y-4 p-4">
                <h2 class="text-sm font-semibold text-foreground border-b border-border/60 pb-2">
                  {{ t("models.tabVisualsHeader") }}
                </h2>

                <div class="flex items-start gap-4">
                  <!-- Icon Preview -->
                  <div class="flex flex-col items-center gap-1.5 shrink-0">
                    <span class="text-xs text-muted-foreground">{{ t("models.iconPreview") }}</span>
                    <BrandMark
                      :icon="
                        modelIcon({
                          name: newModel.name,
                          provider: newModel.providers?.[0]?.provider_name,
                          iconUrl: newModel.icon_url,
                        })
                      "
                      :label="newModel.name"
                      size="xl"
                      :decorative="!newModel.name"
                    />
                  </div>

                  <!-- Icon URL Input -->
                  <div class="grid gap-2 flex-1">
                    <Label for="modelIconUrl" class="text-xs font-medium text-foreground">
                      {{ t("models.iconUrl") }}
                    </Label>
                    <Input
                      id="modelIconUrl"
                      v-model="newModel.icon_url"
                      :placeholder="t('models.iconUrlPlaceholder')"
                      class="h-9"
                    />
                    <p class="text-[11px] text-muted-foreground leading-normal">
                      {{ t("models.iconUrlHelp") }}
                    </p>
                  </div>
                </div>
              </div>
            </TabsContent>
          </div>
        </Tabs>

        <SheetFooter>
          <Button variant="outline" @click="requestCloseSheet">{{ t("common.cancel") }}</Button>
          <Button @click="saveModel" :disabled="isSaving || isLoading">{{
            t("common.save")
          }}</Button>
        </SheetFooter>
      </SheetContent>
    </Sheet>

    <!-- Provider Edit Sheet (nested, slides in from the right above the model sheet) -->
    <Sheet v-model:open="showProviderEditDialog">
      <SheetContent side="right" size="lg">
        <SheetHeader :icon="Settings" :title="t('models.editProvider')">
          <template #description>
            {{
              t("models.editProviderDescription", {
                name: editingProviderData.provider_name || t("models.provider"),
              })
            }}
          </template>
        </SheetHeader>

        <div class="flex-1 overflow-y-auto px-4 sm:px-6 py-4 space-y-4">
          <div class="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div class="grid gap-2">
              <Label>{{ t("models.provider") }} <span class="text-status-error">*</span></Label>
              <Select v-model="editingProviderData.provider_name">
                <SelectTrigger class="h-9" :aria-label="t('models.provider')">
                  <SelectValue :placeholder="t('placeholders.selectProvider')" />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem
                    v-for="providerOption in providers"
                    :key="providerOption.name"
                    :value="providerOption.name"
                  >
                    {{ providerOption.name }}
                  </SelectItem>
                </SelectContent>
              </Select>
            </div>

            <div class="grid gap-2">
              <Label
                >{{ t("models.providerModelName") }} <span class="text-status-error">*</span></Label
              >
              <ProviderModelSelector
                v-model="editingProviderData.provider_model_name"
                :provider-name="editingProviderData.provider_name"
                :placeholder="t('models.selectProviderModel')"
                :disabled="!editingProviderData.provider_name"
              />
            </div>
          </div>

          <div class="grid grid-cols-2 gap-4">
            <div class="grid gap-2">
              <Label>{{ t("models.priority") }}</Label>
              <NumberInput
                v-model.number="editingProviderData.priority"
                class="h-9"
                :placeholder="t('placeholders.priority')"
                min="0"
              />
            </div>
            <div class="grid gap-2">
              <Label>{{ t("models.weight") }}</Label>
              <NumberInput
                v-model.number="editingProviderData.weight"
                class="h-9"
                :placeholder="t('placeholders.weight')"
                min="0"
                step="0.5"
              />
            </div>
          </div>
          <p class="text-[11px] text-muted-foreground -mt-2">{{ t("models.weightHelp") }}</p>

          <div class="flight-card p-4">
            <Label class="text-sm font-medium mb-3 block">{{ t("models.providerCosts") }}</Label>
            <div class="grid grid-cols-2 gap-3">
              <div class="space-y-1">
                <Label class="text-xs">
                  {{ t("models.costDimInput") }}
                  <span class="ml-1 font-normal text-muted-foreground"
                    >· {{ t("models.perMillionTokens") }}</span
                  >
                </Label>
                <NumberInput
                  v-model.number="editingProviderData.input_cost_per_1m"
                  step="0.01"
                  placeholder="0.00"
                  class="h-9"
                />
              </div>
              <div class="space-y-1">
                <Label class="text-xs">
                  {{ t("models.costDimOutput") }}
                  <span class="ml-1 font-normal text-muted-foreground"
                    >· {{ t("models.perMillionTokens") }}</span
                  >
                </Label>
                <NumberInput
                  v-model.number="editingProviderData.output_cost_per_1m"
                  step="0.01"
                  placeholder="0.00"
                  class="h-9"
                />
              </div>
              <div class="space-y-1">
                <Label class="text-xs">
                  {{ t("models.costDimReasoning") }}
                  <span class="ml-1 font-normal text-muted-foreground"
                    >· {{ t("models.perMillionTokens") }}</span
                  >
                </Label>
                <NumberInput
                  v-model.number="editingProviderData.reasoning_cost_per_1m"
                  step="0.01"
                  placeholder="0.00"
                  class="h-9"
                />
              </div>
              <div class="space-y-1">
                <Label class="text-xs">
                  {{ t("models.costDimCachedRead") }}
                  <span class="ml-1 font-normal text-muted-foreground"
                    >· {{ t("models.perMillionTokens") }}</span
                  >
                </Label>
                <NumberInput
                  v-model.number="editingProviderData.cached_read_cost_per_1m"
                  step="0.01"
                  placeholder="0.00"
                  class="h-9"
                />
              </div>
              <div class="space-y-1">
                <Label class="text-xs">
                  {{ t("models.costDimCachedWrite") }}
                  <span class="ml-1 font-normal text-muted-foreground"
                    >· {{ t("models.perMillionTokens") }}</span
                  >
                </Label>
                <NumberInput
                  v-model.number="editingProviderData.cached_write_cost_per_1m"
                  step="0.01"
                  placeholder="0.00"
                  class="h-9"
                />
              </div>
              <div class="space-y-1">
                <Label class="text-xs">
                  {{ t("models.costDimCachedWriteLong") }}
                  <span class="ml-1 font-normal text-muted-foreground"
                    >· {{ t("models.perMillionTokens") }}</span
                  >
                </Label>
                <NumberInput
                  v-model.number="editingProviderData.cached_write_long_cost_per_1m"
                  step="0.01"
                  placeholder="0.00"
                  class="h-9"
                />
              </div>
              <div class="space-y-1">
                <Label class="text-xs">
                  {{ t("models.costDimAudioInput") }}
                  <span class="ml-1 font-normal text-muted-foreground"
                    >· {{ t("models.perMillionTokens") }}</span
                  >
                </Label>
                <NumberInput
                  v-model.number="editingProviderData.audio_input_cost_per_1m"
                  step="0.01"
                  placeholder="0.00"
                  class="h-9"
                />
              </div>
              <div class="space-y-1">
                <Label class="text-xs">
                  {{ t("models.costDimAudioOutput") }}
                  <span class="ml-1 font-normal text-muted-foreground"
                    >· {{ t("models.perMillionTokens") }}</span
                  >
                </Label>
                <NumberInput
                  v-model.number="editingProviderData.audio_output_cost_per_1m"
                  step="0.01"
                  placeholder="0.00"
                  class="h-9"
                />
              </div>
            </div>
            <!-- Other pricing dimensions (non-token modalities) -->
            <div class="mt-3 pt-3 border-t border-border/60">
              <p class="text-xs font-medium text-muted-foreground mb-2">
                {{ t("models.otherPricingDimensions") }}
              </p>
              <div class="grid grid-cols-2 gap-3">
                <div class="space-y-1">
                  <Label class="text-xs">
                    {{ t("models.costDimImageInput") }}
                    <span class="ml-1 font-normal text-muted-foreground"
                      >· {{ t("models.perMillionTokens") }}</span
                    >
                  </Label>
                  <NumberInput
                    v-model.number="editingProviderData.image_input_cost_per_1m"
                    step="0.01"
                    placeholder="0.00"
                    class="h-9"
                  />
                </div>
                <div class="space-y-1">
                  <Label class="text-xs">
                    {{ t("models.costDimImageGen") }}
                    <span class="ml-1 font-normal text-muted-foreground"
                      >· {{ t("models.perImage") }}</span
                    >
                  </Label>
                  <NumberInput
                    v-model.number="editingProviderData.cost_per_image"
                    step="0.01"
                    placeholder="0.00"
                    class="h-9"
                  />
                </div>
                <div class="space-y-1">
                  <Label class="text-xs">
                    {{ t("models.costDimAudioStt") }}
                    <span class="ml-1 font-normal text-muted-foreground"
                      >· {{ t("models.perMinute") }}</span
                    >
                  </Label>
                  <NumberInput
                    v-model.number="editingProviderData.audio_cost_per_minute"
                    step="0.01"
                    placeholder="0.00"
                    class="h-9"
                  />
                </div>
                <div class="space-y-1">
                  <Label class="text-xs">
                    {{ t("models.costDimTts") }}
                    <span class="ml-1 font-normal text-muted-foreground"
                      >· {{ t("models.perMillionChars") }}</span
                    >
                  </Label>
                  <NumberInput
                    v-model.number="editingProviderData.tts_cost_per_1m_chars"
                    step="0.01"
                    placeholder="0.00"
                    class="h-9"
                  />
                </div>
                <div class="space-y-1">
                  <Label class="text-xs">
                    {{ t("models.costDimWebSearch") }}
                    <span class="ml-1 font-normal text-muted-foreground"
                      >· {{ t("models.per1kSearches") }}</span
                    >
                  </Label>
                  <NumberInput
                    v-model.number="editingProviderData.web_search_cost_per_1k"
                    step="0.01"
                    placeholder="0.00"
                    class="h-9"
                  />
                </div>
              </div>
            </div>
          </div>

          <PricingTierEditor
            v-model="editingProviderData.pricing_tiers"
            :inherit-when-empty="false"
          />
          <PricingTimeWindowEditor
            v-model="editingProviderData.pricing_time_windows"
            :inherit-when-empty="false"
          />
          <ServiceTierPricingEditor
            v-model="editingProviderData.service_tier_pricing"
            :inherit-when-empty="false"
          />

          <div class="flight-card p-4">
            <Label class="text-sm font-medium mb-3 block">{{
              t("models.parameterOverrides")
            }}</Label>
            <ParameterOverridesBuilder
              :model-value="editingProviderData.parameter_overrides || {}"
              @update:model-value="editingProviderData.parameter_overrides = $event"
            />
          </div>
        </div>

        <!-- Footer -->
        <SheetFooter>
          <Button
            variant="outline"
            @click="
              showProviderEditDialog = false;
              editingProviderIndex = null;
            "
            >{{ t("common.cancel") }}</Button
          >
          <Button @click="saveProviderEdit">{{ t("common.save") }}</Button>
        </SheetFooter>
      </SheetContent>
    </Sheet>
  </AppLayout>
</template>
