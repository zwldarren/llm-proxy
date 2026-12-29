<script setup lang="ts">
import { Edit, KeyRound, Plus, Server, Trash2, TriangleAlert } from "@lucide/vue";
import { computed, onMounted, ref } from "vue";
import { useI18n } from "vue-i18n";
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
import ProviderDialog from "@/components/config/ProviderDialog.vue";
import ViewToggle from "@/components/common/ViewToggle.vue";
import { ProviderCircuitBadge, ProviderListItem } from "@/components/providers";
import ProviderOAuthBadge from "@/components/providers/ProviderOAuthBadge.vue";
import ProviderQuotaSummaryCell from "@/components/providers/ProviderQuotaSummaryCell.vue";
import { supportsProviderQuota } from "@/components/providers/providerQuota";
import {
  providerKeyCount,
  providerRequiresKey,
  type CircuitStateLike,
} from "@/components/providers/providerStatus";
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
import { useErrorHandler } from "@/composables/useErrorHandler";
import { useProviderTypes } from "@/composables/useProviderTypes";
import { useTableFilter } from "@/composables/useTableFilter";
import { useTableSort } from "@/composables/useTableSort";
import { useViewMode } from "@/composables/useViewMode";
import { useProviderStore } from "@/stores/providers";
import { useModelStore } from "@/stores/models";
import { useProviderTypesStore } from "@/stores/providerTypes";
import { useProviderQuotaStore } from "@/stores/providerQuota";
import { circuitBreakerApi } from "@/services/api/config";
import { STORAGE_KEYS } from "@/constants/storageKeys";
import type { ProviderRead } from "@/types/schemas";

defineOptions({ name: "ProvidersView" });

const { t } = useI18n();
const { handleDeleteError } = useErrorHandler();
const providerStore = useProviderStore();
const modelStore = useModelStore();
const providerTypesStore = useProviderTypesStore();
const providerQuotaStore = useProviderQuotaStore();
const { typeOptions, providerMark, ensureLoaded: ensureProviderTypesLoaded } = useProviderTypes();

const showCreateDialog = ref(false);
const showDeleteDialog = ref(false);
const deletingProviderName = ref("");
const isDeleting = ref(false);
const selectedProvider = ref<ProviderRead | null>(null);
const viewMode = useViewMode(STORAGE_KEYS.PROVIDERS_VIEW_MODE);

const providers = computed(() => providerStore.providers);
const isLoading = computed(() => providerStore.loading && !providerStore.ready);

// Circuit states and model mappings are operational context; load them
// best-effort so a failed probe never blocks managing providers.
const circuitStates = ref<CircuitStateLike[]>([]);
const modelCounts = computed<Record<string, number>>(() => {
  const counts: Record<string, number> = {};
  for (const model of modelStore.models) {
    for (const mapping of model.providers ?? []) {
      counts[mapping.provider_name] = (counts[mapping.provider_name] ?? 0) + 1;
    }
  }
  return counts;
});

async function loadOperationalStatus() {
  const [circuits] = await Promise.all([
    circuitBreakerApi.listStates().catch(() => null),
    modelStore.fetchModels().catch(() => []),
  ]);
  if (circuits) circuitStates.value = circuits.circuits;
}

// Every type the create/edit dialog offers is filterable here too. The list used
// to drop nanogpt, so a provider of that type appeared in the table with no chip
// that could isolate it.
const providerTypes = computed(() => typeOptions.value);

const showQuotaColumn = computed(
  () =>
    isLoading.value ||
    providers.value.some((p) => supportsProviderQuota(p.type, providerTypesStore.types))
);

const {
  searchQuery,
  typeFilter,
  filteredItems: filteredProviders,
  clearFilters: clearBaseFilters,
} = useTableFilter(providers, {
  searchFields: ["name", "type", "base_url"],
  typeField: "type",
});

type SortField = "name" | "type";

const {
  sortField,
  sortDir,
  onSort,
  sortedItems: sortedProviders,
  resetSort,
} = useTableSort<ProviderRead, SortField>({
  items: filteredProviders,
  initialField: "name",
  compare: (field, a, b, dir) => {
    if (field === "type") {
      return (a.type.localeCompare(b.type) || a.name.localeCompare(b.name)) * dir;
    }
    return a.name.localeCompare(b.name) * dir;
  },
});

const clearFilters = () => {
  clearBaseFilters();
  resetSort();
};

const openCreateDialog = () => {
  selectedProvider.value = null;
  showCreateDialog.value = true;
};

const openEditDialog = (provider: ProviderRead) => {
  selectedProvider.value = provider;
  showCreateDialog.value = true;
};

const onSaved = async () => {
  providerQuotaStore.clearQuota(selectedProvider.value?.name);
  await providerStore.fetchProviders(true);
};

const openDeleteDialog = (name: string) => {
  deletingProviderName.value = name;
  showDeleteDialog.value = true;
};

const confirmDelete = async () => {
  const name = deletingProviderName.value;
  // The dialog stays up for the round trip: closing it first left a confirm
  // button that still looked armed while the delete was in flight.
  isDeleting.value = true;
  try {
    await providerStore.deleteProvider(name);
    providerQuotaStore.clearQuota(name);
    showDeleteDialog.value = false;
    toast.success(t("common.success"), {
      description: t("providers.deleteSuccess"),
    });
  } catch (e) {
    handleDeleteError(e);
  } finally {
    isDeleting.value = false;
  }
};

onMounted(() => {
  providerStore.fetchProviders();
  void ensureProviderTypesLoaded();
  void loadOperationalStatus();
});
</script>

<template>
  <AppLayout layoutMode="full">
    <template #header>
      <header class="config-header-bar py-4">
        <PageHeader
          :title="t('providers.title')"
          :description="t('providers.description')"
          :icon="Server"
        >
          <!-- The empty state owns the one Add action on a fresh instance; a
               second identical button in the header splits the first step. -->
          <template v-if="providers.length > 0 || isLoading" #actions>
            <Button size="sm" @click="openCreateDialog">
              <Plus class="w-4 h-4" />
              {{ t("providers.addProvider") }}
            </Button>
          </template>
        </PageHeader>
      </header>
    </template>

    <!-- Toolbar band (flush) -->
    <div v-if="providers.length > 0 || isLoading" class="config-toolbar py-3">
      <FilterBar
        :search-placeholder="t('common.searchPlaceholder')"
        :type-filter-options="providerTypes"
        :type-filter-label="t('providers.type')"
        :result-count="sortedProviders.length"
        :total-count="providers.length"
        @search="searchQuery = $event"
        @type-filter="typeFilter = $event"
        @clear-filters="clearFilters"
      >
        <ViewToggle v-model="viewMode" />
      </FilterBar>
    </div>

    <!-- Content area -->
    <div class="config-content">
      <div v-if="isLoading && providers.length === 0" class="h-full animate-fade-in">
        <TableSkeleton />
      </div>
      <div
        v-else-if="providers.length === 0"
        class="h-full flex items-center justify-center animate-fade-in px-6"
      >
        <EmptyState
          :text="t('providers.noProviders')"
          :show-cta="true"
          :cta-text="t('providers.addProvider')"
          @click="openCreateDialog"
        />
      </div>
      <template v-else>
        <!-- Table view (default) -->
        <Table
          v-if="viewMode === 'table'"
          class="table-modern table-sticky-actions"
          container-class="h-full border-0 bg-transparent rounded-none overflow-x-auto"
        >
          <TableHeader class="config-thead">
            <TableRow class="bg-transparent hover:bg-transparent hover:border-l-transparent">
              <TableHead class="w-12" aria-hidden="true"></TableHead>
              <SortableHead
                :label="t('providers.name')"
                sort-key="name"
                :active-field="sortField"
                :active-dir="sortDir"
                @sort="onSort"
              />
              <SortableHead
                :label="t('providers.type')"
                sort-key="type"
                :active-field="sortField"
                :active-dir="sortDir"
                @sort="onSort"
              />
              <TableHead>{{ t("providers.baseUrl") }}</TableHead>
              <TableHead>{{ t("providers.keysColumn") }}</TableHead>
              <TableHead>{{ t("providers.modelsColumn") }}</TableHead>
              <TableHead v-if="showQuotaColumn">{{ t("providers.quotaColumn") }}</TableHead>
              <TableHead>{{ t("providers.circuitColumn") }}</TableHead>
              <TableHead class="w-24 text-right">{{ t("common.actions") }}</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody class="row-stagger">
            <TableRow v-for="provider in sortedProviders" :key="provider.id" class="group">
              <TableCell>
                <BrandMark :icon="providerMark(provider)" :label="provider.name" size="lg" />
              </TableCell>
              <TableCell class="font-medium">
                {{ provider.name }}
              </TableCell>
              <TableCell>
                <div class="flex items-center gap-1.5">
                  <Badge variant="secondary" class="text-[11px] uppercase font-medium">
                    {{ provider.type }}
                  </Badge>
                  <Badge
                    v-if="
                      provider.type === 'gemini' &&
                      provider.provider_metadata?.api_variant === 'interactions'
                    "
                    variant="outline"
                    class="text-[11px] font-medium text-muted-foreground"
                  >
                    {{ t("providers.interactionsBadge") }}
                  </Badge>
                  <ProviderOAuthBadge :provider="provider" />
                </div>
              </TableCell>
              <TableCell>
                <div class="max-w-[280px] overflow-hidden">
                  <span
                    class="font-mono text-xs text-muted-foreground truncate block break-all"
                    :title="provider.base_url || t('labels.default')"
                  >
                    {{ provider.base_url || t("labels.default") }}
                  </span>
                </div>
              </TableCell>
              <TableCell>
                <span
                  v-if="providerKeyCount(provider) === 0"
                  class="inline-flex items-center gap-1.5 text-xs font-medium"
                  :class="
                    providerRequiresKey(provider) ? 'text-status-warning' : 'text-muted-foreground'
                  "
                >
                  <TriangleAlert
                    v-if="providerRequiresKey(provider)"
                    class="size-3.5 shrink-0"
                    aria-hidden="true"
                  />
                  <KeyRound
                    v-else
                    class="size-3.5 shrink-0 text-muted-foreground"
                    aria-hidden="true"
                  />
                  {{
                    t(providerRequiresKey(provider) ? "providers.noKey" : "providers.noKeyNeeded")
                  }}
                </span>
                <span
                  v-else
                  class="inline-flex items-center gap-1.5 font-mono text-xs text-foreground"
                >
                  <KeyRound class="size-3.5 text-muted-foreground" aria-hidden="true" />
                  {{ t("providers.keysCount", providerKeyCount(provider)) }}
                </span>
              </TableCell>
              <TableCell>
                <RouterLink
                  :to="{ path: '/models', query: { provider: provider.name } }"
                  class="inline-flex items-center rounded font-mono text-xs text-primary-ink underline decoration-border underline-offset-4 hover:decoration-current focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                  :aria-label="
                    t('providers.modelCountLinkLabel', {
                      count: modelCounts[provider.name] ?? 0,
                      name: provider.name,
                    })
                  "
                >
                  {{ modelCounts[provider.name] ?? 0 }}
                </RouterLink>
              </TableCell>
              <TableCell v-if="showQuotaColumn">
                <ProviderQuotaSummaryCell :provider="provider" />
              </TableCell>
              <TableCell>
                <ProviderCircuitBadge :provider-name="provider.name" :circuits="circuitStates" />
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
                    :aria-label="t('common.editNamed', { name: provider.name })"
                    @click="openEditDialog(provider)"
                  >
                    <Edit class="w-4 h-4" />
                  </Button>
                  <Button
                    variant="ghost"
                    size="icon"
                    class="h-9 w-9 text-muted-foreground hover:text-destructive hover:bg-destructive/10"
                    :disabled="isLoading"
                    :aria-label="t('common.deleteNamed', { name: provider.name })"
                    @click="openDeleteDialog(provider.name)"
                  >
                    <Trash2 class="w-4 h-4" />
                  </Button>
                </div>
              </TableCell>
            </TableRow>
            <EmptyTableRow
              v-if="sortedProviders.length === 0"
              :colspan="showQuotaColumn ? 9 : 8"
              @clear="clearFilters"
            />
          </TableBody>
        </Table>

        <!-- List view -->
        <div v-else class="config-scroll">
          <EmptyFilterResults v-if="sortedProviders.length === 0" @clear="clearFilters" />
          <div v-if="sortedProviders.length > 0" class="config-list list-stagger">
            <ProviderListItem
              v-for="provider in sortedProviders"
              :key="provider.id"
              :provider="provider"
              :is-loading="isLoading"
              :circuits="circuitStates"
              :model-count="modelCounts[provider.name] ?? 0"
              @edit="openEditDialog(provider)"
              @delete="openDeleteDialog(provider.name)"
            />
          </div>
        </div>
      </template>
    </div>

    <!-- Delete Confirmation Dialog -->
    <ConfirmDialog
      v-model:open="showDeleteDialog"
      :title="t('dialogs.confirmDeleteTitle')"
      :description="t('dialogs.confirmDelete', { name: deletingProviderName })"
      :confirm-text="t('common.delete')"
      :cancel-text="t('common.cancel')"
      :loading="isDeleting"
      @confirm="confirmDelete"
    />

    <!-- Create/Edit Dialog -->
    <ProviderDialog v-model:open="showCreateDialog" :provider="selectedProvider" @saved="onSaved" />
  </AppLayout>
</template>
