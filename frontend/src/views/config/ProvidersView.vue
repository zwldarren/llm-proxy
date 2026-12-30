<script setup lang="ts">
import { Edit, KeyRound, Plus, Server, Trash2, TriangleAlert } from "@lucide/vue";
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from "vue";
import { useI18n } from "vue-i18n";
import { useRoute } from "vue-router";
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
import ProviderQuotaSection from "@/components/providers/ProviderQuotaSection.vue";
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
import { circuitBreakerApi } from "@/services/api/config";
import { STORAGE_KEYS } from "@/constants/storageKeys";
import type { ProviderRead } from "@/types/schemas";

defineOptions({ name: "ProvidersView" });

const { t } = useI18n();
const { handleDeleteError } = useErrorHandler();
const providerStore = useProviderStore();
const modelStore = useModelStore();
const { typeOptions, providerMark, ensureLoaded: ensureProviderTypesLoaded } = useProviderTypes();

const route = useRoute();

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

const quotaTargetName = computed(() => {
  const q = route.query?.quota;
  return typeof q === "string" && q.trim() ? q.trim() : "";
});

let quotaScrollTimers: ReturnType<typeof setTimeout>[] = [];

function clearQuotaScrollTimers() {
  for (const timer of quotaScrollTimers) clearTimeout(timer);
  quotaScrollTimers = [];
}

onBeforeUnmount(clearQuotaScrollTimers);

function findQuotaTarget(): HTMLElement | null {
  if (!quotaTargetName.value) return null;
  return document.querySelector<HTMLElement>(
    `[data-provider-quota="${CSS.escape ? CSS.escape(quotaTargetName.value) : quotaTargetName.value}"]`
  );
}

async function scrollToQuotaAnchor() {
  if (route.hash !== "#plans-quota" && !quotaTargetName.value) return;
  if (isLoading.value) return;
  clearQuotaScrollTimers();
  await nextTick();
  const target = findQuotaTarget();
  (target ?? document.getElementById("plans-quota"))?.scrollIntoView?.({ block: "start" });
  if (!target) return;

  target.classList.add("anchor-target-flash");
  quotaScrollTimers.push(setTimeout(() => target.classList.remove("anchor-target-flash"), 1600));
  // Quota fetches grow card heights after mount (and html uses smooth scroll),
  // which cancels or outgrows the first scroll on a cold deep link.
  for (const delay of [600, 1500]) {
    quotaScrollTimers.push(
      setTimeout(() => findQuotaTarget()?.scrollIntoView?.({ block: "start" }), delay)
    );
  }
}

onMounted(() => {
  providerStore.fetchProviders();
  void ensureProviderTypesLoaded();
  void loadOperationalStatus();
});

watch(
  () => [route.hash, route.query?.quota, isLoading.value] as const,
  () => {
    void scrollToQuotaAnchor();
  },
  { immediate: true }
);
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

    <!-- Content area: one continuous flush console surface -->
    <div class="config-content">
      <div v-if="isLoading && providers.length === 0" class="h-full animate-fade-in">
        <TableSkeleton />
      </div>
      <div v-else class="config-scroll flex flex-col">
        <ProviderQuotaSection
          id="plans-quota"
          class="flex-none"
          :show-manage-link="false"
          hide-when-no-providers
          collapsible
          :force-expanded="route.hash === '#plans-quota' || Boolean(quotaTargetName)"
        />

        <div
          v-if="providers.length === 0"
          class="flex flex-1 items-center justify-center px-6 py-12 animate-fade-in"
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
            class="table-modern"
            container-class="flex-none overflow-x-auto rounded-none border-0 bg-transparent"
          >
            <TableHeader class="config-thead">
              <TableRow class="bg-transparent hover:bg-transparent">
                <SortableHead
                  :label="t('providers.name')"
                  sort-key="name"
                  :active-field="sortField"
                  :active-dir="sortDir"
                  width-class="min-w-[200px]"
                  button-class="pl-11 pr-2 sm:pl-[68px]"
                  @sort="onSort"
                />
                <SortableHead
                  :label="t('providers.type')"
                  sort-key="type"
                  :active-field="sortField"
                  :active-dir="sortDir"
                  @sort="onSort"
                />
                <TableHead class="px-3">{{ t("providers.baseUrl") }}</TableHead>
                <TableHead class="px-3">{{ t("providers.keysColumn") }}</TableHead>
                <TableHead class="px-3 text-right">{{ t("providers.modelsColumn") }}</TableHead>
                <TableHead class="px-3">{{ t("providers.circuitColumn") }}</TableHead>
                <TableHead class="px-3 pr-4 text-right sm:pr-6">{{
                  t("common.actions")
                }}</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody class="row-stagger">
              <TableRow
                v-for="provider in sortedProviders"
                :key="provider.id"
                class="group"
                :class="{ 'opacity-70': provider.enabled === false }"
              >
                <TableCell class="pr-3 pl-4 sm:pl-6">
                  <div class="flex items-center gap-3">
                    <BrandMark :icon="providerMark(provider)" :label="provider.name" size="md" />
                    <span
                      class="max-w-56 truncate font-medium text-foreground"
                      :title="provider.name"
                    >
                      {{ provider.name }}
                    </span>
                  </div>
                </TableCell>
                <TableCell class="px-3">
                  <div class="flex items-center gap-1.5">
                    <span class="font-mono text-xs text-muted-foreground">
                      {{ provider.type }}
                    </span>
                    <Badge
                      v-if="
                        provider.type === 'gemini' &&
                        provider.provider_metadata?.api_variant === 'interactions'
                      "
                      variant="outline"
                      class="px-1.5 py-0 text-[11px] font-medium text-muted-foreground"
                    >
                      {{ t("providers.interactionsBadge") }}
                    </Badge>
                    <ProviderOAuthBadge :provider="provider" />
                    <Badge
                      v-if="provider.enabled === false"
                      variant="secondary"
                      class="px-1.5 py-0 text-[11px] font-medium text-muted-foreground"
                    >
                      {{ t("providers.inactive") }}
                    </Badge>
                  </div>
                </TableCell>
                <TableCell class="px-3">
                  <span
                    class="block max-w-[220px] truncate font-mono text-xs text-muted-foreground xl:max-w-[280px]"
                    :title="provider.base_url || t('labels.default')"
                  >
                    {{ provider.base_url || t("labels.default") }}
                  </span>
                </TableCell>
                <TableCell class="px-3">
                  <span
                    v-if="providerKeyCount(provider) === 0"
                    class="inline-flex items-center gap-1.5 text-xs font-medium"
                    :class="
                      providerRequiresKey(provider)
                        ? 'text-status-warning'
                        : 'text-muted-foreground'
                    "
                  >
                    <TriangleAlert
                      v-if="providerRequiresKey(provider)"
                      class="size-3.5 shrink-0"
                      aria-hidden="true"
                    />
                    <KeyRound
                      v-else
                      class="size-3.5 shrink-0 text-muted-foreground/70"
                      aria-hidden="true"
                    />
                    {{
                      t(providerRequiresKey(provider) ? "providers.noKey" : "providers.noKeyNeeded")
                    }}
                  </span>
                  <span
                    v-else
                    class="inline-flex items-center gap-1.5 text-xs tabular-nums text-foreground"
                  >
                    <KeyRound
                      class="size-3.5 shrink-0 text-muted-foreground/70"
                      aria-hidden="true"
                    />
                    {{ t("providers.keysCount", providerKeyCount(provider)) }}
                  </span>
                </TableCell>
                <TableCell class="px-3 text-right">
                  <RouterLink
                    :to="{ path: '/models', query: { provider: provider.name } }"
                    class="inline-flex items-center rounded font-mono text-xs tabular-nums text-primary-ink underline decoration-border underline-offset-4 hover:decoration-current focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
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
                <TableCell class="px-3">
                  <ProviderCircuitBadge :provider-name="provider.name" :circuits="circuitStates" />
                </TableCell>
                <TableCell class="px-3 pr-4 text-right sm:pr-6">
                  <div
                    class="flex items-center justify-end gap-1 opacity-100 transition-opacity [@media(hover:hover)]:opacity-0 [@media(hover:hover)]:group-hover:opacity-100 [@media(hover:hover)]:group-focus-within:opacity-100"
                  >
                    <Button
                      variant="ghost"
                      size="icon-sm"
                      :disabled="isLoading"
                      :aria-label="t('common.editNamed', { name: provider.name })"
                      @click="openEditDialog(provider)"
                    >
                      <Edit class="size-4" />
                    </Button>
                    <Button
                      variant="ghost"
                      size="icon-sm"
                      class="text-muted-foreground hover:bg-destructive/10 hover:text-destructive"
                      :disabled="isLoading"
                      :aria-label="t('common.deleteNamed', { name: provider.name })"
                      @click="openDeleteDialog(provider.name)"
                    >
                      <Trash2 class="size-4" />
                    </Button>
                  </div>
                </TableCell>
              </TableRow>
              <EmptyTableRow
                v-if="sortedProviders.length === 0"
                :colspan="7"
                @clear="clearFilters"
              />
            </TableBody>
          </Table>

          <!-- List view -->
          <div v-else class="min-h-0 flex-1">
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
