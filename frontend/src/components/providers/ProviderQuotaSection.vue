<script setup lang="ts">
import { ChevronDown, ChevronRight, CreditCard, RefreshCw } from "@lucide/vue";
import { computed, onMounted, ref, watch } from "vue";
import { useI18n } from "vue-i18n";
import { Button } from "@/components/ui/button";
import { STORAGE_KEYS } from "@/constants/storageKeys";
import { useProviderTypesStore } from "@/stores/providerTypes";
import { useProviderQuotaStore } from "@/stores/providerQuota";
import { useProviderStore } from "@/stores/providers";
import type { ProviderRead } from "@/types/schemas";
import { supportsProviderQuota } from "./providerQuota";
import ProviderQuotaCard from "./ProviderQuotaCard.vue";

const props = withDefaults(
  defineProps<{
    showManageLink?: boolean;
    hideWhenNoProviders?: boolean;
    collapsible?: boolean;
    forceExpanded?: boolean;
  }>(),
  {
    showManageLink: true,
    hideWhenNoProviders: false,
    collapsible: false,
    forceExpanded: false,
  }
);

const { t } = useI18n();
const providerStore = useProviderStore();
const providerTypesStore = useProviderTypesStore();
const quotaStore = useProviderQuotaStore();

function readStoredExpanded(): boolean {
  if (typeof localStorage === "undefined") return true;
  const raw = localStorage.getItem(STORAGE_KEYS.PROVIDERS_QUOTA_EXPANDED);
  return raw === null ? true : raw === "true";
}

const expanded = ref(props.forceExpanded ? true : props.collapsible ? readStoredExpanded() : true);
const listError = ref(false);
const refreshingAll = ref(false);

watch(
  () => props.forceExpanded,
  (val) => {
    if (val) expanded.value = true;
  }
);

function toggleExpanded() {
  expanded.value = !expanded.value;
  if (props.collapsible && typeof localStorage !== "undefined") {
    localStorage.setItem(STORAGE_KEYS.PROVIDERS_QUOTA_EXPANDED, String(expanded.value));
  }
}

const quotaProviders = computed<ProviderRead[]>(() =>
  providerStore.providers.filter((p) => supportsProviderQuota(p.type, providerTypesStore.types))
);

const shouldRender = computed(
  () => !(props.hideWhenNoProviders && !listError.value && quotaProviders.value.length === 0)
);

const anyLoading = computed(
  () => refreshingAll.value || quotaProviders.value.some((p) => quotaStore.isLoading(p.name))
);

async function loadAll(force = false) {
  listError.value = false;
  try {
    const [providers] = await Promise.all([
      providerStore.fetchProviders(force),
      providerTypesStore.ensureLoaded(),
    ]);
    const targets = providers.filter((p) =>
      supportsProviderQuota(p.type, providerTypesStore.types)
    );
    await Promise.all(targets.map((p) => quotaStore.fetchQuota(p.name, { force, silent: !force })));
  } catch {
    if (providerStore.providers.length === 0) listError.value = true;
  }
}

async function refreshAll() {
  if (refreshingAll.value) return;
  refreshingAll.value = true;
  try {
    await loadAll(true);
  } finally {
    refreshingAll.value = false;
  }
}

onMounted(() => {
  void loadAll();
});
</script>

<template>
  <section
    v-if="shouldRender"
    class="@container flex flex-none flex-col bg-background"
    data-test="provider-quota-section"
    :aria-label="t('providers.quotaSectionTitle')"
  >
    <div class="px-4 py-3.5 sm:px-6" :class="expanded ? 'border-b border-border/60' : ''">
      <div class="flex items-center justify-between gap-3">
        <h2 class="flex min-w-0 items-center gap-2 text-sm font-semibold text-foreground">
          <CreditCard class="size-4 shrink-0 text-muted-foreground" aria-hidden="true" />
          <span class="truncate">{{ t("providers.quotaSectionTitle") }}</span>
          <span
            v-if="quotaProviders.length > 0"
            class="shrink-0 font-mono text-xs font-normal tabular-nums text-muted-foreground"
          >
            {{ quotaProviders.length }}
          </span>
        </h2>

        <div class="ml-auto flex shrink-0 items-center gap-1">
          <Button
            v-if="quotaProviders.length > 0 && expanded"
            variant="ghost"
            size="sm"
            class="h-8 gap-1.5 px-2.5 text-xs text-muted-foreground hover:text-foreground"
            :disabled="anyLoading"
            @click="refreshAll"
          >
            <RefreshCw
              class="size-3.5"
              :class="{ 'animate-spin': anyLoading }"
              aria-hidden="true"
            />
            {{ t("common.refresh") }}
          </Button>
          <Button
            v-if="collapsible"
            variant="ghost"
            size="icon-sm"
            class="size-8 text-muted-foreground hover:text-foreground"
            :aria-expanded="expanded"
            :aria-label="
              expanded ? t('providers.quotaSectionCollapse') : t('providers.quotaSectionExpand')
            "
            :title="
              expanded ? t('providers.quotaSectionCollapse') : t('providers.quotaSectionExpand')
            "
            data-test="quota-collapse-toggle"
            @click="toggleExpanded"
          >
            <ChevronDown v-if="expanded" class="size-4" aria-hidden="true" />
            <ChevronRight v-else class="size-4" aria-hidden="true" />
          </Button>
        </div>
      </div>

      <p v-if="expanded" class="mt-1.5 text-pretty text-xs leading-relaxed text-muted-foreground">
        {{ t("providers.quotaSectionSubtitle") }}
        <span class="hidden sm:inline">{{ t("providers.quotaEstimateDisclaimer") }}</span>
      </p>
    </div>

    <template v-if="expanded">
      <div
        v-if="quotaProviders.length > 0"
        class="overflow-hidden border-b border-border/70 bg-background"
      >
        <div class="quota-grid" data-quota-grid :data-count="quotaProviders.length">
          <ProviderQuotaCard
            v-for="provider in quotaProviders"
            :key="provider.id ?? provider.name"
            :provider="provider"
            :auto-load="false"
            class="quota-grid-cell min-w-0"
          />
        </div>
      </div>

      <div
        v-else
        class="flex flex-wrap items-center justify-between gap-3 border-b border-border/70 px-4 py-4 sm:px-6"
        data-test="provider-quota-empty"
      >
        <p class="max-w-2xl text-pretty text-xs leading-relaxed text-muted-foreground">
          {{ listError ? t("providers.quotaSectionListError") : t("providers.quotaSectionEmpty") }}
        </p>
        <Button
          v-if="listError"
          variant="outline"
          size="sm"
          class="h-8 text-xs"
          @click="loadAll(true)"
        >
          {{ t("common.retry") }}
        </Button>
        <Button v-else-if="showManageLink" variant="outline" size="sm" class="h-8 text-xs" as-child>
          <router-link :to="{ path: '/config/providers' }">
            {{ t("providers.quotaGoToProviders") }}
          </router-link>
        </Button>
      </div>
    </template>
  </section>
</template>

<style scoped>
.quota-grid {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  margin-left: -1px;
  margin-top: -1px;
}

/* Interior hairlines only; outer top/left rules are clipped by the wrapper. */
.quota-grid-cell {
  box-shadow:
    inset 1px 0 0 hsl(var(--border) / 0.55),
    inset 0 1px 0 hsl(var(--border) / 0.55);
}

@container (min-width: 680px) {
  .quota-grid:not([data-count="1"]) {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

/* Odd last card fills the 2-column row instead of leaving a half-empty bay. */
@container (min-width: 680px) and (max-width: 1079.98px) {
  .quota-grid > :last-child:nth-child(odd):not(:only-child) {
    grid-column: 1 / -1;
  }
}

/* 3, 6+ providers form complete 3-column rows; 4 and 5 stay balanced in 2 columns. */
@container (min-width: 1080px) {
  .quota-grid[data-count="3"],
  .quota-grid:has(> :nth-child(6)) {
    grid-template-columns: repeat(3, minmax(0, 1fr));
  }
}
</style>
