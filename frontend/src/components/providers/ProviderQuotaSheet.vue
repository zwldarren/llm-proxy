<script setup lang="ts">
import { CreditCard, OctagonAlert, RefreshCw, TriangleAlert } from "@lucide/vue";
import { computed, ref, watch } from "vue";
import { useI18n } from "vue-i18n";
import BrandMark from "@/components/common/BrandMark.vue";
import { Button } from "@/components/ui/button";
import { Sheet, SheetContent, SheetHeader } from "@/components/ui/sheet";
import { SELECTED_CLASS } from "@/lib/controlMetric";
import { useProviderQuotaStore } from "@/stores/providerQuota";
import type { ProviderRead } from "@/types/schemas";
import { providerIcon } from "@/utils/icons";
import ProviderQuotaCard from "./ProviderQuotaCard.vue";
import QuotaDisplayModeToggle from "./QuotaDisplayModeToggle.vue";
import {
  formatQuotaMoney,
  isQuotaBadStatus,
  primaryQuotaWindow,
  providerQuotaAttentionLevel,
  visibleQuotaBalances,
} from "./providerQuota";

const props = withDefaults(
  defineProps<{
    providers: ProviderRead[];
    selectedProviderName?: string | null;
  }>(),
  { selectedProviderName: null }
);

const open = defineModel<boolean>("open", { default: false });

const emit = defineEmits<{
  "update:selectedProviderName": [name: string];
}>();

const { t } = useI18n();
const quotaStore = useProviderQuotaStore();
const refreshingAll = ref(false);

const activeProvider = computed<ProviderRead | null>(() => {
  if (props.providers.length === 0) return null;
  if (props.selectedProviderName) {
    const match = props.providers.find((p) => p.name === props.selectedProviderName);
    if (match) return match;
  }
  return props.providers[0] ?? null;
});

watch(
  [open, () => props.providers, () => props.selectedProviderName],
  ([isOpen, list]) => {
    if (!isOpen || list.length === 0) return;
    if (!props.selectedProviderName || !list.some((p) => p.name === props.selectedProviderName)) {
      const first = list[0];
      if (first) emit("update:selectedProviderName", first.name);
    }
  },
  { immediate: true }
);

const anyLoading = computed(
  () => refreshingAll.value || props.providers.some((p) => quotaStore.isLoading(p.name))
);

function selectProvider(name: string) {
  emit("update:selectedProviderName", name);
}

function brandMark(provider: ProviderRead) {
  return providerIcon({
    type: provider.type,
    name: provider.name,
    iconUrl: provider.icon_url,
  });
}

function pillMeta(provider: ProviderRead): {
  text: string;
  attention: "error" | "warning" | "normal";
} {
  const q = quotaStore.getQuota(provider.name);
  const err = Boolean(quotaStore.errorByProvider[provider.name]);
  const attention = providerQuotaAttentionLevel(q, err);
  if (!q) return { text: quotaStore.isLoading(provider.name) ? "…" : "", attention };
  if (!isQuotaBadStatus(q)) {
    const top = primaryQuotaWindow(q);
    const balances = visibleQuotaBalances(q.balances ?? [], q.windows ?? []);
    const primaryBalance = balances.find((b) => b.id === "balance" && b.amount != null) ?? null;
    if (top && (!primaryBalance || attention !== "normal")) {
      const pct =
        quotaStore.displayMode === "used"
          ? (top.window.used_percent ?? 100 - top.remaining)
          : top.remaining;
      return { text: `${Math.round(pct)}%`, attention };
    }
    const bal = primaryBalance ?? balances.find((b) => b.amount != null) ?? null;
    if (bal) return { text: formatQuotaMoney(bal.amount, bal.currency), attention };
  }
  return { text: "", attention };
}

async function refreshAll() {
  if (refreshingAll.value || props.providers.length === 0) return;
  refreshingAll.value = true;
  try {
    await Promise.all(
      props.providers.map((p) => quotaStore.fetchQuota(p.name, { force: true, silent: false }))
    );
  } finally {
    refreshingAll.value = false;
  }
}
</script>

<template>
  <Sheet v-model:open="open">
    <SheetContent side="right" size="lg" data-test="provider-quota-sheet">
      <SheetHeader
        :icon="CreditCard"
        :title="t('providers.quotaSectionTitle')"
        :description="t('providers.quotaSectionSubtitle')"
      >
        <template v-if="providers.length > 0" #actions>
          <Button
            variant="ghost"
            size="sm"
            class="h-8 gap-1.5 px-2.5 text-xs text-muted-foreground hover:text-foreground"
            :disabled="anyLoading"
            data-test="quota-sheet-refresh-all"
            @click="refreshAll"
          >
            <RefreshCw
              class="size-3.5"
              :class="{ 'animate-spin': anyLoading }"
              aria-hidden="true"
            />
            {{ providers.length > 1 ? t("providers.quotaRefreshAll") : t("common.refresh") }}
          </Button>
        </template>
      </SheetHeader>

      <!-- Display mode toolbar: Used / Remaining + time-tick legend -->
      <div
        v-if="providers.length > 0"
        class="flex flex-none flex-wrap items-center justify-between gap-x-4 gap-y-2 border-b border-border/60 bg-background/60 px-4 py-2.5 sm:px-6"
        data-test="quota-display-toolbar"
      >
        <QuotaDisplayModeToggle size="sm" />
        <span
          class="inline-flex items-center gap-1.5 text-[11px] text-muted-foreground"
          :title="t('providers.quotaPaceTickHint')"
          data-test="quota-pace-legend"
        >
          <span
            class="relative inline-block h-1.5 w-9 rounded-full bg-muted-foreground/25"
            aria-hidden="true"
          >
            <span
              class="absolute inset-y-0 left-0 rounded-full bg-primary"
              :class="quotaStore.displayMode === 'used' ? 'w-2/5' : 'w-3/5'"
            />
            <span
              class="absolute top-1/2 h-3 w-[2px] -translate-x-1/2 -translate-y-1/2 rounded-full bg-foreground/85 ring-1 ring-background"
              :style="{ left: quotaStore.displayMode === 'used' ? '60%' : '40%' }"
            />
          </span>
          <span>{{
            quotaStore.displayMode === "used"
              ? t("providers.quotaPaceTickUsed")
              : t("providers.quotaPaceTickRemaining")
          }}</span>
        </span>
      </div>

      <!-- Provider switcher when multiple quota-capable providers exist -->
      <div
        v-if="providers.length > 1"
        class="flex-none border-b border-border/60 bg-background/60 px-4 py-2.5 sm:px-6"
        role="tablist"
        :aria-label="t('providers.quotaSectionTitle')"
        data-test="quota-provider-switcher"
      >
        <div class="flex flex-wrap items-center gap-1.5">
          <button
            v-for="provider in providers"
            :key="provider.id ?? provider.name"
            type="button"
            role="tab"
            :aria-selected="activeProvider?.name === provider.name"
            :data-quota-tab="provider.name"
            class="inline-flex cursor-pointer items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            :class="
              activeProvider?.name === provider.name
                ? SELECTED_CLASS
                : 'border-border/60 bg-muted/25 text-muted-foreground hover:border-border hover:text-foreground'
            "
            @click="selectProvider(provider.name)"
          >
            <BrandMark :icon="brandMark(provider)" :label="provider.name" size="xs" />
            <span class="max-w-32 truncate">{{ provider.name }}</span>
            <OctagonAlert
              v-if="pillMeta(provider).attention === 'error'"
              class="size-3 shrink-0 text-status-error"
              aria-hidden="true"
            />
            <TriangleAlert
              v-else-if="pillMeta(provider).attention === 'warning'"
              class="size-3 shrink-0 text-status-warning"
              aria-hidden="true"
            />
            <span
              v-if="pillMeta(provider).text"
              class="font-mono text-[11px] tabular-nums"
              :class="
                pillMeta(provider).attention === 'error'
                  ? 'text-status-error'
                  : pillMeta(provider).attention === 'warning'
                    ? 'text-status-warning'
                    : 'text-muted-foreground'
              "
            >
              {{ pillMeta(provider).text }}
            </span>
          </button>
        </div>
      </div>

      <!-- Active provider detail -->
      <div class="flex-1 overflow-y-auto px-4 py-4 sm:px-6">
        <ProviderQuotaCard
          v-if="activeProvider"
          :key="activeProvider.name"
          :provider="activeProvider"
          :auto-load="true"
          :show-refresh="providers.length > 1"
          :display-mode="quotaStore.displayMode"
        />
        <p
          v-else
          class="py-10 text-center text-sm text-muted-foreground"
          data-test="quota-sheet-empty"
        >
          {{ t("providers.quotaNoTrackedProviders") }}
        </p>
      </div>
    </SheetContent>
  </Sheet>
</template>
