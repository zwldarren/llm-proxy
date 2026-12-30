<script setup lang="ts">
import { Clock, CreditCard, OctagonAlert, RefreshCw, TriangleAlert } from "@lucide/vue";
import { computed, onMounted, ref } from "vue";
import { useI18n } from "vue-i18n";
import BrandMark from "@/components/common/BrandMark.vue";
import { Button } from "@/components/ui/button";
import { useProviderTypesStore } from "@/stores/providerTypes";
import { useProviderQuotaStore } from "@/stores/providerQuota";
import { useProviderStore } from "@/stores/providers";
import type { ProviderQuotaRead, ProviderQuotaWindow, ProviderRead } from "@/types/schemas";
import { providerIcon } from "@/utils/icons";
import {
  formatQuotaMoney,
  quotaRemainingTone,
  supportsProviderQuota,
  balanceLabel,
  windowLabel,
  windowRemainingPercent,
  windowShortLabel,
  type QuotaTone,
} from "./providerQuota";

const { t } = useI18n();
const providerStore = useProviderStore();
const providerTypesStore = useProviderTypesStore();
const quotaStore = useProviderQuotaStore();

const listSettled = ref(providerStore.ready || providerStore.providers.length > 0);
const refreshingAll = ref(false);

const quotaProviders = computed<ProviderRead[]>(() =>
  providerStore.providers.filter((p) => supportsProviderQuota(p.type, providerTypesStore.types))
);

// Hide the strip only when loading has settled and no configured provider supports quota.
const showStrip = computed(() => listSettled.value && quotaProviders.value.length > 0);

const refreshing = computed(
  () => refreshingAll.value || quotaProviders.value.some((p) => quotaStore.isLoading(p.name))
);

const DETAILS_TARGET = { path: "/config/providers", hash: "#plans-quota" } as const;

function isBadStatus(q: ProviderQuotaRead): boolean {
  return (
    q.available === false ||
    q.status === "unavailable" ||
    q.status === "error" ||
    q.status === "not_configured"
  );
}

function topRemainingWindow(q: ProviderQuotaRead): {
  window: ProviderQuotaWindow;
  remaining: number;
} | null {
  let best: { window: ProviderQuotaWindow; remaining: number } | null = null;
  for (const w of q.windows ?? []) {
    const remaining = windowRemainingPercent(w);
    if (remaining !== null && (!best || remaining < best.remaining)) {
      best = { window: w, remaining };
    }
  }
  return best;
}

function chipTarget(name: string) {
  return { path: "/config/providers", hash: "#plans-quota", query: { quota: name } };
}

function chipSummary(name: string): {
  kind: "loading" | "percent" | "balance" | "unavailable";
  text: string;
  windowTag: string;
  stale: boolean;
  tone: QuotaTone;
  className: string;
  title: string;
} {
  const provider = providerStore.providers.find((p) => p.name === name);
  const q = quotaStore.quotaByProvider[name] ?? null;
  const loading = quotaStore.loadingByProvider[name] === true;
  const stale = q?.stale === true;

  if (q && !isBadStatus(q)) {
    const top = topRemainingWindow(q);
    if (top) {
      const percent = Math.round(top.remaining);
      const tone = quotaRemainingTone(percent, top.window.status);
      const cls =
        tone === "error"
          ? "text-status-error"
          : tone === "warning"
            ? "text-status-warning"
            : "text-foreground";
      const tag = windowShortLabel(top.window, t);
      const staleSuffix = stale ? ` · ${t("providers.quotaStateStale")}` : "";
      return {
        kind: "percent",
        text: t("providers.quotaRemainingPercent", { percent }),
        windowTag: tag,
        stale,
        tone,
        className: `font-mono tabular-nums ${cls}`,
        title: `${provider?.name ?? name} · ${windowLabel(top.window, t)}: ${percent}%${staleSuffix}`,
      };
    }
    const balance = (q.balances ?? []).find((b) => b.amount !== null && b.amount !== undefined);
    if (balance) {
      const formatted = formatQuotaMoney(balance.amount, balance.currency);
      const staleSuffix = stale ? ` · ${t("providers.quotaStateStale")}` : "";
      return {
        kind: "balance",
        text: formatted,
        windowTag: "",
        stale,
        tone: "normal",
        className: "font-mono tabular-nums text-foreground",
        title: `${provider?.name ?? name} · ${balanceLabel(balance, t)}: ${formatted}${staleSuffix}`,
      };
    }
  }

  if (!q && loading) {
    return {
      kind: "loading",
      text: "…",
      windowTag: "",
      stale: false,
      tone: "muted",
      className: "font-mono text-muted-foreground",
      title: `${provider?.name ?? name} · ${t("common.loading")}`,
    };
  }

  const statusLabel =
    q?.status === "not_configured"
      ? t("providers.quotaStateNotConfigured")
      : t("providers.quotaStateUnavailable");
  return {
    kind: "unavailable",
    text: statusLabel,
    windowTag: "",
    stale,
    tone: "muted",
    className: "text-muted-foreground",
    title: `${provider?.name ?? name} · ${statusLabel}`,
  };
}

function brandIcon(p: ProviderRead) {
  return providerIcon({ name: p.name, type: p.type, iconUrl: p.icon_url });
}

async function loadInitial() {
  await Promise.allSettled([providerStore.fetchProviders(), providerTypesStore.ensureLoaded()]);
  listSettled.value = true;
  await Promise.all(
    quotaProviders.value.map((p) =>
      quotaStore.fetchQuota(p.name, { silent: true }).catch(() => null)
    )
  );
}

async function refreshAll() {
  if (refreshingAll.value) return;
  refreshingAll.value = true;
  try {
    await Promise.all(
      quotaProviders.value.map((p) =>
        quotaStore.fetchQuota(p.name, { force: true, silent: true }).catch(() => null)
      )
    );
  } finally {
    refreshingAll.value = false;
  }
}

onMounted(() => {
  void loadInitial();
});
</script>

<template>
  <div
    v-if="showStrip"
    class="flex flex-wrap items-center gap-x-4 gap-y-2 rounded-xl border border-border/60 bg-card/60 px-3.5 py-2.5 text-xs"
    data-test="provider-quota-summary-strip"
    :aria-label="t('providers.quotaSectionTitle')"
  >
    <span class="inline-flex shrink-0 items-center gap-1.5 font-medium text-foreground">
      <CreditCard class="size-3.5 text-muted-foreground" aria-hidden="true" />
      {{ t("providers.quotaSectionTitle") }}
    </span>

    <div class="flex min-w-0 flex-1 flex-wrap items-center gap-x-1 gap-y-1">
      <RouterLink
        v-for="p in quotaProviders"
        :key="p.id ?? p.name"
        :to="chipTarget(p.name)"
        :title="chipSummary(p.name).title"
        class="inline-flex items-center gap-1.5 rounded-md px-1.5 py-0.5 whitespace-nowrap text-foreground transition-colors hover:bg-muted/60 focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-none max-sm:min-h-11"
        :data-quota-chip="p.name"
      >
        <BrandMark :icon="brandIcon(p)" :label="p.name" size="xs" />
        <span class="max-w-28 truncate font-medium">{{ p.name }}</span>
        <span
          v-if="chipSummary(p.name).windowTag"
          class="font-mono text-[11px] text-muted-foreground"
        >
          {{ chipSummary(p.name).windowTag }}
        </span>
        <OctagonAlert
          v-if="chipSummary(p.name).tone === 'error'"
          class="size-3 shrink-0 text-status-error"
          aria-hidden="true"
        />
        <TriangleAlert
          v-else-if="chipSummary(p.name).tone === 'warning'"
          class="size-3 shrink-0 text-status-warning"
          aria-hidden="true"
        />
        <span :class="chipSummary(p.name).className" :data-chip-state="chipSummary(p.name).kind">
          {{ chipSummary(p.name).text }}
        </span>
        <span
          v-if="chipSummary(p.name).stale"
          class="inline-flex items-center gap-0.5 rounded-full bg-status-warning/15 px-1.5 py-0 text-[11px] text-status-warning"
          data-chip-stale
        >
          <Clock class="size-2.5 shrink-0" aria-hidden="true" />
          {{ t("providers.quotaStateStale") }}
        </span>
      </RouterLink>
    </div>

    <div class="ml-auto flex shrink-0 items-center gap-1.5">
      <Button
        variant="ghost"
        size="icon-sm"
        class="h-8 w-8 text-muted-foreground hover:text-foreground max-sm:size-11"
        :disabled="refreshing"
        :aria-label="t('common.refresh')"
        :title="t('common.refresh')"
        data-test="strip-refresh"
        @click="refreshAll"
      >
        <RefreshCw class="size-3.5" :class="{ 'animate-spin': refreshing }" aria-hidden="true" />
      </Button>
      <RouterLink
        :to="DETAILS_TARGET"
        class="inline-flex items-center gap-1 rounded px-1.5 font-medium text-primary-ink hover:underline focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-none max-sm:min-h-11"
        data-test="strip-details-link"
      >
        <span>{{ t("providers.quotaStripDetails") }}</span>
        <span aria-hidden="true">→</span>
      </RouterLink>
    </div>
  </div>
</template>
