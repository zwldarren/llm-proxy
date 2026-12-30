<script setup lang="ts">
import { ExternalLink, RefreshCw } from "@lucide/vue";
import { computed, onMounted, ref } from "vue";
import { useI18n } from "vue-i18n";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Skeleton } from "@/components/ui/skeleton";
import { useProviderTypesStore } from "@/stores/providerTypes";
import { useProviderQuotaStore } from "@/stores/providerQuota";
import type { ProviderRead } from "@/types/schemas";
import { compactQuotaLines, supportsProviderQuota, type QuotaTone } from "./providerQuota";
import ProviderQuotaPanel from "./ProviderQuotaPanel.vue";

const props = withDefaults(
  defineProps<{
    provider: ProviderRead;
    layout?: "cell" | "inline";
  }>(),
  { layout: "cell" }
);

const { t } = useI18n();
const typeStore = useProviderTypesStore();
const quotaStore = useProviderQuotaStore();

const dialogOpen = ref(false);

const enabled = computed(() => supportsProviderQuota(props.provider.type, typeStore.types));

const quota = computed(() => quotaStore.getQuota(props.provider.name));
const loading = computed(() => quotaStore.isLoading(props.provider.name));

const lines = computed(() => compactQuotaLines(quota.value, t));

const fallbackLabel = computed(() => {
  const q = quota.value;
  if (!q) return "";
  if (q.code === "no_subscription") return t("providers.quotaNoSubscriptionShort");
  if (q.code === "companion_required" || q.status === "web_only") {
    return t("providers.quotaWebOnlyShort");
  }
  if (q.code === "credits_requires_management_key") return t("providers.quotaKeyOnlyShort");
  if (q.status === "not_configured") return t("providers.quotaNotConfiguredShort");
  return t("providers.quotaUnavailableShort");
});

const hasQuota = computed(() => !!quota.value?.supported);

const toneClass: Record<QuotaTone, string> = {
  normal: "text-foreground",
  warning: "text-status-warning",
  error: "text-status-error",
  muted: "text-muted-foreground",
};

function openDialog() {
  dialogOpen.value = true;
  void quotaStore.fetchQuota(props.provider.name);
}

onMounted(() => {
  if (enabled.value) {
    // Best-effort background read: never block or toast on the Providers page.
    void quotaStore.fetchQuota(props.provider.name, { silent: true });
  }
});
</script>

<template>
  <template v-if="enabled">
    <button
      type="button"
      class="group/quota rounded-md text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
      :class="
        layout === 'cell'
          ? 'inline-flex min-w-[7.5rem] flex-col gap-0.5 py-0.5 pr-2'
          : 'inline-flex items-center gap-1.5 text-data-xs'
      "
      :aria-label="t('providers.quotaViewLabel', { name: provider.name })"
      :title="quota?.message || t('providers.quotaViewLabel', { name: provider.name })"
      @click.stop="openDialog"
    >
      <Skeleton v-if="loading && !quota" class="h-4 w-24" />

      <template v-else-if="hasQuota || lines.length > 0">
        <template v-for="(line, index) in lines" :key="index">
          <span
            v-if="index > 0 && layout === 'inline'"
            class="text-muted-foreground/60"
            aria-hidden="true"
            >·</span
          >
          <span
            :class="[
              line.kind === 'estimate' ? 'text-[11px]' : 'text-data-xs',
              line.kind === 'estimate' && line.tone === 'normal'
                ? 'text-muted-foreground'
                : toneClass[line.tone],
              index === 0 && line.kind !== 'estimate' && layout === 'cell' ? 'font-medium' : '',
            ]"
          >
            {{ line.text }}
          </span>
        </template>
        <span
          v-if="quota?.plan_name && layout === 'cell'"
          class="truncate text-[10px] text-muted-foreground"
        >
          {{ quota.plan_name }}
        </span>
      </template>

      <span
        v-else-if="quota"
        class="inline-flex items-center gap-1 text-xs text-muted-foreground group-hover/quota:text-foreground"
        :class="{
          'text-status-warning':
            quota.code === 'no_subscription' || quota.status === 'not_configured',
        }"
      >
        {{ fallbackLabel }}
        <ExternalLink
          v-if="quota.status === 'web_only' || quota.code === 'companion_required'"
          class="h-3 w-3 opacity-70"
          aria-hidden="true"
        />
      </span>

      <span
        v-else
        class="inline-flex items-center gap-1 text-xs text-muted-foreground group-hover/quota:text-foreground"
      >
        <RefreshCw class="h-3 w-3" aria-hidden="true" />
        {{ t("providers.quotaLoadShort") }}
      </span>
    </button>

    <Dialog :open="dialogOpen" @update:open="dialogOpen = $event">
      <DialogContent size="lg" scroll>
        <DialogHeader>
          <DialogTitle class="flex items-center gap-2">
            {{ t("providers.quotaTitle") }}
            <span class="font-mono text-sm font-normal text-muted-foreground">
              {{ provider.name }}
            </span>
          </DialogTitle>
          <DialogDescription>
            {{ t("providers.quotaDialogDescription") }}
          </DialogDescription>
        </DialogHeader>
        <div v-if="dialogOpen" class="overflow-y-auto pr-1">
          <ProviderQuotaPanel :provider="provider" :auto-load="false" />
        </div>
      </DialogContent>
    </Dialog>
  </template>
</template>
