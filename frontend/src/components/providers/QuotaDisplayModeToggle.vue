<script setup lang="ts">
import { useI18n } from "vue-i18n";
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control";
import { useProviderQuotaStore } from "@/stores/providerQuota";

withDefaults(
  defineProps<{
    size?: "sm" | "md" | "toolbar";
  }>(),
  { size: "sm" }
);

const { t } = useI18n();
const quotaStore = useProviderQuotaStore();
</script>

<template>
  <SegmentedControl
    :size="size"
    kind="toggle"
    :aria-label="t('providers.quotaModeToggleLabel')"
    data-test="quota-mode-toggle"
  >
    <SegmentedControlItem
      :active="quotaStore.displayMode === 'used'"
      data-test="quota-mode-used"
      @click="quotaStore.setDisplayMode('used')"
    >
      {{ t("providers.quotaModeUsed") }}
    </SegmentedControlItem>
    <SegmentedControlItem
      :active="quotaStore.displayMode === 'remaining'"
      data-test="quota-mode-remaining"
      @click="quotaStore.setDisplayMode('remaining')"
    >
      {{ t("providers.quotaModeRemaining") }}
    </SegmentedControlItem>
  </SegmentedControl>
</template>
