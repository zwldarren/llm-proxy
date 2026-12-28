<script setup lang="ts">
import { useI18n } from "vue-i18n";
import { useRoute } from "vue-router";
import { IdCard } from "@lucide/vue";
import AppLayout from "@/components/layout/AppLayout.vue";
import PageHeader from "@/components/common/PageHeader.vue";
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control";

const { t } = useI18n();
const route = useRoute();
const tabs = [
  { name: "account", label: "account.tabProfile" },
  { name: "preferences", label: "account.tabPreferences" },
  { name: "security", label: "account.tabSecurity" },
];
</script>

<template>
  <AppLayout layoutMode="full">
    <template #header>
      <header class="config-header-bar flex items-center justify-between gap-4 py-2 md:py-4">
        <div class="min-w-0 max-md:sr-only">
          <PageHeader
            :title="t('account.title')"
            :description="t('account.description')"
            :icon="IdCard"
          />
        </div>
        <SegmentedControl kind="nav" :aria-label="t('account.tabsLabel')" class="max-md:w-full">
          <SegmentedControlItem
            v-for="tab in tabs"
            :key="tab.name"
            as-child
            :active="route.name === tab.name"
            class="max-md:grow max-md:px-2"
          >
            <RouterLink :to="{ name: tab.name }" tabindex="0">{{ t(tab.label) }}</RouterLink>
          </SegmentedControlItem>
        </SegmentedControl>
      </header>
    </template>

    <div class="config-content overflow-y-auto px-4 pt-5 pb-12 sm:px-6 sm:pt-6">
      <div class="w-full max-w-5xl">
        <slot />
      </div>
    </div>
  </AppLayout>
</template>
