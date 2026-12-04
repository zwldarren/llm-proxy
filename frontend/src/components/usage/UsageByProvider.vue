<script setup lang="ts">
import { ArrowDown, ChevronRight, Database } from "@lucide/vue";
import { computed, ref } from "vue";
import { useI18n } from "vue-i18n";
import { RouterLink } from "vue-router";
import FlightCard from "@/components/common/FlightCard.vue";
import PanelHeader from "@/components/common/PanelHeader.vue";
import BrandMark from "@/components/common/BrandMark.vue";
import { ScrollArea } from "@/components/ui/scroll-area";
import { formatCostWithPrecision, formatNumberWithSuffix } from "@/utils/format";
import { providerIcon } from "@/utils/icons";

interface Props {
  byProvider: Array<{
    provider: string;
    requests: number;
    cost: number;
    input_tokens: number;
    output_tokens: number;
  }>;
}

const props = defineProps<Props>();
const { t } = useI18n();

type SortBy = "requests" | "cost";
const sortBy = ref<SortBy>("requests");

const sortedProviders = computed(() => {
  const result = [...(props.byProvider ?? [])];

  if (sortBy.value === "cost") {
    result.sort((a, b) => b.cost - a.cost || b.requests - a.requests);
    return result;
  }

  result.sort((a, b) => b.requests - a.requests || b.cost - a.cost);
  return result;
});

const totalRequests = computed(() => {
  return sortedProviders.value.reduce((sum, item) => sum + item.requests, 0);
});

// Calculate share percentage
const getShare = (requests: number): string => {
  if (totalRequests.value === 0) return "0.0";
  return ((requests / totalRequests.value) * 100).toFixed(1);
};
</script>

<template>
  <FlightCard class="flex flex-col overflow-hidden">
    <PanelHeader
      :icon="Database"
      icon-class="text-action-blue"
      :title="t('home.byProvider')"
      height="inline"
    />

    <div class="flex-1 min-h-0 flex flex-col">
      <!-- Interactive Column Headers (Table Style Click-to-Sort) -->
      <div
        v-if="sortedProviders.length > 0"
        class="flex items-center justify-between px-4 sm:px-5 py-1.5 border-b border-border/45 bg-muted/15 text-xs text-muted-foreground font-medium select-none"
      >
        <div class="flex items-center gap-2 flex-1">
          <span>#</span>
          <span>{{ t("labels.provider") }}</span>
        </div>
        <div class="flex items-center gap-6 shrink-0 font-sans pr-4">
          <button
            class="hover:text-foreground transition-colors flex items-center gap-0.5 min-h-6 px-1 -mx-1 rounded cursor-pointer focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-none"
            :class="{ 'text-foreground font-semibold': sortBy === 'requests' }"
            @click="sortBy = 'requests'"
          >
            {{ t("home.totalRequests") }}
            <ArrowDown v-if="sortBy === 'requests'" class="w-3.5 h-3.5 text-action-blue" />
          </button>
          <button
            class="hover:text-foreground transition-colors flex items-center gap-0.5 min-h-6 px-1 -mx-1 rounded cursor-pointer focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-none w-20 justify-end"
            :class="{ 'text-foreground font-semibold': sortBy === 'cost' }"
            @click="sortBy = 'cost'"
          >
            {{ t("home.costUsd") }}
            <ArrowDown v-if="sortBy === 'cost'" class="w-3.5 h-3.5 text-action-blue" />
          </button>
        </div>
      </div>

      <ScrollArea
        class="w-full"
        :class="sortedProviders.length > 0 ? 'h-90 lg:flex-1 lg:min-h-0' : ''"
      >
        <div v-if="sortedProviders.length > 0" class="px-3 sm:px-4 py-2 space-y-1">
          <RouterLink
            v-for="(item, index) in sortedProviders"
            :key="item.provider"
            :to="{ path: '/logs', query: { tab: 'proxy', provider: item.provider } }"
            :title="t('home.viewProviderLogs', { provider: item.provider })"
            class="group block touch-target rounded-lg py-2.5 max-sm:min-h-11 px-2.5 transition-colors hover:bg-muted/45 border border-transparent hover:border-border/50 focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
          >
            <div class="flex items-center gap-3">
              <div class="flex items-center gap-2.5 flex-1 min-w-0">
                <span class="font-mono text-xs tabular-nums text-muted-foreground/75 w-5 shrink-0">
                  {{ String(index + 1).padStart(2, "0") }}
                </span>
                <BrandMark
                  :icon="providerIcon({ name: item.provider })"
                  :label="item.provider"
                  size="sm"
                  class="shrink-0"
                />
                <div class="min-w-0 flex-1">
                  <div class="font-medium text-sm capitalize truncate text-foreground">
                    {{ item.provider }}
                  </div>
                  <div
                    class="flex items-center gap-2 text-xs text-muted-foreground font-mono tabular-nums"
                  >
                    <span>{{ getShare(item.requests) }}%</span>
                    <span aria-hidden="true">·</span>
                    <span class="truncate"
                      >{{ formatNumberWithSuffix(item.input_tokens + item.output_tokens) }}
                      {{ t("logs.totalTokens") }}</span
                    >
                  </div>
                </div>
              </div>

              <div class="flex items-center gap-6 text-right shrink-0">
                <div class="font-mono text-sm font-medium text-foreground tabular-nums">
                  {{ formatNumberWithSuffix(item.requests) }}
                </div>
                <div class="w-20 font-mono text-sm font-semibold text-primary-ink tabular-nums">
                  {{ formatCostWithPrecision(item.cost, 2) }}
                </div>
                <ChevronRight
                  class="w-3.5 h-3.5 -ml-4 text-muted-foreground/0 transition-all group-hover:text-muted-foreground group-hover:translate-x-0.5"
                  aria-hidden="true"
                />
              </div>
            </div>

            <!-- Crisp proportional telemetry rail. The row text carries the value,
                 so the rail is decorative (aria-hidden) and needs no text contrast;
                 the fill still clears 3:1 against its own track as a visual cue. -->
            <div
              aria-hidden="true"
              class="mt-2 ml-7.5 h-1 w-[calc(100%-1.875rem)] rounded-full bg-muted/65 overflow-hidden"
            >
              <div
                class="h-full rounded-full bg-primary transition-all duration-500"
                :style="{
                  width: `${totalRequests > 0 ? Math.max((item.requests / totalRequests) * 100, 1.5) : 0}%`,
                }"
              />
            </div>
          </RouterLink>
        </div>
        <div v-else class="py-12 text-center text-muted-foreground text-sm">
          {{ t("home.noUsageInRange") }}
        </div>
      </ScrollArea>
    </div>
  </FlightCard>
</template>
