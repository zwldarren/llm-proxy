<script setup lang="ts">
import { ArrowDown, ArrowUp, ChevronRight, Database } from "@lucide/vue";
import { computed } from "vue";
import { useI18n } from "vue-i18n";
import { RouterLink } from "vue-router";
import FlightCard from "@/components/common/FlightCard.vue";
import PanelHeader from "@/components/common/PanelHeader.vue";
import BrandMark from "@/components/common/BrandMark.vue";
import { ScrollArea } from "@/components/ui/scroll-area";
import { useTableSort } from "@/composables/useTableSort";
import { formatCost, formatNumberWithSuffix } from "@/utils/format";
import { providerIcon } from "@/utils/icons";

interface ProviderRow {
  provider: string;
  requests: number;
  cost: number;
  input_tokens: number;
  output_tokens: number;
}

interface Props {
  byProvider: ProviderRow[];
  startDate?: string;
  endDate?: string;
  model?: string | null;
}

const props = defineProps<Props>();
const { t } = useI18n();

type SortBy = "requests" | "cost";

const {
  sortField,
  sortDir,
  onSort: setSort,
  sortedItems: sortedProviders,
} = useTableSort<ProviderRow, SortBy>({
  items: () => props.byProvider ?? [],
  initialField: "requests",
  initialDirection: "desc",
  defaultDirectionFor: () => "desc",
  compare: (field, a, b, dir) => {
    if (field === "cost") return (a.cost - b.cost || a.requests - b.requests) * dir;
    return (a.requests - b.requests || a.cost - b.cost) * dir;
  },
});

const totalRequests = computed(() =>
  sortedProviders.value.reduce((sum, item) => sum + item.requests, 0)
);
const totalCost = computed(() => sortedProviders.value.reduce((sum, item) => sum + item.cost, 0));

// Share and bar width follow the active sort metric so the bars descend with
// the sorted column rather than jumping out of order under Cost sort.
const activeShare = (item: ProviderRow): number => {
  if (sortField.value === "cost") {
    return totalCost.value > 0 ? item.cost / totalCost.value : 0;
  }
  return totalRequests.value > 0 ? item.requests / totalRequests.value : 0;
};

const getShare = (item: ProviderRow): string => (activeShare(item) * 100).toFixed(1);
</script>

<template>
  <FlightCard class="flex flex-col overflow-hidden">
    <PanelHeader
      :icon="Database"
      icon-class="text-muted-foreground"
      :title="t('home.byProvider')"
      height="inline"
    />

    <div class="flex-1 min-h-0 flex flex-col">
      <!-- Interactive Column Headers (Table Style Click-to-Sort) -->
      <div
        v-if="sortedProviders.length > 0"
        class="flex items-center justify-between px-4 sm:px-5 py-1.5 border-b border-border/45 bg-muted/15 text-xs text-muted-foreground font-medium select-none"
      >
        <div class="flex items-center gap-2 flex-1 min-w-0">
          <span class="w-5 shrink-0">#</span>
          <span>{{ t("labels.provider") }}</span>
        </div>
        <div class="flex items-center gap-6 shrink-0 font-sans pr-2">
          <div class="w-28 flex justify-end">
            <button
              type="button"
              class="flex min-h-6 items-center gap-0.5 whitespace-nowrap py-1 rounded cursor-pointer hover:text-foreground transition-colors focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-none"
              :class="{ 'text-foreground font-semibold': sortField === 'requests' }"
              :aria-pressed="sortField === 'requests'"
              @click="setSort('requests')"
            >
              {{ t("home.totalRequests") }}
              <component
                :is="sortDir === 'asc' ? ArrowUp : ArrowDown"
                v-if="sortField === 'requests'"
                class="size-3.5 shrink-0 text-muted-foreground"
                aria-hidden="true"
              />
            </button>
          </div>
          <div class="w-24 flex justify-end">
            <button
              type="button"
              class="flex min-h-6 items-center gap-0.5 whitespace-nowrap py-1 rounded cursor-pointer hover:text-foreground transition-colors focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-none"
              :class="{ 'text-foreground font-semibold': sortField === 'cost' }"
              :aria-pressed="sortField === 'cost'"
              @click="setSort('cost')"
            >
              {{ t("home.costUsd") }}
              <component
                :is="sortDir === 'asc' ? ArrowUp : ArrowDown"
                v-if="sortField === 'cost'"
                class="size-3.5 shrink-0 text-muted-foreground"
                aria-hidden="true"
              />
            </button>
          </div>
          <div class="w-3.5 shrink-0" aria-hidden="true"></div>
        </div>
      </div>

      <ScrollArea
        class="w-full"
        :class="sortedProviders.length > 0 ? 'h-90 lg:flex-1 lg:min-h-0' : ''"
      >
        <div v-if="sortedProviders.length > 0" class="px-4 sm:px-5 py-2 space-y-1">
          <RouterLink
            v-for="(item, index) in sortedProviders"
            :key="item.provider"
            :to="{
              path: '/logs',
              query: {
                tab: 'proxy',
                provider: item.provider,
                ...(props.startDate ? { start_date: props.startDate } : {}),
                ...(props.endDate ? { end_date: props.endDate } : {}),
                ...(props.model ? { model: props.model } : {}),
              },
            }"
            :title="t('home.viewProviderLogs', { provider: item.provider })"
            class="group block touch-target rounded-lg py-2.5 max-sm:min-h-11 px-2 transition-colors hover:bg-muted/45 border border-transparent hover:border-border/50 focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
          >
            <div class="flex items-center gap-3">
              <div class="flex items-center gap-2.5 flex-1 min-w-0">
                <span class="font-mono text-xs tabular-nums text-muted-foreground w-5 shrink-0">
                  {{ String(index + 1).padStart(2, "0") }}
                </span>
                <BrandMark
                  :icon="providerIcon({ name: item.provider })"
                  :label="item.provider"
                  size="sm"
                  class="shrink-0"
                />
                <div class="min-w-0 flex-1">
                  <div class="font-medium text-sm truncate text-foreground group-hover:underline">
                    {{ item.provider }}
                  </div>
                  <div
                    class="flex items-center gap-2 text-xs text-muted-foreground font-mono tabular-nums"
                  >
                    <span>{{ getShare(item) }}%</span>
                    <span aria-hidden="true">·</span>
                    <span class="truncate"
                      >{{ formatNumberWithSuffix(item.input_tokens + item.output_tokens) }}
                      {{ t("logs.totalTokens") }}</span
                    >
                  </div>
                </div>
              </div>

              <div class="flex items-center gap-6 text-right shrink-0">
                <div
                  class="w-28 font-mono text-sm font-medium text-foreground tabular-nums truncate"
                >
                  {{ formatNumberWithSuffix(item.requests) }}
                </div>
                <div
                  class="w-24 font-mono text-sm font-semibold text-foreground tabular-nums truncate"
                >
                  {{ formatCost(item.cost) }}
                </div>
                <ChevronRight
                  class="size-3.5 shrink-0 text-muted-foreground/60 transition-all group-hover:text-muted-foreground group-hover:translate-x-0.5"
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
                  width: `${activeShare(item) > 0 ? Math.max(activeShare(item) * 100, 1.5) : 0}%`,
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
