<script setup lang="ts">
import { ArrowDown, ArrowUp, ChevronLeft, ChevronRight, Cpu } from "@lucide/vue";
import { computed, ref, watch } from "vue";
import { useI18n } from "vue-i18n";
import FlightCard from "@/components/common/FlightCard.vue";
import PanelHeader from "@/components/common/PanelHeader.vue";
import { Button } from "@/components/ui/button";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Separator } from "@/components/ui/separator";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { useTableSort } from "@/composables/useTableSort";
import { formatCostWithPrecision, formatNumberWithSuffix } from "@/utils/format";
import type { UsageByModel } from "@/types/schemas";

interface Props {
  byModel: UsageByModel[];
  /** Currently focused model — its row stays highlighted. */
  selectedModel?: string | null;
}

const props = withDefaults(defineProps<Props>(), { selectedModel: null });
const emit = defineEmits<{
  /** Clicking a row drills down into that model; clicking the selected row clears the filter. */
  select: [model: string | null];
}>();
const { t } = useI18n();

const isSelected = (model: string) => props.selectedModel === model;
/** Clicking the focused model's row clears the filter again. */
const toggle = (model: string) => emit("select", isSelected(model) ? null : model);

/**
 * One row per model.
 *
 * The API groups usage by (model, provider), so a model served through an
 * OpenAI-compatible aggregator and its first-party API arrived as two rows with
 * the same name and no way to tell them apart — the panel claims "By Model" and
 * the drill-down filter is by model, so the two rows also tallied separately
 * against the share bar. Sum them here and keep the providers as the row's
 * qualifier.
 */
interface ModelUsageRow {
  model: string;
  providers: string[];
  requests: number;
  cost: number;
}

const rows = computed<ModelUsageRow[]>(() => {
  const byModel = new Map<string, ModelUsageRow>();
  for (const item of props.byModel ?? []) {
    const existing = byModel.get(item.model);
    if (existing) {
      existing.requests += item.requests;
      existing.cost += item.cost;
      if (item.provider && !existing.providers.includes(item.provider)) {
        existing.providers.push(item.provider);
      }
      continue;
    }
    byModel.set(item.model, {
      model: item.model,
      providers: item.provider ? [item.provider] : [],
      requests: item.requests,
      cost: item.cost,
    });
  }
  return [...byModel.values()];
});

// Pagination
const itemsPerPage = ref(10);
const currentPage = ref(1);

type SortBy = "requests" | "cost" | "name";

/** Initial order and per-column direction come from the shared table sorter. */
const {
  sortField: sortBy,
  sortDir,
  onSort: setSort,
  sortedItems: sortedModels,
} = useTableSort<ModelUsageRow, SortBy>({
  items: () => rows.value,
  initialField: "requests",
  initialDirection: "desc",
  defaultDirectionFor: (field) => (field === "name" ? "asc" : "desc"),
  compare: (field, a, b, dir) => {
    if (field === "cost") return (a.cost - b.cost || a.requests - b.requests) * dir;
    if (field === "name") return a.model.localeCompare(b.model) * dir;
    return (a.requests - b.requests || a.cost - b.cost) * dir;
  },
});

// Paginated results
const paginatedModels = computed(() => {
  const start = (currentPage.value - 1) * itemsPerPage.value;
  const end = start + itemsPerPage.value;
  return sortedModels.value.slice(start, end);
});

const totalPages = computed(() => Math.ceil(sortedModels.value.length / itemsPerPage.value));

const totalRequests = computed(() => {
  return sortedModels.value.reduce((sum, item) => sum + item.requests, 0);
});

watch([sortBy, itemsPerPage], () => {
  currentPage.value = 1;
});

watch(sortedModels, (items) => {
  const pageCount = Math.max(1, Math.ceil(items.length / itemsPerPage.value));
  if (currentPage.value > pageCount) {
    currentPage.value = pageCount;
  }
});

// Calculate share percentage
const getShare = (requests: number): string => {
  if (totalRequests.value === 0) return "0.0";
  return ((requests / totalRequests.value) * 100).toFixed(1);
};

// Truncate long model names
const truncateModelName = (name: string, maxLength = 28): string => {
  if (name.length <= maxLength) return name;
  return `${name.slice(0, maxLength)}...`;
};
</script>

<template>
  <FlightCard class="flex flex-col overflow-hidden">
    <PanelHeader
      :icon="Cpu"
      icon-class="text-action-amber"
      :title="t('home.byModel')"
      height="inline"
    />

    <div class="flex-1 min-h-0 flex flex-col">
      <!-- Interactive Column Headers (Table Style Click-to-Sort) -->
      <div
        v-if="sortedModels.length > 0"
        class="flex items-center justify-between px-4 sm:px-5 py-1.5 border-b border-border/45 bg-muted/15 text-xs text-muted-foreground font-medium select-none"
      >
        <div class="flex items-center gap-2 flex-1 min-w-0">
          <span>#</span>
          <button
            class="hover:text-foreground transition-colors flex items-center gap-0.5 cursor-pointer rounded focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50 truncate"
            :class="{ 'text-foreground font-semibold': sortBy === 'name' }"
            @click="setSort('name')"
          >
            {{ t("logs.model") }}
            <component
              :is="sortDir === 'asc' ? ArrowUp : ArrowDown"
              v-if="sortBy === 'name'"
              class="w-3.5 h-3.5 text-action-amber"
            />
          </button>
        </div>

        <div class="flex items-center gap-6 shrink-0 font-sans">
          <button
            class="hover:text-foreground transition-colors flex items-center gap-0.5 cursor-pointer rounded focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
            :class="{ 'text-foreground font-semibold': sortBy === 'requests' }"
            @click="setSort('requests')"
          >
            {{ t("home.totalRequests") }}
            <component
              :is="sortDir === 'asc' ? ArrowUp : ArrowDown"
              v-if="sortBy === 'requests'"
              class="w-3.5 h-3.5 text-action-amber"
            />
          </button>
          <button
            class="hover:text-foreground transition-colors flex items-center gap-0.5 cursor-pointer rounded focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50 w-20 justify-end"
            :class="{ 'text-foreground font-semibold': sortBy === 'cost' }"
            @click="setSort('cost')"
          >
            {{ t("home.costUsd") }}
            <component
              :is="sortDir === 'asc' ? ArrowUp : ArrowDown"
              v-if="sortBy === 'cost'"
              class="w-3.5 h-3.5 text-action-amber"
            />
          </button>
        </div>
      </div>

      <!-- Fixed height on stacked layouts; fills the panel once the dashboard
           row grows to the viewport (see HomeView). Neither applies when there
           is nothing to list: a fixed 360px box around one line of "no usage"
           text is 300px of empty panel. -->
      <ScrollArea
        class="w-full"
        :class="sortedModels.length > 0 ? 'h-90 lg:flex-1 lg:min-h-0' : ''"
      >
        <div v-if="sortedModels.length > 0" class="px-3 sm:px-4 py-2 space-y-1">
          <div
            v-for="(item, index) in paginatedModels"
            :key="item.model"
            role="button"
            tabindex="0"
            :aria-pressed="isSelected(item.model)"
            :title="t('home.filterByModel')"
            class="group touch-target rounded-lg py-2.5 max-sm:min-h-11 px-2.5 transition-colors hover:bg-muted/45 border cursor-pointer focus:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
            :class="
              isSelected(item.model)
                ? 'border-primary/45 bg-primary/15'
                : 'border-transparent hover:border-border/50'
            "
            @click="toggle(item.model)"
            @keydown.enter="toggle(item.model)"
            @keydown.space.prevent="toggle(item.model)"
          >
            <div class="flex items-center gap-3">
              <div class="flex items-center gap-2.5 flex-1 min-w-0">
                <span class="font-mono text-xs tabular-nums text-muted-foreground/75 w-5 shrink-0">
                  {{ String((currentPage - 1) * itemsPerPage + index + 1).padStart(2, "0") }}
                </span>
                <div class="min-w-0 flex-1">
                  <div class="flex items-center gap-1.5 min-w-0">
                    <Tooltip v-if="item.model.length > 28">
                      <TooltipTrigger as-child>
                        <span
                          class="font-mono text-[13px] truncate font-medium cursor-default flex-1 min-w-0 text-foreground"
                        >
                          {{ truncateModelName(item.model) }}
                        </span>
                      </TooltipTrigger>
                      <TooltipContent class="font-mono text-xs max-w-xs">
                        <p>{{ item.model }}</p>
                      </TooltipContent>
                    </Tooltip>
                    <span
                      v-else
                      class="font-mono text-[13px] truncate font-medium cursor-default flex-1 min-w-0 text-foreground"
                    >
                      {{ truncateModelName(item.model) }}
                    </span>
                  </div>
                  <div
                    class="flex items-center gap-2 text-xs text-muted-foreground font-mono tabular-nums"
                  >
                    <span>{{ getShare(item.requests) }}%</span>
                    <span aria-hidden="true">·</span>
                    <span class="truncate capitalize">{{ item.providers.join(", ") }}</span>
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
                  :class="{ 'text-primary': isSelected(item.model) }"
                  aria-hidden="true"
                />
              </div>
            </div>

            <!-- Crisp proportional telemetry rail; the row text carries the value. -->
            <div
              aria-hidden="true"
              class="mt-2 ml-7.5 h-1 w-[calc(100%-1.875rem)] rounded-full bg-muted/65 overflow-hidden"
            >
              <div
                class="h-full rounded-full transition-all duration-500"
                :class="isSelected(item.model) ? 'bg-primary' : 'bg-action-amber/80'"
                :style="{
                  width: `${totalRequests > 0 ? Math.max((item.requests / totalRequests) * 100, 1.5) : 0}%`,
                }"
              />
            </div>
          </div>

          <!-- Pagination -->
          <Separator v-if="totalPages > 1" class="mt-2" />
          <div v-if="totalPages > 1" class="flex items-center justify-between pt-2 pb-1 px-2">
            <span class="text-xs text-muted-foreground">
              {{
                t("common.showingResults", {
                  count: paginatedModels.length,
                  total: sortedModels.length,
                })
              }}
            </span>
            <div class="flex items-center gap-1">
              <Button
                variant="ghost"
                size="sm"
                class="h-7 px-2"
                :disabled="currentPage === 1"
                :aria-label="t('common.previous')"
                @click="currentPage--"
              >
                <ChevronLeft class="w-3.5 h-3.5" aria-hidden="true" />
              </Button>
              <span class="text-xs text-muted-foreground px-2">
                {{ currentPage }} / {{ totalPages }}
              </span>
              <Button
                variant="ghost"
                size="sm"
                class="h-7 px-2"
                :disabled="currentPage === totalPages"
                :aria-label="t('common.next')"
                @click="currentPage++"
              >
                <ChevronRight class="w-3.5 h-3.5" aria-hidden="true" />
              </Button>
            </div>
          </div>
        </div>
        <div v-else class="py-12 text-center text-muted-foreground text-sm">
          {{ t("home.noUsageInRange") }}
        </div>
      </ScrollArea>
    </div>
  </FlightCard>
</template>
