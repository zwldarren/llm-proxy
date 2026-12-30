<script setup lang="ts">
import { ChevronFirst, ChevronLast, ChevronLeft, ChevronRight } from "@lucide/vue";
import { computed, onBeforeUnmount, onMounted, ref, watch } from "vue";
import type { HTMLAttributes } from "vue";
import { useI18n } from "vue-i18n";
import { Input } from "@/components/ui/input";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";
import {
  Pagination,
  PaginationContent,
  PaginationEllipsis,
  PaginationFirst,
  PaginationItem,
  PaginationLast,
  PaginationNext,
  PaginationPrevious,
} from "@/components/ui/pagination";

interface Props {
  currentPage: number;
  totalPages: number;
  disabled?: boolean;
  totalItems?: number;
  itemsPerPage?: number;
  class?: HTMLAttributes["class"];
}

const props = withDefaults(defineProps<Props>(), {
  currentPage: 1,
  totalPages: 1,
  disabled: false,
  totalItems: 0,
  itemsPerPage: 20,
});

const emit = defineEmits<{
  prev: [];
  next: [];
  first: [];
  last: [];
  "go-to-page": [page: number];
}>();

const { t } = useI18n();

const pageInput = ref(props.currentPage.toString());

/**
 * Whether the bar is wide enough for the full pager beside the result count.
 *
 * Measured here rather than asked of a viewport breakpoint: the bar lives in a
 * content column the sidebar shrinks, so at a 768px window it has about 500px
 * and `sm:flex-row` put the count and the whole pager on one line — wrapping
 * "Showing" mid-word and clipping "Go to page". A container query cannot ask
 * the question either: an element with `container-type` cannot query itself.
 */
const WIDE_LAYOUT_MIN_WIDTH = 700;
const bar = ref<HTMLElement | null>(null);
const isWide = ref(false);
let widthObserver: ResizeObserver | null = null;

onMounted(() => {
  if (!bar.value) return;
  widthObserver = new ResizeObserver((entries) => {
    isWide.value = (entries[0]?.contentRect.width ?? 0) >= WIDE_LAYOUT_MIN_WIDTH;
  });
  widthObserver.observe(bar.value);
});

onBeforeUnmount(() => {
  widthObserver?.disconnect();
  widthObserver = null;
});

watch(
  () => props.currentPage,
  (newPage) => {
    pageInput.value = newPage.toString();
  }
);

const canGoPrev = computed(() => props.currentPage > 1);
const canGoNext = computed(() => props.currentPage < props.totalPages);

// Handle page changes from reka-ui pagination component
// This handles all navigation: first, prev, page numbers, next, last
const handlePageChange = (page: number) => {
  if (page !== props.currentPage) {
    emit("go-to-page", page);
  }
};

const handlePageInputKeydown = (event: KeyboardEvent) => {
  if (event.key === "Enter") {
    goToInputPage();
  }
};

const goToInputPage = () => {
  const page = Number.parseInt(pageInput.value, 10);
  if (!Number.isNaN(page) && page >= 1 && page <= props.totalPages) {
    if (page !== props.currentPage) {
      emit("go-to-page", page);
    }
  } else {
    pageInput.value = props.currentPage.toString();
  }
};

// Navigation helpers that emit to parent
const goToPrev = () => {
  if (canGoPrev.value) {
    emit("go-to-page", props.currentPage - 1);
  }
};

const goToNext = () => {
  if (canGoNext.value) {
    emit("go-to-page", props.currentPage + 1);
  }
};

const goToFirst = () => {
  if (canGoPrev.value) {
    emit("go-to-page", 1);
  }
};

const goToLast = () => {
  if (canGoNext.value) {
    emit("go-to-page", props.totalPages);
  }
};

const rangeText = computed(() => {
  const startItem = (props.currentPage - 1) * props.itemsPerPage + 1;
  const endItem = Math.min(props.currentPage * props.itemsPerPage, props.totalItems);
  return props.totalItems > 0 ? `${startItem}-${endItem}` : "0";
});
</script>

<template>
  <div
    v-if="totalItems > 0"
    ref="bar"
    :class="
      cn(
        'border-t border-border/55 bg-card px-6 py-3 flex flex-col items-center justify-center gap-3',
        isWide && 'flex-row items-center justify-between',
        props.class
      )
    "
  >
    <!-- Left: Pagination Info -->
    <div
      class="text-xs font-medium text-muted-foreground text-center tabular-nums"
      :class="isWide && 'text-left'"
    >
      <span>
        {{ t("common.showingResults", { count: rangeText, total: totalItems }) }}
      </span>
    </div>

    <!-- Right: Pagination controls & page input -->
    <div
      v-if="totalPages > 1"
      class="flex flex-col items-center justify-center gap-2.5"
      :class="isWide && 'flex-row gap-6'"
    >
      <Pagination
        :page="currentPage"
        :total="totalPages"
        :items-per-page="1"
        :disabled="disabled"
        class="w-auto mx-0"
        @update:page="handlePageChange"
      >
        <!-- Mobile: Simplified pagination -->
        <div
          class="flex items-center justify-between gap-4 w-full px-2"
          :class="isWide && 'hidden'"
        >
          <button
            type="button"
            class="touch-target flex-1 max-w-[120px] h-11 text-xs border border-border/55 bg-background/60 hover:bg-muted/50 hover:text-foreground rounded-lg disabled:opacity-50 disabled:pointer-events-none flex items-center justify-center gap-1 transition-colors focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
            :disabled="disabled || !canGoPrev"
            @click="goToPrev"
          >
            <ChevronLeft class="w-4 h-4" />
            {{ t("common.previous") }}
          </button>
          <span
            class="text-xs text-muted-foreground font-semibold text-center font-mono tabular-nums"
          >
            {{ currentPage }} / {{ totalPages }}
          </span>
          <button
            type="button"
            class="touch-target flex-1 max-w-[120px] h-11 text-xs border border-border/55 bg-background/60 hover:bg-muted/50 hover:text-foreground rounded-lg disabled:opacity-50 disabled:pointer-events-none flex items-center justify-center gap-1 transition-colors focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
            :disabled="disabled || !canGoNext"
            @click="goToNext"
          >
            {{ t("common.next") }}
            <ChevronRight class="w-4 h-4" />
          </button>
        </div>

        <!-- Desktop: Full pagination with Shadcn-Vue -->
        <PaginationContent
          v-slot="{ items }"
          class="items-center gap-1.5"
          :class="isWide ? 'flex' : 'hidden'"
        >
          <Tooltip>
            <TooltipTrigger as-child>
              <PaginationFirst
                :disabled="disabled || !canGoPrev"
                size="icon-sm"
                class="border border-border/55 bg-background/60 hover:bg-muted/50 hover:text-foreground rounded-md transition-colors duration-200"
                :aria-label="t('common.firstPage')"
                @click="goToFirst"
              >
                <ChevronFirst />
              </PaginationFirst>
            </TooltipTrigger>
            <TooltipContent>{{ t("common.firstPage") }}</TooltipContent>
          </Tooltip>

          <Tooltip>
            <TooltipTrigger as-child>
              <PaginationPrevious
                :disabled="disabled || !canGoPrev"
                size="icon-sm"
                class="border border-border/55 bg-background/60 hover:bg-muted/50 hover:text-foreground rounded-md transition-colors duration-200"
                :aria-label="t('common.previous')"
                @click="goToPrev"
              >
                <ChevronLeft />
              </PaginationPrevious>
            </TooltipTrigger>
            <TooltipContent>{{ t("common.previous") }}</TooltipContent>
          </Tooltip>

          <template v-for="(item, index) in items" :key="index">
            <PaginationItem
              v-if="item.type === 'page'"
              :value="item.value"
              :isActive="item.value === currentPage"
              size="icon-sm"
              class="border rounded-md transition-colors duration-200"
              :class="
                cn(
                  item.value === currentPage
                    ? 'bg-primary/15 text-foreground border-primary/45 font-semibold'
                    : 'border-border/55 bg-background/60 text-muted-foreground hover:bg-muted/50 hover:text-foreground'
                )
              "
            >
              {{ item.value }}
            </PaginationItem>
            <PaginationEllipsis
              v-else
              :index="index"
              class="size-9 text-muted-foreground flex items-center justify-center"
            />
          </template>

          <Tooltip>
            <TooltipTrigger as-child>
              <PaginationNext
                :disabled="disabled || !canGoNext"
                size="icon-sm"
                class="border border-border/55 bg-background/60 hover:bg-muted/50 hover:text-foreground rounded-md transition-colors duration-200"
                :aria-label="t('common.next')"
                @click="goToNext"
              >
                <ChevronRight />
              </PaginationNext>
            </TooltipTrigger>
            <TooltipContent>{{ t("common.next") }}</TooltipContent>
          </Tooltip>

          <Tooltip>
            <TooltipTrigger as-child>
              <PaginationLast
                :disabled="disabled || !canGoNext"
                size="icon-sm"
                class="border border-border/55 bg-background/60 hover:bg-muted/50 hover:text-foreground rounded-md transition-colors duration-200"
                :aria-label="t('common.lastPage')"
                @click="goToLast"
              >
                <ChevronLast />
              </PaginationLast>
            </TooltipTrigger>
            <TooltipContent>{{ t("common.lastPage") }}</TooltipContent>
          </Tooltip>
        </PaginationContent>
      </Pagination>

      <!-- Page input (desktop only) -->
      <div
        class="items-center gap-2 text-sm text-muted-foreground"
        :class="isWide ? 'flex' : 'hidden'"
      >
        <span class="text-xs">{{ t("common.goToPage") }}</span>
        <Input
          v-model="pageInput"
          type="text"
          inputmode="numeric"
          class="h-8 w-12 text-center p-0 text-xs font-semibold focus-visible:ring-primary/30 bg-muted/35 border-border/55 hover:bg-muted/50 transition-colors rounded-md"
          :disabled="disabled"
          :aria-label="t('common.goToPage') + ' (' + t('common.of') + ' ' + totalPages + ')'"
          @keydown="handlePageInputKeydown"
          @blur="goToInputPage"
        />
        <span class="text-xs">{{ t("common.of") }} {{ totalPages }}</span>
      </div>
    </div>
  </div>
</template>
