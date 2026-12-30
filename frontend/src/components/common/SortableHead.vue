<script setup lang="ts">
import { computed } from "vue";
import { useI18n } from "vue-i18n";
import { ArrowUpDown, ChevronDown, ChevronUp } from "@lucide/vue";
import { TableHead } from "@/components/ui/table";
import { cn } from "@/lib/utils";

interface Props {
  /** Already-translated column label. */
  label: string;
  /** Sort field identifier handled by the parent comparator. */
  sortKey: string;
  activeField?: string;
  activeDir?: "asc" | "desc";
  align?: "left" | "right" | "center";
  /** Optional width utility(s), e.g. "w-32". */
  widthClass?: string;
  /** Extra classes merged onto the inner button (e.g. first-column gutter). */
  buttonClass?: string;
}

const props = withDefaults(defineProps<Props>(), {
  activeField: "",
  activeDir: "asc",
  align: "left",
  widthClass: "",
  buttonClass: "",
});

const emit = defineEmits<{ sort: [field: string] }>();
const { t } = useI18n();

const isActive = computed(() => props.activeField === props.sortKey);

const ariaSort = computed<"none" | "ascending" | "descending">(() => {
  if (!isActive.value) return "none";
  return props.activeDir === "asc" ? "ascending" : "descending";
});

const ariaLabel = computed(() => {
  const base = t("common.sortByColumn", { column: props.label });
  if (!isActive.value) return base;
  return `${base} · ${
    props.activeDir === "asc" ? t("common.sortedAscending") : t("common.sortedDescending")
  }`;
});

const justifyClass = computed(
  () => ({ left: "justify-start", right: "justify-end", center: "justify-center" })[props.align]
);

function onClick() {
  emit("sort", props.sortKey);
}
</script>

<template>
  <TableHead :class="[widthClass, 'p-0']" :aria-sort="ariaSort">
    <button
      type="button"
      :data-testid="`sort-${sortKey}`"
      :data-sort-key="sortKey"
      :aria-label="ariaLabel"
      :class="
        cn(
          'flex w-full h-full items-center gap-1 px-3 py-1.5',
          'text-xs font-semibold uppercase tracking-wider',
          'transition-colors duration-150 hover:bg-muted/70',
          'focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-inset focus-visible:ring-ring/50',
          justifyClass,
          props.buttonClass,
          isActive ? 'text-foreground' : 'text-muted-foreground hover:text-foreground'
        )
      "
      @click="onClick"
    >
      <span>{{ label }}</span>
      <!-- The arrow sits on the side the label is aligned to. A right-aligned
           column used to render `LABEL ↕`, so the arrow held the last 16px of
           the column and the label stopped ~20px short of the value beneath it;
           the CONTEXT header and its numbers never lined up. -->
      <ChevronUp
        v-if="isActive && activeDir === 'asc'"
        class="size-3.5 shrink-0"
        :class="align === 'right' ? 'order-first' : ''"
        aria-hidden="true"
      />
      <ChevronDown
        v-else-if="isActive && activeDir === 'desc'"
        class="size-3.5 shrink-0"
        :class="align === 'right' ? 'order-first' : ''"
        aria-hidden="true"
      />
      <ArrowUpDown
        v-else
        class="size-3 text-muted-foreground/40 shrink-0"
        :class="align === 'right' ? 'order-first' : ''"
        aria-hidden="true"
      />
    </button>
  </TableHead>
</template>
