<script setup lang="ts">
import { ChevronDown, ChevronRight } from "@lucide/vue";
import { useI18n } from "vue-i18n";
import BrandMark from "@/components/common/BrandMark.vue";
import { Checkbox } from "@/components/ui/checkbox";
import type { CheckboxState } from "@/composables/useModelSelection";
import type { BrandIcon } from "@/utils/icons";

defineOptions({ name: "ModelGroupHeader" });

defineProps<{
  label: string;
  count: number;
  selectedCount: number;
  selectionState: CheckboxState;
  collapsed: boolean;
  icon: BrandIcon | null;
}>();

const emit = defineEmits<{
  toggleCollapse: [];
  toggleSelect: [];
}>();

const { t } = useI18n();
</script>

<template>
  <div
    class="flex items-center gap-3 border-b border-border/60 bg-muted/30 px-4 py-2 transition-colors hover:bg-muted/45 sm:px-6"
  >
    <div class="flex shrink-0 items-center" @click.stop>
      <Checkbox
        :model-value="selectionState"
        :aria-label="t('models.groups.selectGroup', { group: label })"
        @update:model-value="emit('toggleSelect')"
      />
    </div>
    <button
      type="button"
      class="flex min-w-0 flex-1 items-center gap-2 text-left focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50 rounded-sm"
      :aria-expanded="!collapsed"
      @click="emit('toggleCollapse')"
    >
      <ChevronRight
        v-if="collapsed"
        class="size-4 shrink-0 text-muted-foreground"
        aria-hidden="true"
      />
      <ChevronDown v-else class="size-4 shrink-0 text-muted-foreground" aria-hidden="true" />
      <BrandMark v-if="icon" :icon="icon" :label="label" size="xs" />
      <span class="truncate text-xs font-semibold text-foreground">{{ label }}</span>
      <span
        class="rounded-full bg-muted px-2 py-0.5 font-mono text-[11px] font-medium text-muted-foreground tabular-nums"
      >
        <template v-if="selectedCount > 0">{{ selectedCount }} / {{ count }}</template>
        <template v-else>{{ count }}</template>
      </span>
    </button>
  </div>
</template>
