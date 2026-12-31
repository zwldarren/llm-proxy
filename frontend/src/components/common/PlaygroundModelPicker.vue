<script setup lang="ts">
/**
 * Shared searchable, provider-grouped model picker for the Chat and Images
 * playgrounds. Callers pass the capability-filtered list and can slot extra
 * filters (such as Chat's "show all models" toggle) between search and list.
 */
import { Check, ChevronDown, Search } from "@lucide/vue";
import { computed, ref, type HTMLAttributes } from "vue";
import { useI18n } from "vue-i18n";
import BrandMark from "@/components/common/BrandMark.vue";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { HEADER_CHIP_CLASS, SELECTED_CLASS } from "@/lib/controlMetric";
import { cn } from "@/lib/utils";
import { modelIcon, type BrandIcon } from "@/utils/icons";

export interface PlaygroundModelOption {
  id: string;
  provider?: string;
}

const props = defineProps<{
  models: PlaygroundModelOption[];
  modelValue: string | null;
  iconFor?: (id: string) => BrandIcon | null;
  /** Context/pricing detail for the selected model, shown inside the popover. */
  selectedMeta?: string;
  triggerClass?: HTMLAttributes["class"];
  ariaLabel?: string;
}>();

const selectedMetaText = computed(() => props.selectedMeta?.trim() || "");
const triggerTitle = computed(() => {
  if (!props.modelValue) return undefined;
  return selectedMetaText.value
    ? `${props.modelValue}\n${selectedMetaText.value}`
    : props.modelValue;
});

const emit = defineEmits<{
  "update:modelValue": [value: string];
}>();

const { t } = useI18n();

const open = ref(false);
const search = ref("");

const iconForOption = (id: string): BrandIcon | null => {
  if (props.iconFor) return props.iconFor(id);
  const model = props.models.find((m) => m.id === id);
  return modelIcon({ name: id, provider: model?.provider });
};

const groups = computed(() => {
  const query = search.value.trim().toLowerCase();
  const filtered = props.models.filter(
    (m) =>
      m.id &&
      (!query ||
        m.id.toLowerCase().includes(query) ||
        (m.provider || "").toLowerCase().includes(query))
  );
  const byProvider = new Map<string, PlaygroundModelOption[]>();
  for (const m of filtered) {
    const key = m.provider || "";
    const list = byProvider.get(key) ?? [];
    list.push(m);
    byProvider.set(key, list);
  }
  return [...byProvider.entries()]
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([provider, items]) => ({ provider, items }));
});

const pick = (id: string) => {
  emit("update:modelValue", id);
  open.value = false;
  search.value = "";
};
</script>

<template>
  <Popover v-model:open="open">
    <PopoverTrigger as-child>
      <Button
        type="button"
        variant="ghost"
        size="sm"
        data-slot="select-trigger"
        :aria-label="ariaLabel || t('chat.selectModel')"
        :aria-expanded="open"
        :title="triggerTitle"
        :class="
          cn(
            HEADER_CHIP_CLASS,
            'flex min-w-0 items-center justify-between font-mono text-xs',
            triggerClass
          )
        "
      >
        <span class="flex min-w-0 flex-1 items-center gap-2">
          <BrandMark
            v-if="modelValue"
            size="xs"
            :icon="iconForOption(modelValue)"
            :label="modelValue"
          />
          <span v-if="modelValue" class="min-w-0 truncate font-medium">{{ modelValue }}</span>
          <span v-else class="truncate font-sans text-muted-foreground">
            {{ ariaLabel || t("chat.selectModel") }}
          </span>
        </span>
        <ChevronDown class="size-3.5 shrink-0 opacity-50" aria-hidden="true" />
      </Button>
    </PopoverTrigger>
    <PopoverContent align="start" :side-offset="6" class="w-80 max-w-[calc(100vw-2rem)] p-2">
      <div class="space-y-2">
        <div class="relative isolate">
          <Search
            class="pointer-events-none absolute left-2.5 top-1/2 z-10 size-3.5 -translate-y-1/2 text-muted-foreground"
            aria-hidden="true"
          />
          <Input
            v-model="search"
            :placeholder="t('chat.searchModels')"
            :aria-label="t('chat.searchModels')"
            class="h-8 pl-8 text-xs"
          />
        </div>
        <slot name="filters" />
        <div
          class="max-h-72 space-y-1.5 overflow-y-auto pr-0.5"
          role="listbox"
          :aria-label="ariaLabel || t('chat.selectModel')"
        >
          <div v-for="group in groups" :key="group.provider || '__ungrouped__'">
            <p
              class="sticky top-0 z-10 bg-popover/95 px-2 py-1 text-xs font-medium text-muted-foreground"
            >
              {{ group.provider || t("chat.ungroupedModels") }}
            </p>
            <button
              v-for="modelOption in group.items"
              :key="modelOption.id"
              type="button"
              role="option"
              :aria-selected="modelOption.id === modelValue"
              :title="modelOption.id"
              class="flex w-full items-center gap-2 rounded-md border border-transparent px-2 py-1.5 text-left transition-colors hover:bg-muted/50"
              :class="modelOption.id === modelValue ? SELECTED_CLASS : ''"
              @click="pick(modelOption.id)"
            >
              <BrandMark size="xs" :icon="iconForOption(modelOption.id)" :label="modelOption.id" />
              <span class="min-w-0 flex-1 truncate font-mono text-xs text-foreground">
                {{ modelOption.id }}
              </span>
              <Check
                v-if="modelOption.id === modelValue"
                class="size-3.5 shrink-0 text-primary-ink"
                aria-hidden="true"
              />
            </button>
          </div>
          <p v-if="groups.length === 0" class="px-2 py-4 text-center text-xs text-muted-foreground">
            {{ t("chat.noMatchingModelOptions") }}
          </p>
        </div>
        <p
          v-if="selectedMetaText"
          class="truncate border-t border-border/60 px-2 pt-2 font-mono text-xs text-muted-foreground"
        >
          {{ selectedMetaText }}
        </p>
      </div>
    </PopoverContent>
  </Popover>
</template>
