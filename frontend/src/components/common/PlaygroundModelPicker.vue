<script setup lang="ts">
/**
 * Shared searchable, provider-grouped model picker for the Chat and Images
 * playgrounds. Callers pass the capability-filtered list and can slot extra
 * filters (such as Chat's "show all models" toggle) between search and list.
 */
import { Brain, Check, ChevronDown, ChevronRight, Search } from "@lucide/vue";
import { computed, onUnmounted, ref, watch, type HTMLAttributes } from "vue";
import { useI18n } from "vue-i18n";
import type { ReasoningEffort } from "@/adapters/endpointProfiles";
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
  /** undefined hides the thinking-level section (e.g. Images playground). */
  reasoningEffort?: ReasoningEffort | "";
  reasoningEffortEnabled?: boolean;
  triggerClass?: HTMLAttributes["class"];
  ariaLabel?: string;
}>();

const REASONING_EFFORTS: (ReasoningEffort | "")[] = [
  "",
  "none",
  "minimal",
  "low",
  "medium",
  "high",
  "xhigh",
  "max",
];

const showReasoning = computed(() => props.reasoningEffort !== undefined);
const activeEffort = computed<ReasoningEffort | "">(() =>
  props.reasoningEffortEnabled && props.reasoningEffort ? props.reasoningEffort : ""
);
const triggerEffortLabel = computed(() =>
  activeEffort.value === "none" ? "off" : activeEffort.value
);
const currentEffortShortLabel = computed(() =>
  activeEffort.value === "" ? t("chat.reasoningEffortShortDefault") : triggerEffortLabel.value
);
const effortLabel = (effort: ReasoningEffort | "") =>
  effort === "" ? t("chat.reasoningEffortDefault") : effort === "none" ? "off" : effort;
const effortTitle = (effort: ReasoningEffort | "") => {
  if (effort === "") return t("chat.reasoningEffortDefault");
  if (effort === "none") return t("chat.reasoningEffortOffHelp");
  return effort;
};

const selectedMetaText = computed(() => props.selectedMeta?.trim() || "");
const triggerTitle = computed(() => {
  if (!props.modelValue) return undefined;
  return selectedMetaText.value
    ? `${props.modelValue}\n${selectedMetaText.value}`
    : props.modelValue;
});

const emit = defineEmits<{
  "update:modelValue": [value: string];
  "update:reasoningEffort": [value: ReasoningEffort | ""];
  "update:reasoningEffortEnabled": [value: boolean];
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

// Flyout submenu (ChatGPT-style): hover or click the Effort row to open a
// right-hand radio menu; the model popover stays open underneath.
const effortOpen = ref(false);
let effortCloseTimer: ReturnType<typeof setTimeout> | null = null;

const clearEffortTimer = () => {
  if (effortCloseTimer !== null) {
    clearTimeout(effortCloseTimer);
    effortCloseTimer = null;
  }
};

const scheduleEffortClose = () => {
  clearEffortTimer();
  effortCloseTimer = setTimeout(() => {
    effortOpen.value = false;
    effortCloseTimer = null;
  }, 180);
};

const openEffortFlyout = () => {
  clearEffortTimer();
  effortOpen.value = true;
};

const onEffortFlyoutOpenChange = (value: boolean) => {
  clearEffortTimer();
  effortOpen.value = value;
};

watch(open, (value) => {
  if (!value) onEffortFlyoutOpenChange(false);
});

onUnmounted(clearEffortTimer);

// Flyout selection closes the submenu only, leaving the model list available.
// "" sends nothing; "off" in the UI is the wire value "none" (thinking disabled).
const pickEffort = (effort: ReasoningEffort | "") => {
  emit("update:reasoningEffort", effort);
  emit("update:reasoningEffortEnabled", effort !== "");
  onEffortFlyoutOpenChange(false);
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
          <span
            v-if="modelValue && activeEffort"
            data-test="trigger-reasoning-effort"
            class="shrink-0 text-primary-ink"
          >
            · {{ triggerEffortLabel }}
          </span>
          <span v-if="!modelValue" class="truncate font-sans text-muted-foreground">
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
        <Popover v-if="showReasoning" :open="effortOpen" @update:open="onEffortFlyoutOpenChange">
          <div
            data-test="reasoning-effort-section"
            class="border-t border-border/60 pt-1.5"
            @mouseenter="openEffortFlyout"
            @mouseleave="scheduleEffortClose"
          >
            <PopoverTrigger as-child>
              <button
                type="button"
                class="flex w-full cursor-pointer items-center justify-between gap-2 rounded-md px-2 py-2 text-left text-xs transition-colors hover:bg-muted/50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50"
                :aria-label="t('chat.reasoningEffortShort')"
              >
                <span class="flex items-center gap-2 font-medium text-foreground">
                  <Brain class="size-3.5 text-muted-foreground" aria-hidden="true" />
                  {{ t("chat.reasoningEffortShort") }}
                </span>
                <span class="flex items-center gap-1 text-muted-foreground">
                  <span class="font-mono" data-test="effort-current-value">
                    {{ currentEffortShortLabel }}
                  </span>
                  <ChevronRight class="size-3.5 opacity-60" aria-hidden="true" />
                </span>
              </button>
            </PopoverTrigger>
          </div>
          <PopoverContent
            side="right"
            align="start"
            :side-offset="6"
            :collision-padding="8"
            class="w-48 p-1"
            @mouseenter="openEffortFlyout"
            @mouseleave="scheduleEffortClose"
          >
            <div role="menu" :aria-label="t('chat.reasoningEffortShort')">
              <button
                v-for="option in REASONING_EFFORTS"
                :key="option || '__default__'"
                type="button"
                role="menuitemradio"
                :aria-checked="activeEffort === option"
                :data-effort="option || 'default'"
                :title="effortTitle(option)"
                class="flex w-full cursor-pointer items-center justify-between gap-3 rounded-md px-2.5 py-2 text-left text-xs text-foreground transition-colors hover:bg-muted/60 focus-visible:bg-muted/60 focus-visible:outline-none"
                @click="pickEffort(option)"
              >
                <span :class="option === '' ? 'font-sans' : 'font-mono'">
                  {{ effortLabel(option) }}
                  <span v-if="option === 'none'" class="text-muted-foreground"> (none)</span>
                </span>
                <Check
                  v-if="activeEffort === option"
                  class="size-3.5 shrink-0 text-foreground"
                  aria-hidden="true"
                />
              </button>
            </div>
          </PopoverContent>
        </Popover>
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
