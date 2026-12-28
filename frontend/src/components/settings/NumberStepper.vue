<script setup lang="ts">
import { ChevronDown, ChevronUp } from "@lucide/vue";
import { computed, type HTMLAttributes } from "vue";
import { useI18n } from "vue-i18n";
import { InputGroup, InputGroupInput, InputGroupAddon } from "@/components/ui/input-group";
import { cn } from "@/lib/utils";

/**
 * Compact number input with inline chevron steppers and an optional unit
 * suffix. Used across settings sections for numeric fields (retention days,
 * retry counts, cooldowns…). Emits `null` when the field is cleared so the
 * parent can decide on a fallback.
 */
const props = withDefaults(
  defineProps<{
    modelValue: number | null;
    min?: number;
    max?: number;
    step?: number;
    suffix?: string;
    id?: string;
    /** Accessible name for the inner input (the visible row title is a plain div). */
    ariaLabel?: string;
    placeholder?: string;
    class?: HTMLAttributes["class"];
  }>(),
  {
    min: undefined,
    max: undefined,
    step: 1,
    suffix: "",
    id: undefined,
    ariaLabel: undefined,
    placeholder: undefined,
    class: "",
  }
);

const emit = defineEmits<{
  (e: "update:modelValue", value: number | null): void;
}>();

const { t } = useI18n();

function clamp(value: number): number {
  let v = value;
  if (props.max !== undefined) v = Math.min(props.max, v);
  if (props.min !== undefined) v = Math.max(props.min, v);
  return v;
}

function base(): number {
  return props.modelValue ?? props.min ?? 0;
}

function increment() {
  emit("update:modelValue", clamp(base() + props.step));
}

function decrement() {
  emit("update:modelValue", clamp(base() - props.step));
}

function onInput(value: string | number | null) {
  if (value === "" || value === null) {
    emit("update:modelValue", null);
    return;
  }
  const n = Number(value);
  emit("update:modelValue", Number.isNaN(n) ? null : n);
}

// The stepper buttons and translated suffix must not consume the digits' width.
const digits = computed(() =>
  Math.max(4, String(props.modelValue ?? "").length, String(props.max ?? "").length)
);
const atMin = computed(() => props.min !== undefined && base() <= props.min);
const atMax = computed(() => props.max !== undefined && base() >= props.max);
</script>

<template>
  <InputGroup :class="cn('w-auto min-w-32 max-w-full', props.class)">
    <InputGroupInput
      :id="props.id"
      :aria-label="props.ariaLabel"
      type="number"
      :min="props.min"
      :max="props.max"
      :placeholder="props.placeholder"
      :model-value="props.modelValue"
      class="flex-auto font-mono tabular-nums"
      :style="{ width: `calc(${digits}ch + 2rem)` }"
      @update:model-value="onInput"
    />
    <!-- The column stretches to the group's 38px inner height and the two
         buttons share it (`flex-1`), instead of being two fixed 20px squares
         plus a gap: 44px of content in a 40px row overflowed the group's
         `overflow-hidden` and pushed the whole field to 46px, so the number
         fields on this page stood 6px taller than the select triggers beside
         them. -->
    <div
      class="flex flex-col items-center justify-center border-l border-border/40 self-stretch px-1 [@media(pointer:coarse)]:hidden"
    >
      <button
        type="button"
        class="inline-flex min-h-0 flex-1 items-center justify-center rounded text-muted-foreground transition-colors hover:bg-muted hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring/50 disabled:cursor-not-allowed disabled:opacity-40"
        :aria-label="t('common.increment')"
        :disabled="atMax"
        @click="increment"
      >
        <ChevronUp class="size-3.5" />
      </button>
      <button
        type="button"
        class="inline-flex min-h-0 flex-1 items-center justify-center rounded text-muted-foreground transition-colors hover:bg-muted hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring/50 disabled:cursor-not-allowed disabled:opacity-40"
        :aria-label="t('common.decrement')"
        :disabled="atMin"
        @click="decrement"
      >
        <ChevronDown class="size-3.5" />
      </button>
    </div>
    <InputGroupAddon v-if="props.suffix" align="inline-end" class="pl-1.5">
      {{ props.suffix }}
    </InputGroupAddon>
  </InputGroup>
</template>
