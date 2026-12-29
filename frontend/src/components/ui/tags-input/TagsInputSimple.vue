<script setup lang="ts">
import { computed, ref, type HTMLAttributes } from "vue";
import { useI18n } from "vue-i18n";
import {
  TagsInput,
  TagsInputInput,
  TagsInputItem,
  TagsInputItemDelete,
  TagsInputItemText,
} from "./";
import { cn } from "@/lib/utils";

const props = withDefaults(
  defineProps<{
    modelValue?: string[];
    placeholder?: string;
    disabled?: boolean;
    /**
     * Accessible name for the entry field. Required in practice: the
     * placeholder is dropped once the first tag exists, and an input with
     * neither is unlabelled for assistive tech (the visible `SettingsItem`
     * heading is not associated with it).
     */
    ariaLabel?: string;
    validate?: (value: string) => boolean | string;
    class?: HTMLAttributes["class"];
  }>(),
  {
    modelValue: () => [],
    placeholder: "",
    disabled: false,
    ariaLabel: undefined,
  }
);

const emit = defineEmits<{
  (e: "update:modelValue", value: string[]): void;
}>();

const { t } = useI18n();

interface RejectedTag {
  value: string;
  reason?: string;
}

const rejected = ref<RejectedTag[]>([]);
const rejectionMessage = computed(() =>
  rejected.value
    .map(({ value, reason }) =>
      reason
        ? t("settings.tagRejectedWithReason", { value, reason })
        : t("settings.tagRejected", { value })
    )
    .join("; ")
);

const tags = computed({
  get: () => props.modelValue,
  set: (val) => {
    const candidates = [...new Set(val.map((s) => s.trim()).filter(Boolean))];
    const accepted: string[] = [];
    const rejectedNext: RejectedTag[] = [];
    for (const candidate of candidates) {
      const verdict = props.validate ? props.validate(candidate) : true;
      if (verdict === true) {
        accepted.push(candidate);
      } else {
        rejectedNext.push({
          value: candidate,
          reason: typeof verdict === "string" && verdict.trim() ? verdict : undefined,
        });
      }
    }
    rejected.value = rejectedNext;
    emit("update:modelValue", accepted);
  },
});

// Split on comma, semicolon, or newline
const delimiterRegExp = /[,\n;]+/;
</script>

<template>
  <div class="w-full space-y-1">
    <TagsInput
      v-model="tags"
      :disabled="disabled"
      :add-on-paste="true"
      :add-on-blur="true"
      :delimiter="delimiterRegExp"
      :class="
        cn(
          'w-full border-input/80 bg-background/75 dark:bg-input/40 shadow-[inset_0_1px_0_hsl(var(--background)/0.9)] backdrop-blur-sm transition-[color,box-shadow,border-color,background-color] p-1.5 min-h-[40px]',
          props.class
        )
      "
    >
      <TagsInputItem
        v-for="(item, index) in tags"
        :key="`${item}-${index}`"
        :value="item"
        :title="item"
        class="font-mono text-xs border border-border/50 bg-secondary/80 hover:bg-secondary py-0.5 pl-2 pr-1 h-6 max-w-full min-w-0 rounded-md"
      >
        <TagsInputItemText class="min-w-0 truncate px-0.5 text-xs text-foreground" />
        <TagsInputItemDelete
          :aria-label="t('common.removeItem', { name: item })"
          class="ml-1 shrink-0 text-muted-foreground hover:text-foreground hover:bg-muted-foreground/10 rounded-sm p-0.5"
        />
      </TagsInputItem>

      <TagsInputInput
        :placeholder="tags.length === 0 ? placeholder : ''"
        :aria-label="props.ariaLabel"
        class="font-mono text-xs placeholder:text-muted-foreground flex-1 min-w-[120px]"
      />
    </TagsInput>

    <p class="text-xs text-muted-foreground">{{ t("settings.tagInputHint", {}) }}</p>
    <p v-if="rejectionMessage" role="alert" class="text-xs text-status-error">
      {{ rejectionMessage }}
    </p>
  </div>
</template>
