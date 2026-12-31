<script setup lang="ts">
import { Wrench } from "@lucide/vue";
import { computed } from "vue";
import { useI18n } from "vue-i18n";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import type { ToolCall } from "@/types/schemas";

const props = defineProps<{
  pendingToolCalls: ToolCall[];
}>();

const toolOutputs = defineModel<Record<string, string>>("toolOutputs", { required: true });

const emit = defineEmits<{
  cancel: [];
  submit: [];
}>();

const { t } = useI18n();

/** Blank is allowed (submits `{}`); non-blank must parse as valid JSON. */
const isOutputValid = (id: string): boolean => {
  const raw = (toolOutputs.value[id] ?? "").trim();
  if (!raw) return true;
  try {
    JSON.parse(raw);
    return true;
  } catch {
    return false;
  }
};

const hasInvalidOutputs = computed(() =>
  props.pendingToolCalls.some((tc) => tc.id && !isOutputValid(tc.id))
);
</script>

<template>
  <div
    class="flight-card p-4 border-status-warning/30 bg-status-warning/5 space-y-4 max-w-3xl w-full mx-auto animate-in fade-in slide-in-from-bottom-2 duration-300"
    role="region"
    :aria-label="t('chat.requiredToolOutputs')"
  >
    <div class="flex items-center gap-2 text-status-warning">
      <Wrench class="w-5 h-5" />
      <h2 class="font-semibold text-base">{{ t("chat.requiredToolOutputs") }}</h2>
    </div>
    <p class="text-xs text-muted-foreground">
      {{ t("chat.toolOutputsDescription") }}
    </p>
    <p class="text-xs text-muted-foreground">
      {{ t("chat.toolOutputsJsonHint") }}
    </p>

    <div class="space-y-4">
      <div v-for="tc in pendingToolCalls" :key="tc.id" class="space-y-1.5">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <span class="text-xs font-semibold text-foreground font-mono">
            {{ tc.function.name }}()
          </span>
          <span class="text-xs font-mono text-muted-foreground">
            {{ t("chat.toolCallIdLabel") }}: {{ tc.id }}
          </span>
        </div>
        <div
          class="bg-muted/30 p-2 rounded text-xs font-mono text-muted-foreground mb-1.5 border border-border/50 max-h-32 overflow-y-auto break-all"
        >
          {{ t("chat.toolArguments") }} {{ tc.function.arguments }}
        </div>
        <Textarea
          v-model="toolOutputs[tc.id]"
          :placeholder="t('chat.toolOutputPlaceholder')"
          :aria-label="`${tc.function.name} ${t('chat.toolCallIdLabel')}`"
          :aria-invalid="!isOutputValid(tc.id)"
          rows="3"
          class="font-mono text-xs bg-background"
        />
        <p v-if="!isOutputValid(tc.id)" role="alert" class="text-xs text-status-error">
          {{ t("chat.toolOutputInvalidJson") }}
        </p>
      </div>
    </div>

    <div class="flex justify-end gap-2">
      <Button variant="outline" size="sm" class="h-8 text-xs" @click="emit('cancel')">
        {{ t("chat.cancelToolCalls") }}
      </Button>
      <Button size="sm" class="h-8 text-xs" :disabled="hasInvalidOutputs" @click="emit('submit')">
        {{ t("chat.submitToolOutputs") }}
      </Button>
    </div>
  </div>
</template>
