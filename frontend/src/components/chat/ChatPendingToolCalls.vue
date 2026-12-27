<script setup lang="ts">
import { Wrench } from "@lucide/vue";
import { useI18n } from "vue-i18n";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import type { ToolCall } from "@/types/schemas";

defineProps<{
  pendingToolCalls: ToolCall[];
}>();

const toolOutputs = defineModel<Record<string, string>>("toolOutputs", { required: true });

const emit = defineEmits<{
  cancel: [];
  submit: [];
}>();

const { t } = useI18n();
</script>

<template>
  <div
    class="flight-card p-4 border-status-warning/30 bg-status-warning/5 space-y-4 max-w-3xl w-full mx-auto animate-in fade-in slide-in-from-bottom-2 duration-300"
  >
    <div class="flex items-center gap-2 text-status-warning">
      <Wrench class="w-5 h-5" />
      <h2 class="font-semibold text-sm">{{ t("chat.requiredToolOutputs") }}</h2>
    </div>
    <p class="text-xs text-muted-foreground">
      {{ t("chat.toolOutputsDescription") }}
    </p>

    <div class="space-y-4">
      <div v-for="tc in pendingToolCalls" :key="tc.id" class="space-y-1.5">
        <div class="flex items-center justify-between">
          <span class="text-xs font-semibold text-foreground font-mono">
            {{ tc.function.name }}()
          </span>
          <span class="text-[11px] font-mono text-muted-foreground">
            {{ t("logs.requestId") }}: {{ tc.id }}
          </span>
        </div>
        <div
          class="bg-muted/30 p-2 rounded text-[11px] font-mono text-muted-foreground mb-1.5 border border-border/50 max-h-32 overflow-y-auto"
        >
          {{ t("chat.toolArguments") }} {{ tc.function.arguments }}
        </div>
        <Textarea
          v-model="toolOutputs[tc.id]"
          :placeholder="t('chat.toolOutputPlaceholder')"
          rows="3"
          class="font-mono text-xs bg-background"
        />
      </div>
    </div>

    <div class="flex justify-end gap-2">
      <Button variant="outline" size="sm" class="h-8 text-xs" @click="emit('cancel')">
        {{ t("common.cancel") }}
      </Button>
      <Button size="sm" class="h-8 text-xs" @click="emit('submit')">
        {{ t("chat.submitToolOutputs") }}
      </Button>
    </div>
  </div>
</template>
