<script setup lang="ts">
import { computed } from "vue";
import { useI18n } from "vue-i18n";
import { useMcpServerRow } from "@/composables/useMcpServerRow";
import type { McpServerCapabilities, McpServerRead, McpServerStatus } from "@/types/schemas";

const props = defineProps<{
  server: McpServerRead;
  status?: McpServerStatus;
  isLoading?: boolean;
  serverCapabilities?: McpServerCapabilities;
  capabilitiesFailed?: boolean;
}>();

const emit = defineEmits<{
  open: [tab: "tools" | "prompts" | "resources"];
}>();

const { t } = useI18n();
const { toolsCount, promptsCount, resourcesCount, showCapabilities } = useMcpServerRow(
  () => props.server,
  () => props.status,
  () => props.serverCapabilities
);

const isEmpty = computed(
  () => toolsCount.value === 0 && promptsCount.value === 0 && resourcesCount.value === 0
);
</script>

<template>
  <div v-if="showCapabilities" class="flex items-center gap-1.5 flex-wrap">
    <button
      v-if="toolsCount > 0"
      class="inline-flex touch-target items-center gap-1 rounded-full border border-border/60 bg-background/55 px-2 py-0 text-[11px] font-medium transition-colors hover:border-border/80 hover:bg-muted/10 hover:text-foreground disabled:cursor-not-allowed disabled:opacity-50 max-sm:min-h-11 max-sm:px-3 focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
      :disabled="isLoading"
      @click.stop="emit('open', 'tools')"
    >
      <span class="font-mono tabular-nums">{{ toolsCount }}</span> {{ t("mcpServers.tools") }}
    </button>
    <button
      v-if="promptsCount > 0"
      class="inline-flex touch-target items-center gap-1 rounded-full border border-border/60 bg-background/55 px-2 py-0 text-[11px] font-medium transition-colors hover:border-border/80 hover:bg-muted/10 hover:text-foreground disabled:cursor-not-allowed disabled:opacity-50 max-sm:min-h-11 max-sm:px-3 focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
      :disabled="isLoading"
      @click.stop="emit('open', 'prompts')"
    >
      <span class="font-mono tabular-nums">{{ promptsCount }}</span> {{ t("mcpServers.prompts") }}
    </button>
    <button
      v-if="resourcesCount > 0"
      class="inline-flex touch-target items-center gap-1 rounded-full border border-border/60 bg-background/55 px-2 py-0 text-[11px] font-medium transition-colors hover:border-border/80 hover:bg-muted/10 hover:text-foreground disabled:cursor-not-allowed disabled:opacity-50 max-sm:min-h-11 max-sm:px-3 focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
      :disabled="isLoading"
      @click.stop="emit('open', 'resources')"
    >
      <span class="font-mono tabular-nums">{{ resourcesCount }}</span>
      {{ t("mcpServers.resources") }}
    </button>
    <span v-if="capabilitiesFailed" class="text-[11px] text-status-error italic">{{
      t("mcpServers.capabilitiesFailed")
    }}</span>
    <span v-else-if="isEmpty" class="text-[11px] text-muted-foreground italic">—</span>
  </div>
</template>
