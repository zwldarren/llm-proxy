<script setup lang="ts">
import { useI18n } from "vue-i18n";
import { CAPABILITY_META } from "@/components/plaza/capabilities";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import type { ModelCapability } from "@/types/schemas";

/**
 * Icon-only capability indicators with tooltips.
 * Each capability carries its semantic action tint in a small bordered tile so
 * the icon set reads as a classified rail rather than a row of loose glyphs.
 */
defineProps<{ capabilities: ModelCapability[] }>();

const { t } = useI18n();
</script>

<template>
  <span v-if="capabilities.length" class="inline-flex items-center gap-1 shrink-0">
    <Tooltip v-for="cap in capabilities" :key="cap">
      <TooltipTrigger as-child>
        <span
          role="img"
          class="inline-flex size-5 items-center justify-center rounded-[5px] border"
          :class="CAPABILITY_META[cap].badgeClass"
          :aria-label="t(CAPABILITY_META[cap].labelKey)"
        >
          <component :is="CAPABILITY_META[cap].icon" class="size-3" aria-hidden="true" />
        </span>
      </TooltipTrigger>
      <TooltipContent>{{ t(CAPABILITY_META[cap].labelKey) }}</TooltipContent>
    </Tooltip>
  </span>
</template>
