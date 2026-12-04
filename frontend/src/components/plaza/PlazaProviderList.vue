<script setup lang="ts">
import { computed } from "vue";
import BrandMark from "@/components/common/BrandMark.vue";
import { providerIcon } from "@/utils/icons";

/**
 * Provider presentation for the catalog rows: a brand mark plus the provider
 * name in IBM Plex Mono. Marks are resolved once here and handed to BrandMark,
 * which owns the frame, theming and fallback.
 */
const props = withDefaults(defineProps<{ names: string[]; max?: number; nowrap?: boolean }>(), {
  max: 3,
  nowrap: false,
});

const marks = computed(() =>
  props.names.slice(0, props.max).map((name) => ({ name, icon: providerIcon({ name }) }))
);
const rest = computed(() => props.names.slice(props.max));
</script>

<template>
  <span
    class="flex min-w-0 items-center gap-x-2 gap-y-1 font-mono text-[11px] text-muted-foreground"
    :class="nowrap ? 'flex-nowrap overflow-hidden' : 'flex-wrap'"
  >
    <span v-for="mark in marks" :key="mark.name" class="inline-flex min-w-0 items-center gap-1">
      <BrandMark :icon="mark.icon" :label="mark.name" size="xs" />
      <span class="truncate">{{ mark.name }}</span>
    </span>
    <span v-if="rest.length" class="shrink-0 text-muted-foreground">
      +{{ rest.length }}
      <span class="sr-only">{{ rest.join(", ") }}</span>
    </span>
    <span v-if="names.length === 0">—</span>
  </span>
</template>
