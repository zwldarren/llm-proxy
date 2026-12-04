<script setup lang="ts">
import { computed } from "vue";
import { useI18n } from "vue-i18n";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { ABSENT_METRIC } from "@/utils/format";
import type { ModelProviderMapping } from "@/types/schemas";

/**
 * Clickable provider list for model rows: the first three names filter the
 * view on click, the rest collapse into a "+N" counter, and an en dash shows
 * when the model has no providers. Text size is inherited from the caller.
 * `nowrap` clips to a single line (list rows); the default wraps (table cells).
 */
const props = withDefaults(defineProps<{ providers: ModelProviderMapping[]; nowrap?: boolean }>(), {
  nowrap: false,
});

const emit = defineEmits<{ filter: [provider: string] }>();

const { t } = useI18n();

const visibleProviders = computed(() => props.providers.slice(0, 3));
</script>

<template>
  <div
    class="flex items-center gap-1 font-mono text-muted-foreground"
    :class="nowrap ? 'flex-nowrap overflow-hidden' : 'flex-wrap'"
  >
    <template v-if="providers.length > 0">
      <template v-for="(p, i) in visibleProviders" :key="p.provider_name">
        <span v-if="i > 0" class="text-border" aria-hidden="true">·</span>
        <Tooltip>
          <TooltipTrigger as-child>
            <button
              type="button"
              class="rounded-sm transition-colors hover:text-foreground hover:underline underline-offset-2 focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
              :aria-label="t('models.filterByProvider') + ': ' + p.provider_name"
              @click.stop="emit('filter', p.provider_name)"
            >
              {{ p.provider_name }}
            </button>
          </TooltipTrigger>
          <TooltipContent>
            {{ t("models.filterByProvider") + ": " + p.provider_name }}
          </TooltipContent>
        </Tooltip>
      </template>
      <span v-if="providers.length > 3" class="text-muted-foreground">
        +{{ providers.length - 3 }}
      </span>
    </template>
    <!-- One glyph for "no value" across every table: see ABSENT_METRIC. -->
    <span v-else>{{ ABSENT_METRIC }}</span>
  </div>
</template>
