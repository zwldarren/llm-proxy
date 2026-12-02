<script setup lang="ts">
/**
 * Model picker fallback, shared by the Chat and Images headers.
 *
 * Shown while the catalog is empty: loading, failed, or genuinely empty. A
 * failed load stays interactive (the list loads once per session, so it must be
 * retryable in place). A genuinely empty catalog is not retryable — there is
 * nothing to fetch — so it becomes a link to the page that fixes it.
 *
 * It wears the same chip surface as the picker it stands in for, so the header
 * does not change shape between "list loaded" and "list missing".
 */
import { AlertCircle, Loader2, RefreshCw, Settings } from "@lucide/vue";
import { computed } from "vue";
import { useI18n } from "vue-i18n";
import { RouterLink } from "vue-router";
import { HEADER_CHIP_CLASS } from "@/lib/controlMetric";

interface Props {
  /** A `/v1/models` call is in flight. */
  loading: boolean;
  /** Why the list is missing; distinguishes a failed load from an empty one. */
  error?: string | null;
  /** Placeholder copy, e.g. "Models unavailable — retry". */
  label: string;
  /**
   * Where to configure models when the catalog loaded successfully but holds
   * nothing. Omit for users who cannot configure models; the chip then stays a
   * plain status label.
   */
  to?: string;
}

const props = withDefaults(defineProps<Props>(), { error: null, to: undefined });

const emit = defineEmits<{ retry: [] }>();

const { t } = useI18n();

const isLink = computed(() => !props.loading && !props.error && Boolean(props.to));
</script>

<template>
  <RouterLink
    v-if="isLink"
    :to="props.to!"
    :class="[HEADER_CHIP_CLASS, 'touch-target min-w-0 font-mono text-[11px] text-muted-foreground']"
  >
    <span class="flex min-w-0 items-center gap-2">
      <Settings class="w-3 h-3 shrink-0 opacity-70" aria-hidden="true" />
      <span class="min-w-0 max-w-[200px] truncate">{{ label }}</span>
    </span>
  </RouterLink>

  <button
    v-else
    type="button"
    :disabled="loading"
    :aria-busy="loading"
    :aria-label="loading ? t('common.loading') : label"
    :title="loading ? t('common.loading') : label"
    :class="[
      HEADER_CHIP_CLASS,
      'touch-target min-w-0 font-mono text-[11px] font-medium enabled:cursor-pointer disabled:cursor-progress',
      error ? 'border-action-amber/50 text-action-amber' : 'text-muted-foreground',
    ]"
    @click="emit('retry')"
  >
    <span class="flex min-w-0 items-center gap-2">
      <Loader2 v-if="loading" class="w-3 h-3 shrink-0 animate-spin opacity-70" />
      <AlertCircle v-else-if="error" class="w-3 h-3 shrink-0" />
      <RefreshCw v-else class="w-3 h-3 shrink-0 opacity-70" />
      <span class="min-w-0 max-w-[200px] truncate">
        {{ loading ? `${t("common.loading")}…` : label }}
      </span>
    </span>
  </button>
</template>
