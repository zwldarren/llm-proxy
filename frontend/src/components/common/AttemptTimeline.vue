<script setup lang="ts">
import { computed, ref, type Component } from "vue";
import { useI18n } from "vue-i18n";
import type { FallbackAttempt, RetryAttempt } from "@/types/schemas";
import { bodySentinel, bodySentinelMessage, safeStringify } from "@/utils/logFormat";

type AttemptEntry = FallbackAttempt | RetryAttempt;

const props = defineProps<{
  attempts: AttemptEntry[];
  icon: Component;
  iconAnimated?: boolean;
  title: string;
  successText: string;
  failureText: string;
  showMoreText: string;
  statusCode?: number | null;
  displayLimit?: number;
  /**
   * Corridor identity for the timeline chrome: provider handoffs are magenta,
   * same-provider retries stay amber. The outcome line still uses the status
   * colors — the tone only names which kind of detour this was.
   */
  tone?: "fallback" | "retry";
}>();

const { t } = useI18n();

const isFallback = computed(() => props.tone === "fallback");
const toneClasses = computed(() =>
  isFallback.value
    ? {
        frame: "border-corridor-magenta/25 bg-corridor-magenta/5",
        header: "bg-corridor-magenta/10 border-corridor-magenta/20",
        icon: "text-corridor-magenta",
        rail: "border-corridor-magenta/35",
        dot: "border-corridor-magenta/60 bg-background ring-corridor-magenta/20",
        attempt: "border-corridor-magenta/15 hover:border-corridor-magenta/35",
        more: "hover:text-corridor-magenta hover:border-corridor-magenta/40",
      }
    : {
        frame: "border-action-amber/25 bg-action-amber/5",
        header: "bg-action-amber/10 border-action-amber/20",
        icon: "text-action-amber",
        rail: "border-action-amber/35",
        dot: "border-action-amber/60 bg-background ring-action-amber/20",
        attempt: "border-action-amber/15 hover:border-action-amber/35",
        more: "hover:text-action-amber hover:border-action-amber/40",
      }
);

const DISPLAY_LIMIT = props.displayLimit ?? 20;
const showAll = ref(false);

const visible = computed(() => {
  if (!Array.isArray(props.attempts)) return [];
  if (showAll.value || props.attempts.length <= DISPLAY_LIMIT) {
    return props.attempts;
  }
  return props.attempts.slice(0, DISPLAY_LIMIT);
});

const hasMore = computed(() => {
  return Array.isArray(props.attempts) && props.attempts.length > DISPLAY_LIMIT;
});

const isSuccess = computed(() => {
  const code = props.statusCode;
  return typeof code === "number" && code >= 200 && code < 300;
});

// With body logging off the backend replaces attempt error text with a marker
// object. Only explain a real sentinel; any other object is stringified so a
// structured error is shown rather than mislabelled as "bodies disabled".
const errorMessageText = (attempt: AttemptEntry): string | null => {
  const message = attempt.error_message as unknown;
  if (typeof message === "string") return message;
  const sentinel = bodySentinel(message);
  if (sentinel) return bodySentinelMessage(sentinel, t);
  return safeStringify(message) ?? null;
};

// Resolve each attempt's error text once (the template used to call
// ``errorMessageText`` twice per row), keyed to the visible slice.
const visibleWithErrors = computed(() =>
  visible.value.map((attempt) => ({ attempt, errorText: errorMessageText(attempt) }))
);
</script>

<template>
  <div v-if="attempts.length > 0" :class="['rounded-lg border overflow-hidden', toneClasses.frame]">
    <div
      :class="['flex items-center gap-2 px-3 sm:px-4 py-2.5 sm:py-3 border-b', toneClasses.header]"
    >
      <component
        :is="icon"
        :class="[
          'w-3.5 h-3.5 sm:w-4 sm:h-4 shrink-0',
          toneClasses.icon,
          { 'animate-spin-slow': iconAnimated },
        ]"
      />
      <h3 class="text-xs sm:text-sm font-semibold text-foreground">
        {{ title }}
      </h3>
    </div>
    <div class="px-3 sm:px-4 py-3 sm:py-4">
      <p class="text-[11px] sm:text-xs font-medium mb-3">
        <span v-if="isSuccess" class="text-status-success">
          {{ t(successText, { count: attempts.length }) }}
        </span>
        <span v-else class="text-status-error">
          {{ t(failureText, { count: attempts.length }) }}
        </span>
      </p>

      <!-- Vertical Timeline -->
      <div :class="['relative pl-6 border-l-2 space-y-4 ml-2.5', toneClasses.rail]">
        <div
          v-for="({ attempt, errorText }, index) in visibleWithErrors"
          :key="index"
          :class="[
            'relative p-3 rounded-lg bg-background/50 border transition-colors',
            toneClasses.attempt,
          ]"
        >
          <!-- Timeline dot node -->
          <div
            :class="[
              'absolute -left-[25px] top-4 w-2.5 h-2.5 rounded-full border-2 ring-1',
              toneClasses.dot,
            ]"
            aria-hidden="true"
          />
          <div class="flex items-start justify-between gap-2">
            <div class="flex items-center gap-1.5 min-w-0">
              <span class="font-mono text-xs font-semibold text-foreground truncate">
                {{ attempt.provider }}
              </span>
              <!-- Slot for per-attempt extra info (e.g. provider_type badge, attempt label) -->
              <slot name="attempt-meta" :attempt="attempt" />
            </div>
            <span
              v-if="attempt.status_code"
              class="font-mono text-xs font-semibold px-1.5 py-0.5 bg-muted/60 border rounded text-muted-foreground shrink-0"
            >
              {{ attempt.status_code }}
            </span>
          </div>
          <div
            v-if="attempt.error_type"
            class="text-xs text-muted-foreground/90 font-medium mt-1.5"
          >
            {{ t("logs.attemptErrorType") }}:
            <span class="font-mono text-[11px] text-foreground/80">{{ attempt.error_type }}</span>
          </div>
          <div
            v-if="errorText"
            class="text-xs text-muted-foreground mt-1 bg-status-error/5 dark:bg-status-error/10 border border-status-error/15 p-2 rounded break-all"
          >
            {{ errorText }}
          </div>
        </div>

        <!-- Show more button -->
        <button
          v-if="hasMore && !showAll"
          @click="showAll = true"
          :class="[
            'w-full text-xs font-semibold text-muted-foreground py-2 rounded-lg border border-dashed border-border/30 transition-colors cursor-pointer',
            toneClasses.more,
          ]"
        >
          {{ t(showMoreText, { count: attempts.length - DISPLAY_LIMIT }) }}
        </button>
      </div>
    </div>
  </div>
</template>

<style scoped>
@media (prefers-reduced-motion: reduce) {
  .animate-spin-slow {
    animation: none;
  }
}
</style>
