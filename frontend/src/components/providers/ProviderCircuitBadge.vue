<script setup lang="ts">
import { computed } from "vue";
import { useI18n } from "vue-i18n";
import type { CircuitStateLike, ProviderCircuitStatus } from "./providerStatus";
import { circuitStatusFor } from "./providerStatus";

const props = defineProps<{
  providerName: string;
  circuits: CircuitStateLike[];
}>();

const { t } = useI18n();

const status = computed<ProviderCircuitStatus>(() =>
  circuitStatusFor(props.providerName, props.circuits)
);

const dotClass = computed(() => {
  switch (status.value) {
    case "open":
      return "bg-status-error";
    case "half_open":
      return "bg-status-warning";
    case "closed":
      return "bg-status-success";
    default:
      return "bg-muted-foreground/40";
  }
});

const label = computed(() => {
  switch (status.value) {
    case "open":
      return t("circuitBreaker.stateOpen");
    case "half_open":
      return t("circuitBreaker.stateHalfOpen");
    case "closed":
      return t("circuitBreaker.stateClosed");
    default:
      return t("providers.circuitNotTracked");
  }
});
</script>

<template>
  <span
    class="inline-flex items-center gap-1.5 text-xs text-muted-foreground"
    :aria-label="t('providers.circuitStatusLabel', { state: label })"
    :title="t('providers.circuitStatusLabel', { state: label })"
  >
    <span class="size-2 shrink-0 rounded-full" :class="dotClass" aria-hidden="true" />
    <span>{{ label }}</span>
  </span>
</template>
