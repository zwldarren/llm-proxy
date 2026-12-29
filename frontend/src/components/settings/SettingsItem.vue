<script setup lang="ts">
defineProps<{
  title: string;
  description?: string;
  variant?: "row" | "nested";
  loading?: boolean;
  error?: string | null;
  errorLive?: boolean;
  errorId?: string;
}>();
</script>

<template>
  <div
    tabindex="-1"
    :data-setting-title="title"
    :aria-busy="loading || undefined"
    class="setting-row grid items-center gap-x-4 gap-y-1 py-3.5 outline-offset-[-2px] focus-visible:outline-2 focus-visible:outline-ring"
    :class="variant === 'nested' && 'border-t border-border/45'"
  >
    <div class="min-w-0 text-sm font-semibold wrap-anywhere">{{ title }}</div>
    <div
      v-if="description || error || $slots.details"
      class="copy min-w-0 max-w-[65ch] space-y-1 text-[13px] leading-normal wrap-anywhere text-muted-foreground"
    >
      <p v-if="description">{{ description }}</p>
      <p
        v-if="error"
        :id="errorId"
        :role="errorLive ? 'alert' : undefined"
        class="text-status-error"
      >
        {{ error }}
      </p>
      <slot name="details" />
    </div>
    <div class="control flex min-w-0 flex-wrap items-center gap-2">
      <slot name="action" />
    </div>
  </div>
</template>

<style scoped>
/* Measure the form itself: the open sidebar and directory can take half the viewport. */
.setting-row {
  grid-template-columns: minmax(0, 1fr) auto;
}
.copy,
.control {
  grid-column: 1 / -1;
}
.control {
  margin-top: 0.25rem;
}
@container settings (width < 40rem) {
  .control:has(> [data-slot="switch"]) {
    grid-area: 1 / 2;
    margin-top: 0;
  }
}
@container settings (22rem <= width < 40rem) {
  .control:has(> [data-slot="input-group"]:only-child) {
    grid-area: 1 / 2;
    margin-top: 0;
  }
}
.control :deep([data-slot="switch"]) {
  position: relative;
}
.control :deep([data-slot="switch"]::after) {
  content: "";
  position: absolute;
  inset: -0.65rem 0 -0.65rem -0.75rem;
}
@container settings (min-width: 40rem) {
  .setting-row {
    grid-template-columns: minmax(15rem, 1fr) fit-content(52%);
  }
  .setting-row:has(.copy) > :first-child {
    align-self: end;
  }
  .copy {
    align-self: start;
    grid-column: 1;
  }
  .control {
    grid-area: 1 / 2 / span 2;
    justify-content: flex-end;
    margin-top: 0;
  }
}
</style>
