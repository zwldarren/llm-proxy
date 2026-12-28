<script setup lang="ts">
defineProps<{ title: string; description?: string; grouped?: boolean }>();
</script>

<template>
  <section class="@container/settings">
    <div class="flex flex-wrap items-center justify-between gap-2">
      <h2
        tabindex="-1"
        class="brand-heading rounded-sm text-xl font-semibold focus-visible:outline-2 focus-visible:outline-offset-[-1px] focus-visible:outline-ring max-md:sr-only"
      >
        {{ title }}
      </h2>
      <slot name="actions" />
    </div>
    <p v-if="description" class="mt-1 max-w-[70ch] text-sm leading-relaxed text-muted-foreground">
      {{ description }}
    </p>
    <div :class="!grouped && 'mt-4 divide-y divide-border/55 border-t border-border/70'">
      <slot />
    </div>
  </section>
</template>
