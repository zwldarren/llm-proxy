<script setup lang="ts">
defineProps<{
  id: string;
  title: string;
  description?: string;
}>();
</script>

<template>
  <section :id="id" :aria-labelledby="`${id}-title`" class="scroll-mt-6">
    <div class="mb-4 border-b border-border pb-3">
      <div class="flex flex-wrap items-center gap-2">
        <h2 :id="`${id}-title`" class="text-sm font-semibold text-primary-ink">{{ title }}</h2>
        <slot name="badge" />
      </div>
      <p v-if="description" class="mt-1 max-w-[70ch] text-xs leading-relaxed text-muted-foreground">
        {{ description }}
      </p>
    </div>
    <slot />
  </section>
</template>
