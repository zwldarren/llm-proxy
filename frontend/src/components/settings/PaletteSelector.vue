<script setup lang="ts">
import { Check } from "@lucide/vue";
import { ref } from "vue";
import { useI18n } from "vue-i18n";
import PalettePreview from "@/components/settings/PalettePreview.vue";
import { THEME_PALETTES, type ThemePalette } from "@/constants/themes";
import { useTheme } from "@/composables/useTheme";

const { t } = useI18n();
const { palette, setPalette } = useTheme();
const groupEl = ref<HTMLElement | null>(null);

const lastIndex = THEME_PALETTES.length - 1;

function onKeydown(event: KeyboardEvent, index: number) {
  let next: number;
  switch (event.key) {
    case "ArrowRight":
    case "ArrowDown":
      next = index >= lastIndex ? 0 : index + 1;
      break;
    case "ArrowLeft":
    case "ArrowUp":
      next = index <= 0 ? lastIndex : index - 1;
      break;
    case "Home":
      next = 0;
      break;
    case "End":
      next = lastIndex;
      break;
    default:
      return;
  }
  event.preventDefault();
  const nextPalette = THEME_PALETTES[next]!;
  setPalette(nextPalette.id);
  const buttons = groupEl.value?.querySelectorAll<HTMLButtonElement>('[role="radio"]');
  buttons?.[next]?.focus();
}

function choose(id: ThemePalette) {
  setPalette(id);
}
</script>

<template>
  <div
    ref="groupEl"
    role="radiogroup"
    :aria-label="t('settings.palette')"
    class="grid grid-cols-1 gap-3.5 sm:grid-cols-2"
  >
    <button
      v-for="(item, index) in THEME_PALETTES"
      :key="item.id"
      type="button"
      role="radio"
      :aria-checked="palette === item.id"
      :tabindex="palette === item.id ? 0 : -1"
      class="group relative flex cursor-pointer flex-col gap-3 rounded-xl border p-3 text-left transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background"
      :class="
        palette === item.id
          ? 'border-primary/70 bg-primary/[0.04] ring-1 ring-primary/30'
          : 'border-border/70 bg-transparent hover:border-border hover:bg-muted/30'
      "
      @click="choose(item.id)"
      @keydown="onKeydown($event, index)"
    >
      <span
        v-if="palette === item.id"
        class="absolute top-4 right-4 z-10 flex size-5 items-center justify-center rounded-full bg-primary text-primary-foreground ring-2 ring-card"
        aria-hidden="true"
      >
        <Check class="size-3" :stroke-width="3" />
      </span>

      <PalettePreview :light="item.preview.light" :dark="item.preview.dark" />

      <span class="block px-0.5 pb-0.5">
        <span class="flex items-center gap-2 text-sm font-semibold text-foreground">
          {{ t(item.nameKey) }}
          <span
            v-if="item.id === 'flight'"
            class="rounded-full bg-muted px-2 py-0.5 text-[11px] font-medium text-muted-foreground"
          >
            {{ t("theme.defaultBadge") }}
          </span>
        </span>
        <span class="mt-1 block text-xs leading-relaxed text-muted-foreground">
          {{ t(item.descriptionKey) }}
        </span>
      </span>
    </button>
  </div>
</template>
