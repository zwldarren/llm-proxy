<script setup lang="ts">
import { Keyboard, Palette } from "@lucide/vue";
import { useI18n } from "vue-i18n";
import PanelSection from "@/components/common/PanelSection.vue";
import PaletteSelector from "@/components/settings/PaletteSelector.vue";
import ThemeSelector from "@/components/settings/ThemeSelector.vue";
import LanguageSelector from "@/components/settings/LanguageSelector.vue";
import { COMMAND_PALETTE_KEY_HINT } from "@/composables/useCommandPalette";

const { t } = useI18n();
</script>

<template>
  <!-- Personal, browser-stored preferences: they belong to the account, not to
       the instance configuration on /config/settings. -->
  <PanelSection
    id="appearance"
    :title="t('account.appearance')"
    :description="t('account.appearanceDescription')"
    :icon="Palette"
  >
    <div class="text-sm">
      <div class="flex flex-wrap items-center justify-between gap-3">
        <div class="min-w-0">
          <span class="block text-sm font-medium text-foreground">
            {{ t("settings.colorMode") }}
          </span>
          <span class="mt-0.5 block text-xs text-muted-foreground">
            {{ t("settings.colorModeDescription") }}
          </span>
        </div>
        <ThemeSelector />
      </div>

      <div class="mt-6 border-t border-border/50 pt-6">
        <div class="min-w-0">
          <span class="block text-sm font-medium text-foreground">
            {{ t("settings.palette") }}
          </span>
          <span class="mt-0.5 block text-xs text-muted-foreground">
            {{ t("settings.paletteDescription") }}
          </span>
        </div>

        <PaletteSelector class="mt-4" />

        <p class="mt-3.5 flex items-center gap-2 text-xs text-muted-foreground">
          <Keyboard class="size-3.5 shrink-0 text-muted-foreground/80" aria-hidden="true" />
          <span>
            {{
              t("settings.paletteShortcutHint", {
                shortcut: COMMAND_PALETTE_KEY_HINT,
              })
            }}
          </span>
        </p>
      </div>

      <div
        class="mt-6 flex flex-wrap items-center justify-between gap-3 border-t border-border/50 pt-6"
      >
        <div class="min-w-0">
          <span class="block text-sm font-medium text-foreground">
            {{ t("settings.language") }}
          </span>
          <span class="mt-0.5 block text-xs text-muted-foreground">
            {{ t("settings.languageDescription") }}
          </span>
        </div>
        <LanguageSelector />
      </div>
    </div>
  </PanelSection>
</template>
