import { createGlobalState, useColorMode, useStorage } from "@vueuse/core";
import { computed, watch } from "vue";
import { DEFAULT_THEME_PALETTE, isThemePalette, type ThemePalette } from "@/constants/themes";
import { STORAGE_KEYS } from "@/constants/storageKeys";

export type Theme = "light" | "dark" | "system";
export type { ThemePalette };

const useGlobalThemeState = createGlobalState(() => {
  const mode = useColorMode({
    storageKey: STORAGE_KEYS.COLOR_MODE,
    initialValue: "dark",
    disableTransition: false,
    // The sync watcher below owns <html> classes so VueUse does not write them post-flush.
    onChanged: () => undefined,
  });

  const paletteStorage = useStorage<string>(STORAGE_KEYS.THEME_PALETTE, DEFAULT_THEME_PALETTE);

  const palette = computed<ThemePalette>({
    get: () =>
      isThemePalette(paletteStorage.value) ? paletteStorage.value : DEFAULT_THEME_PALETTE,
    set: (value: ThemePalette) => {
      paletteStorage.value = value;
    },
  });

  const isDark = computed(() => mode.state.value === "dark");

  // Sync DOM classes/attributes before reactive consumers (Chart.js palette
  // computed, inline canvas painters) read CSS custom properties.
  if (typeof document !== "undefined") {
    watch(
      [isDark, palette],
      ([dark, currentPalette]) => {
        const root = document.documentElement;
        root.classList.toggle("dark", dark);
        if (currentPalette === DEFAULT_THEME_PALETTE) {
          root.removeAttribute("data-theme");
        } else {
          root.setAttribute("data-theme", currentPalette);
        }
      },
      { immediate: true, flush: "sync" }
    );
  }

  return { mode, palette, isDark };
});

export const initializeTheme = () => {
  useGlobalThemeState();
};

export function useTheme() {
  const { mode, palette, isDark } = useGlobalThemeState();

  const theme = computed<Theme>({
    get: () => {
      const raw: string = mode.store.value;
      if (raw === "auto") return "system";
      return raw as Theme;
    },
    set: (v: Theme) => {
      mode.store.value = v === "system" ? "auto" : v;
    },
  });

  const setTheme = (newTheme: Theme) => {
    theme.value = newTheme;
  };

  const setPalette = (newPalette: ThemePalette) => {
    palette.value = newPalette;
  };

  return {
    theme,
    setTheme,
    isDark,
    palette,
    setPalette,
  };
}
