import { nextTick } from "vue";
import { beforeEach, describe, expect, it, vi } from "vitest";

async function freshThemeModule() {
  vi.resetModules();
  return import("./useTheme");
}

describe("useTheme palettes", () => {
  beforeEach(() => {
    window.localStorage.clear();
    localStorage.clear();
    document.documentElement.className = "";
    document.documentElement.removeAttribute("data-theme");
  });

  it("defaults to the Flight Plate palette without a data-theme attribute", async () => {
    const { useTheme } = await freshThemeModule();
    const { palette, theme, isDark } = useTheme();

    expect(palette.value).toBe("flight");
    expect(theme.value).toBe("dark");
    expect(isDark.value).toBe(true);
    expect(document.documentElement.classList.contains("dark")).toBe(true);
    expect(document.documentElement.hasAttribute("data-theme")).toBe(false);
  });

  it("applies a persisted palette on initialization", async () => {
    window.localStorage.setItem("llm-proxy:theme-palette", "ocean");
    const { useTheme } = await freshThemeModule();
    const { palette } = useTheme();

    expect(palette.value).toBe("ocean");
    expect(document.documentElement.getAttribute("data-theme")).toBe("ocean");
  });

  it("ignores an unknown persisted palette value", async () => {
    window.localStorage.setItem("llm-proxy:theme-palette", "not-a-palette");
    const { useTheme } = await freshThemeModule();
    const { palette } = useTheme();

    expect(palette.value).toBe("flight");
    expect(document.documentElement.hasAttribute("data-theme")).toBe(false);
  });

  it("persists palette changes independently of color mode", async () => {
    const { useTheme } = await freshThemeModule();
    const { setPalette, setTheme, palette, theme, isDark } = useTheme();

    setPalette("nebula");
    expect(palette.value).toBe("nebula");
    expect(document.documentElement.getAttribute("data-theme")).toBe("nebula");
    await nextTick();
    expect(window.localStorage.getItem("llm-proxy:theme-palette")).toBe("nebula");

    setTheme("light");
    expect(theme.value).toBe("light");
    expect(isDark.value).toBe(false);
    expect(document.documentElement.classList.contains("dark")).toBe(false);
    await nextTick();
    expect(document.documentElement.classList.contains("light")).toBe(false);
    // Palette survives a brightness switch.
    expect(document.documentElement.getAttribute("data-theme")).toBe("nebula");

    setPalette("flight");
    expect(document.documentElement.hasAttribute("data-theme")).toBe(false);
  });
});
