import { mount } from "@vue/test-utils";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { nextTick } from "vue";

vi.mock("vue-i18n", () => ({
  useI18n: () => ({ t: (key: string) => key }),
}));

import PaletteSelector from "./PaletteSelector.vue";

describe("PaletteSelector", () => {
  beforeEach(() => {
    window.localStorage.clear();
    document.documentElement.className = "dark";
    document.documentElement.removeAttribute("data-theme");
  });

  it("exposes a radiogroup with roving tabindex and applies clicks", async () => {
    const wrapper = mount(PaletteSelector);
    const radios = wrapper.findAll('[role="radio"]');

    expect(wrapper.get('[role="radiogroup"]')).toBeTruthy();
    expect(radios).toHaveLength(4);
    expect(radios[0]!.attributes("aria-checked")).toBe("true");
    expect(radios[0]!.attributes("tabindex")).toBe("0");
    expect(radios[1]!.attributes("tabindex")).toBe("-1");

    await radios[1]!.trigger("click");
    await nextTick();

    expect(radios[1]!.attributes("aria-checked")).toBe("true");
    expect(radios[0]!.attributes("aria-checked")).toBe("false");
    expect(radios[1]!.attributes("tabindex")).toBe("0");
    expect(document.documentElement.getAttribute("data-theme")).toBe("ocean");
  });

  it("selects and moves focus with arrow keys, wrapping at the ends", async () => {
    const wrapper = mount(PaletteSelector, { attachTo: document.body });
    const buttons = wrapper.findAll("button");
    (buttons[0]!.element as HTMLButtonElement).focus();

    await buttons[0]!.trigger("keydown", { key: "ArrowLeft" });
    expect(document.documentElement.getAttribute("data-theme")).toBe("graphite");
    expect(document.activeElement).toBe(buttons[3]!.element);

    await buttons[3]!.trigger("keydown", { key: "ArrowRight" });
    expect(document.documentElement.hasAttribute("data-theme")).toBe(false);
    expect(document.activeElement).toBe(buttons[0]!.element);

    await buttons[0]!.trigger("keydown", { key: "End" });
    expect(document.documentElement.getAttribute("data-theme")).toBe("graphite");
    expect(document.activeElement).toBe(buttons[3]!.element);

    wrapper.unmount();
  });
});
