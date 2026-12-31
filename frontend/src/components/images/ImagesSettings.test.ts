import { mount } from "@vue/test-utils";
import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("vue-i18n", () => ({ useI18n: () => ({ t: (k: string) => k }) }));

import ImagesSettings from "./ImagesSettings.vue";

/** Every v-model the drawer owns, at its default. */
function render(props: Record<string, unknown> = {}) {
  return mount(ImagesSettings, {
    attachTo: document.body,
    props: {
      open: true,
      numberOfImages: 3,
      size: "auto",
      quality: "auto",
      background: null,
      moderation: null,
      outputCompression: 80,
      outputFormat: "webp",
      frameCount: null,
      frameDurationMs: null,
      ...props,
    },
  });
}

afterEach(() => {
  document.body.innerHTML = "";
});

describe("ImagesSettings format constraints", () => {
  it("uses a modal Sheet dialog that closes on Escape", async () => {
    const wrapper = render();
    await new Promise((r) => setTimeout(r, 30));

    const sheet = document.querySelector<HTMLElement>('[data-slot="sheet-content"]');
    expect(sheet).toBeTruthy();
    expect(sheet!.getAttribute("role")).toBe("dialog");
    expect(sheet!.getAttribute("aria-modal")).toBe("true");

    document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
    await new Promise((r) => setTimeout(r, 20));
    expect(wrapper.emitted("update:open")?.some((args) => args[0] === false)).toBe(true);
    wrapper.unmount();
  });

  it("locks the count to 1 for SVG and restores the user's choice afterwards", async () => {
    const wrapper = render({ outputFormat: "png", numberOfImages: 3 });

    await wrapper.setProps({ outputFormat: "svg" });
    expect(wrapper.emitted("update:numberOfImages")?.at(-1)).toEqual([1]);

    await wrapper.setProps({ outputFormat: "webp" });
    expect(wrapper.emitted("update:numberOfImages")?.at(-1)).toEqual([3]);
    wrapper.unmount();
  });

  it("clears compression when switching away from JPEG/WebP", async () => {
    for (const format of ["png", "gif", "svg", null]) {
      const wrapper = render({ outputFormat: "jpeg", outputCompression: 80 });
      await wrapper.setProps({ outputFormat: format });
      expect(wrapper.emitted("update:outputCompression")?.at(-1)).toEqual([null]);
      wrapper.unmount();
      document.body.innerHTML = "";
    }
  });

  it("does not offer a dead partial-images control on non-streaming runs", async () => {
    const wrapper = render({ outputFormat: "png" });
    await new Promise((r) => setTimeout(r, 20));

    const sheet = document.querySelector<HTMLElement>('[data-slot="sheet-content"]');
    expect(sheet!.textContent).not.toContain("images.partialImages");
    expect(sheet!.querySelectorAll("input")).toHaveLength(1);
    wrapper.unmount();
  });
});
