import { mount } from "@vue/test-utils";
import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("vue-i18n", () => ({
  useI18n: () => ({ t: (key: string) => key }),
}));

import PlaygroundModelPicker from "./PlaygroundModelPicker.vue";

describe("PlaygroundModelPicker", () => {
  afterEach(() => {
    document.body.innerHTML = "";
  });

  it("keeps selected model metadata out of the trigger and inside the popover footer", async () => {
    const wrapper = mount(PlaygroundModelPicker, {
      attachTo: document.body,
      props: {
        models: [{ id: "gpt-4o", provider: "openai" }],
        modelValue: "gpt-4o",
        selectedMeta: "128K · $2.5/$10/1M tokens",
      },
    });

    const trigger = wrapper.get("[data-slot='select-trigger']");
    expect(trigger.text()).toContain("gpt-4o");
    expect(trigger.text()).not.toContain("128K");
    expect(trigger.attributes("title")).toContain("128K");

    await trigger.trigger("click");
    await vi.waitFor(() => {
      const popover = document.body.querySelector("[data-slot='popover-content']");
      expect(popover?.textContent).toContain("128K · $2.5/$10/1M tokens");
    });

    wrapper.unmount();
  });

  it("opens a ChatGPT-style effort flyout submenu with default not sending anything", async () => {
    const wrapper = mount(PlaygroundModelPicker, {
      attachTo: document.body,
      props: {
        models: [
          { id: "gpt-4o", provider: "openai" },
          { id: "o3", provider: "openai" },
        ],
        modelValue: "gpt-4o",
        reasoningEffort: "",
        reasoningEffortEnabled: false,
      },
    });

    const trigger = wrapper.get("[data-slot='select-trigger']");
    expect(trigger.text()).toContain("gpt-4o");
    expect(trigger.text()).not.toContain("chat.selectModel");
    expect(trigger.find("[data-test='trigger-reasoning-effort']").exists()).toBe(false);

    await trigger.trigger("click");
    await vi.waitFor(() => {
      expect(document.body.querySelector("[data-test='reasoning-effort-section']")).toBeTruthy();
    });

    const rowButton = document.body.querySelector<HTMLButtonElement>(
      "[data-test='reasoning-effort-section'] button"
    )!;
    expect(rowButton.getAttribute("aria-expanded")).toBe("false");

    const openFlyout = async () => {
      rowButton.click();
      await vi.waitFor(() => {
        expect(document.querySelectorAll("[role='menuitemradio']").length).toBe(8);
      });
    };

    await openFlyout();
    const items = Array.from(document.querySelectorAll<HTMLElement>("[role='menuitemradio']"));
    expect(items.map((i) => i.dataset.effort)).toEqual([
      "default",
      "none",
      "minimal",
      "low",
      "medium",
      "high",
      "xhigh",
      "max",
    ]);
    // Default is checked by default; nothing is sent.
    expect(items[0].getAttribute("aria-checked")).toBe("true");

    document
      .querySelector<HTMLButtonElement>("[role='menuitemradio'][data-effort='none']")!
      .click();
    expect(wrapper.emitted("update:reasoningEffort")?.at(-1)).toEqual(["none"]);
    expect(wrapper.emitted("update:reasoningEffortEnabled")?.at(-1)).toEqual([true]);

    // Picking closes only the flyout; the model list popover stays open.
    await vi.waitFor(() => {
      expect(document.querySelectorAll("[role='menuitemradio']").length).toBe(0);
    });
    expect(document.body.querySelector("[data-test='reasoning-effort-section']")).toBeTruthy();

    await wrapper.setProps({ reasoningEffort: "none", reasoningEffortEnabled: true });
    expect(trigger.get("[data-test='trigger-reasoning-effort']").text()).toBe("· off");
    expect(document.querySelector("[data-test='effort-current-value']")?.textContent).toBe("off");

    await openFlyout();
    document
      .querySelector<HTMLButtonElement>("[role='menuitemradio'][data-effort='default']")!
      .click();
    expect(wrapper.emitted("update:reasoningEffort")?.at(-1)).toEqual([""]);
    expect(wrapper.emitted("update:reasoningEffortEnabled")?.at(-1)).toEqual([false]);

    wrapper.unmount();
  });

  it("hides the thinking-level section when reasoningEffort is not provided", async () => {
    const wrapper = mount(PlaygroundModelPicker, {
      attachTo: document.body,
      props: {
        models: [{ id: "dall-e-3", provider: "openai" }],
        modelValue: "dall-e-3",
      },
    });

    await wrapper.get("[data-slot='select-trigger']").trigger("click");
    await vi.waitFor(() => {
      expect(document.body.querySelector("[data-slot='popover-content']")).toBeTruthy();
    });
    expect(document.body.querySelector("[data-test='reasoning-effort-section']")).toBeNull();

    wrapper.unmount();
  });
});
