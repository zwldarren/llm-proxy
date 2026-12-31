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
});
