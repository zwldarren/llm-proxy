import { mount } from "@vue/test-utils";
import { describe, expect, it } from "vitest";
import SettingsItem from "./SettingsItem.vue";

describe("SettingsItem", () => {
  it("exposes only the label for search and offers a focus target before the control", () => {
    const wrapper = mount(SettingsItem, {
      props: { title: "Extra Sensitive Keys", description: "A longer explanation." },
      slots: { action: '<input value="private">' },
      attachTo: document.body,
    });
    expect(wrapper.attributes("data-setting-title")).toBe("Extra Sensitive Keys");
    expect(wrapper.attributes("tabindex")).toBe("-1");
    (wrapper.element as HTMLElement).focus();
    expect(document.activeElement).toBe(wrapper.element);
    expect(wrapper.get(".control input").attributes("value")).toBe("private");
    wrapper.unmount();
  });

  it("keeps validation and details with the label, including on nested rows", () => {
    const wrapper = mount(SettingsItem, {
      props: { title: "Nested", variant: "nested", error: "Invalid", errorLive: true },
      slots: { action: '<button type="button">Retry</button>', details: "Help" },
    });
    expect(wrapper.get('[role="alert"]').text()).toBe("Invalid");
    expect(wrapper.get(".copy").text()).toContain("Help");
    expect(wrapper.get(".control").text()).toBe("Retry");
  });
});
