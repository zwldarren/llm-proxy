import { mount } from "@vue/test-utils";
import { describe, expect, it } from "vitest";
import i18n from "@/i18n";
import ServiceTierPricingEditor from "./ServiceTierPricingEditor.vue";

describe("ServiceTierPricingEditor", () => {
  it("shows a concise summary and keeps full tier rules behind a closed disclosure", () => {
    const wrapper = mount(ServiceTierPricingEditor, {
      props: { modelValue: null },
      global: { plugins: [i18n] },
    });

    expect(wrapper.text()).toContain(
      "Override token rates for requests sent with a specific service_tier name"
    );
    const details = wrapper.find("details");
    expect(details.exists()).toBe(true);
    expect(details.attributes("open")).toBeUndefined();
    expect(details.find("summary").text()).toBe("How service tiers are billed");
    expect(details.text()).toContain("experimental.modes");
    expect(details.text()).toContain("service_tier");
  });
});
