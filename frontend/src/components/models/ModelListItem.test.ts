import { mount } from "@vue/test-utils";
import { describe, expect, it, vi } from "vitest";
import i18n from "@/i18n";
import type { ModelRead } from "@/types/schemas";

vi.mock("@/components/ui/tooltip", () => ({
  __esModule: true,
  Tooltip: { inheritAttrs: false, template: "<div><slot /></div>" },
  TooltipTrigger: { inheritAttrs: false, template: "<div><slot /></div>" },
  TooltipContent: { inheritAttrs: false, template: "<div><slot /></div>" },
}));

import ModelListItem from "./ModelListItem.vue";

describe("ModelListItem capability accessibility and type size", () => {
  it("renders one sr-only capability list per row and keeps tier text at 11px", () => {
    const model: ModelRead = {
      id: 1,
      name: "gpt-4o",
      providers: [{ provider_name: "openai", provider_model_name: "gpt-4o", priority: 0 }],
      capabilities: ["vision", "reasoning"],
      auto_eligible: true,
      quality_tier: "PREMIUM",
    };
    const wrapper = mount(ModelListItem, {
      props: { model },
      global: {
        plugins: [i18n],
        stubs: {
          ModelIcon: true,
          ModelPricingCell: true,
          ModelProviderList: true,
          ModelStatusChip: true,
        },
      },
    });

    const srLists = wrapper.findAll(".sr-only");
    expect(srLists).toHaveLength(1);
    expect(srLists[0]!.text()).toBe("Capabilities: Image input, Reasoning");
    expect(wrapper.text()).toContain("Premium");
    expect(wrapper.html()).not.toContain("text-[10px]");
  });
});
