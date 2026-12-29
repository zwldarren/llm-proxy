import { mount } from "@vue/test-utils";
import { nextTick } from "vue";
import { describe, expect, it } from "vitest";
import { ref } from "vue";
import i18n from "@/i18n";
import { TagsInput } from "@/components/ui/tags-input";
import TagsInputSimple from "@/components/ui/tags-input/TagsInputSimple.vue";
import { DEFAULT_MCP_SECURITY } from "@/constants/defaults";
import type { AutoSaveState } from "@/composables/useSettingAutoSave";
import type { McpSecurityPolicyConfig } from "@/types/schemas";
import McpSecuritySection from "./McpSecuritySection.vue";

function mountSection() {
  const autoSave = {
    state: ref<McpSecurityPolicyConfig>(structuredClone(DEFAULT_MCP_SECURITY)),
    pending: ref(false),
    error: ref(null),
  } as unknown as AutoSaveState<McpSecurityPolicyConfig>;
  return mount(McpSecuritySection, {
    props: { autoSave },
    global: { plugins: [i18n] },
  });
}

describe("McpSecuritySection", () => {
  it("groups tag policies under three h3 headings and caps tag list height", () => {
    const wrapper = mountSection();
    const groups = wrapper.findAll("section[aria-labelledby]");
    expect(groups).toHaveLength(3);
    expect(groups.map((group) => group.get("h3").text())).toEqual([
      "Stdio commands",
      "Environment keys",
      "Remote URL policy",
    ]);
    expect(wrapper.findAll(".max-h-40.overflow-y-auto")).toHaveLength(6);
  });

  it("surfaces rejected CIDRs inline with a reason instead of dropping them silently", async () => {
    const wrapper = mountSection();
    const cidrs = wrapper.findAllComponents(TagsInput).at(-1)!;
    const modelBefore = wrapper.findAllComponents(TagsInput).at(-1)!.props("modelValue");

    cidrs.vm.$emit("update:modelValue", [...(modelBefore as string[]), "10.0.0.0/33"]);
    await nextTick();

    const alert = wrapper.get('[role="alert"]');
    expect(alert.text()).toContain("10.0.0.0/33");
    expect(alert.text()).toContain("valid IPv4 or IPv6 CIDR");
    expect(cidrs.props("modelValue")).toEqual(modelBefore);
    expect(wrapper.text()).toContain("Press Enter or comma to add a tag");
  });

  it("uses string validation results as the rejection reason", async () => {
    const wrapper = mount(TagsInputSimple, {
      props: {
        modelValue: [],
        validate: (value: string) => (value === "ok" ? true : "Not a known command"),
      },
      global: { plugins: [i18n] },
    });
    wrapper.getComponent(TagsInput).vm.$emit("update:modelValue", ["bad-cmd"]);
    await nextTick();

    expect(wrapper.get('[role="alert"]').text()).toBe("bad-cmd was not added: Not a known command");
    expect(wrapper.emitted("update:modelValue")?.at(-1)).toEqual([[]]);
  });
});
