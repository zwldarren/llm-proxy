import { mount } from "@vue/test-utils";
import { describe, expect, it, vi } from "vitest";
import { h } from "vue";

vi.mock("vue-i18n", () => ({
  useI18n: () => ({ t: (key: string) => key }),
}));

vi.mock("vue-router", () => ({
  RouterLink: {
    props: ["to"],
    setup(_, { slots }) {
      return () => h("a", { class: "router-link" }, slots.default?.());
    },
  },
}));

import ModelPickerPlaceholder from "./ModelPickerPlaceholder.vue";

describe("ModelPickerPlaceholder", () => {
  it("centers the link fallback vertically with sans-serif text", () => {
    const wrapper = mount(ModelPickerPlaceholder, {
      props: { loading: false, label: "未配置图像模型", to: "/models" },
    });

    const link = wrapper.get("a");
    expect(link.classes()).toEqual(
      expect.arrayContaining(["flex", "items-center", "font-sans", "h-9"])
    );
    expect(link.text()).toBe("未配置图像模型");
  });

  it("centers the retry button vertically and emits retry on click", async () => {
    const wrapper = mount(ModelPickerPlaceholder, {
      props: { loading: false, error: "boom", label: "重试加载模型" },
    });

    const button = wrapper.get("button");
    expect(button.classes()).toEqual(
      expect.arrayContaining(["flex", "items-center", "font-sans", "h-9"])
    );
    await button.trigger("click");
    expect(wrapper.emitted("retry")).toHaveLength(1);
  });
});
