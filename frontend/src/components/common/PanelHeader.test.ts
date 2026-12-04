import { mount } from "@vue/test-utils";
import { describe, expect, it, vi } from "vitest";
import { h } from "vue";

vi.mock("vue-i18n", () => ({ useI18n: () => ({ t: (key: string) => key }) }));

const StubIcon = { render: () => h("svg") };

import PanelHeader from "./PanelHeader.vue";

describe("PanelHeader", () => {
  it("reserves the 56px band by default so neighbouring panels share a baseline", () => {
    // Two of the four chart headers used to omit `min-h-14`, which started the
    // canvases 17px apart. The band is the default for that reason.
    const wrapper = mount(PanelHeader, { props: { title: "Usage trends" } });

    expect(wrapper.classes()).toContain("min-h-14");
  });

  it("drops the reserved band when the caller asks for the inline height", () => {
    const wrapper = mount(PanelHeader, {
      props: { title: "By provider", height: "inline" },
    });

    expect(wrapper.classes()).not.toContain("min-h-14");
  });

  it("renders the title with a tinted icon", () => {
    const wrapper = mount(PanelHeader, {
      props: { title: "By provider", icon: StubIcon, iconClass: "text-action-blue" },
    });

    expect(wrapper.find("h2").text()).toContain("By provider");
    expect(wrapper.find("svg").classes()).toContain("text-action-blue");
  });

  it("puts trailing controls in the second column", () => {
    const wrapper = mount(PanelHeader, {
      props: { title: "Usage trends" },
      slots: { default: () => h("button", { class: "probe" }, "requests") },
    });

    expect(wrapper.find("button.probe").exists()).toBe(true);
  });

  it("passes extra title content through the title slot", () => {
    const wrapper = mount(PanelHeader, {
      props: { title: "Token breakdown" },
      slots: { title: () => h("span", { class: "probe" }, "12.4k") },
    });

    expect(wrapper.find("h2 .probe").exists()).toBe(true);
  });

  it("omits the second column when there are no controls", () => {
    // An empty flex wrapper would still take the gap, pushing the title off
    // centre in a narrow panel.
    const wrapper = mount(PanelHeader, { props: { title: "By provider" } });

    expect(wrapper.element.children).toHaveLength(1);
  });
});
