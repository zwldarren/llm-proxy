import { mount } from "@vue/test-utils";
import { describe, expect, it, vi } from "vitest";
import { h } from "vue";

vi.mock("vue-i18n", () => ({ useI18n: () => ({ t: (key: string) => key }) }));

import FlightCard from "./FlightCard.vue";

describe("FlightCard", () => {
  it("carries the panel surface for the default card variant", () => {
    const wrapper = mount(FlightCard);

    expect(wrapper.classes()).toContain("flight-card");
    expect(wrapper.element.tagName).toBe("SECTION");
  });

  it("merges a caller's layout classes instead of replacing the surface", () => {
    const wrapper = mount(FlightCard, {
      attrs: { class: "flex flex-col overflow-hidden" },
    });

    expect(wrapper.classes()).toContain("flight-card");
    expect(wrapper.classes()).toContain("overflow-hidden");
  });

  it("keeps the panel surface on the rail variant, only lightening its ground", () => {
    // The two telemetry rails under the KPI band reproduced the border and
    // background by hand and dropped `flight-card`, which is what carries the
    // dark-mode lit edge. They read flatter than the cards beside them. The
    // rail variant must therefore still ship `flight-card`.
    const wrapper = mount(FlightCard, { props: { variant: "rail" } });

    expect(wrapper.classes()).toContain("flight-card");
    expect(wrapper.classes()).toContain("bg-card/55");
  });

  it("paints no surface at all for the bare variant", () => {
    const wrapper = mount(FlightCard, { props: { variant: "bare" } });

    expect(wrapper.classes()).not.toContain("flight-card");
  });

  it("renders the requested element", () => {
    const wrapper = mount(FlightCard, { props: { as: "div" } });

    expect(wrapper.element.tagName).toBe("DIV");
  });

  it("renders its slot", () => {
    const wrapper = mount(FlightCard, {
      slots: { default: () => h("p", { class: "probe" }, "content") },
    });

    expect(wrapper.find("p.probe").text()).toBe("content");
  });
});
