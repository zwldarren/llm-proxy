import { mount } from "@vue/test-utils";
import { describe, expect, it } from "vitest";
import { h } from "vue";

const StubIcon = { render: () => h("svg") };

import FilterPill from "./FilterPill.vue";

describe("FilterPill", () => {
  it("takes its row's 36px metric instead of the old 28px", () => {
    // The two copies pinned `h-7` inside an `h-10` tab row, 12px shorter than
    // the row it lives in — the drift DESIGN.md §Control metrics calls an
    // accident.
    const wrapper = mount(FilterPill, {
      props: { label: "4xx/5xx", icon: StubIcon, active: false, tone: "error" },
    });

    expect(wrapper.classes()).toContain("h-9");
    expect(wrapper.classes()).not.toContain("h-7");
  });

  it("keeps one type scale across viewports", () => {
    // Phone and desktop used `text-[11px]` and `text-xs` respectively, so the
    // same control was two sizes depending on the screen.
    const wrapper = mount(FilterPill, {
      props: { label: "Fallback", icon: StubIcon, active: false, tone: "corridor" },
    });

    expect(wrapper.classes()).toContain("text-xs");
    expect(wrapper.classes().some((c) => c.includes("11px"))).toBe(false);
  });

  it("reports its pressed state through aria-pressed", () => {
    const wrapper = mount(FilterPill, {
      props: { label: "4xx/5xx", icon: StubIcon, active: true, tone: "error" },
    });

    expect(wrapper.attributes("aria-pressed")).toBe("true");
  });

  it("tints by the condition it reports, not by selection", () => {
    // A triage filter reports a condition; the cobalt selection recipe would
    // make it look like a chosen value.
    const wrapper = mount(FilterPill, {
      props: { label: "Fallback", icon: StubIcon, active: true, tone: "corridor" },
    });

    expect(wrapper.classes().some((c) => c.startsWith("text-corridor-magenta"))).toBe(true);
    expect(wrapper.classes().some((c) => c.startsWith("text-primary"))).toBe(false);
  });

  it("stays quiet at rest", () => {
    const wrapper = mount(FilterPill, {
      props: { label: "4xx/5xx", icon: StubIcon, active: false, tone: "error" },
    });

    expect(wrapper.classes()).toContain("bg-transparent");
    expect(wrapper.find("svg").classes()).toContain("size-3.5");
  });

  it("always renders its label, because the tint is redundant", () => {
    const wrapper = mount(FilterPill, {
      props: { label: "Fallback", icon: StubIcon, active: true, tone: "corridor" },
    });

    expect(wrapper.text()).toContain("Fallback");
  });
});
