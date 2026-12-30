// frontend/src/components/usage/UsageByProvider.test.ts
import { mount } from "@vue/test-utils";
import { describe, expect, it, vi } from "vitest";
import { defineComponent, h } from "vue";

vi.mock("vue-i18n", () => ({ useI18n: () => ({ t: (k: string) => k }) }));
vi.mock("@/composables/useTheme", () => ({ useTheme: () => ({ isDark: { value: false } }) }));
vi.mock("@lucide/vue", () => {
  const Stub = () => null;
  return { ArrowDown: Stub, ArrowUp: Stub, ChevronRight: Stub, Database: Stub };
});

// Stub ScrollArea + Tooltip* so list rows render directly.
const ScrollAreaStub = defineComponent({
  name: "ScrollArea",
  setup(_, { slots }) {
    return () => h("div", slots.default?.());
  },
});
const TooltipProviderStub = defineComponent({
  name: "TooltipProvider",
  setup(_, { slots }) {
    return () => h("div", slots.default?.());
  },
});
const TooltipStub = defineComponent({
  name: "Tooltip",
  setup(_, { slots }) {
    return () => h("span", slots.default?.());
  },
});
const TooltipTriggerStub = defineComponent({
  name: "TooltipTrigger",
  setup(_, { slots }) {
    return () => h("span", slots.default?.());
  },
});
const TooltipContentStub = defineComponent({
  name: "TooltipContent",
  setup(_, { slots }) {
    return () => h("span", slots.default?.());
  },
});

import UsageByProvider from "./UsageByProvider.vue";

const fixture = [
  {
    provider: "anthropic",
    requests: 100,
    cost: 1,
    input_tokens: 10,
    output_tokens: 10,
    cache_creation_tokens: 0,
    cache_read_tokens: 0,
    cached_prompt_tokens: 0,
  },
  {
    provider: "openai",
    requests: 500,
    cost: 5,
    input_tokens: 10,
    output_tokens: 10,
    cache_creation_tokens: 0,
    cache_read_tokens: 0,
    cached_prompt_tokens: 0,
  },
  {
    provider: "gemini",
    requests: 50,
    cost: 9,
    input_tokens: 10,
    output_tokens: 10,
    cache_creation_tokens: 0,
    cache_read_tokens: 0,
    cached_prompt_tokens: 0,
  },
];

const RouterLinkStub = defineComponent({
  name: "RouterLink",
  props: { to: { type: [String, Object], required: true } },
  setup(_, { slots }) {
    return () => h("a", slots.default?.());
  },
});

function mountProvider() {
  return mount(UsageByProvider, {
    props: { byProvider: fixture },
    global: {
      stubs: {
        RouterLink: RouterLinkStub,
        ScrollArea: ScrollAreaStub,
        TooltipProvider: TooltipProviderStub,
        Tooltip: TooltipStub,
        TooltipTrigger: TooltipTriggerStub,
        TooltipContent: TooltipContentStub,
      },
    },
  });
}

describe("UsageByProvider", () => {
  it("sorts by requests desc by default", () => {
    const text = mountProvider().text();
    const a = text.indexOf("openai");
    const b = text.indexOf("anthropic");
    expect(a).toBeLessThan(b); // 500 before 100
  });

  it("re-sorts by cost when the cost header is clicked, and toggles asc/desc", async () => {
    const wrapper = mountProvider();
    const buttons = wrapper.findAll("button");
    const costBtn = buttons.find((b) => b.text().includes("home.costUsd"))!;
    await costBtn.trigger("click");
    let text = wrapper.text();
    expect(text.indexOf("gemini")).toBeLessThan(text.indexOf("openai")); // 9 before 5
    expect(costBtn.attributes("aria-pressed")).toBe("true");

    await costBtn.trigger("click"); // toggle asc: openai (5) before gemini (9)
    text = wrapper.text();
    expect(text.indexOf("anthropic")).toBeLessThan(text.indexOf("openai"));
    expect(text.indexOf("openai")).toBeLessThan(text.indexOf("gemini"));
  });

  it("shares header and row column widths and computes cost shares when sorted by cost", async () => {
    const wrapper = mountProvider();
    const costBtn = wrapper.findAll("button").find((b) => b.text().includes("home.costUsd"))!;
    await costBtn.trigger("click");
    // gemini cost 9 / total cost 15 = 60.0%
    const rows = wrapper.findAll("a");
    expect(rows[0].text()).toContain("60.0%");

    // Rank numbers use full text-muted-foreground (no /75 contrast failure)
    expect(wrapper.html()).not.toContain("text-muted-foreground/75");
    // Header right-hand column widths match row column widths (w-28, w-24, w-3.5)
    const headerGroups = wrapper.findAll("div.py-1\\.5 .w-28");
    const rowGroups = wrapper.findAll("a .w-28");
    expect(headerGroups.length).toBe(1);
    expect(rowGroups.length).toBe(fixture.length);
    expect(wrapper.findAll("a .w-24").length).toBe(fixture.length);
  });
});
