// frontend/src/components/usage/UsageByModel.test.ts
import { mount } from "@vue/test-utils";
import { describe, expect, it, vi } from "vitest";
import { defineComponent, h } from "vue";

vi.mock("vue-i18n", () => ({
  useI18n: () => ({
    t: (k: string, p?: Record<string, unknown>) => (p?.model ? `${k}:${p.model}` : k),
  }),
}));
vi.mock("@/composables/useTheme", () => ({ useTheme: () => ({ isDark: { value: false } }) }));
vi.mock("@lucide/vue", () => {
  const Stub = () => null;
  return { ArrowDown: Stub, ArrowUp: Stub, ChevronLeft: Stub, ChevronRight: Stub, Cpu: Stub };
});

const ScrollAreaStub = defineComponent({
  name: "ScrollArea",
  setup(_, { slots }) {
    return () => h("div", slots.default?.());
  },
});
const SeparatorStub = defineComponent({
  name: "Separator",
  setup() {
    return () => h("hr");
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
const ButtonStub = defineComponent({
  name: "Button",
  props: ["disabled"],
  setup(_, { slots }) {
    return () => h("button", { disabled: _.disabled }, slots.default?.());
  },
});

import UsageByModel from "./UsageByModel.vue";

const fixture = Array.from({ length: 15 }, (_, i) => ({
  model: `model-${i}`,
  provider: "openai",
  requests: 100 - i,
  cost: 1,
  input_tokens: 0,
  output_tokens: 0,
  cache_creation_tokens: 0,
  cache_read_tokens: 0,
  cached_prompt_tokens: 0,
}));

function mountModel() {
  return mount(UsageByModel, {
    props: { byModel: fixture },
    global: {
      stubs: {
        ScrollArea: ScrollAreaStub,
        Separator: SeparatorStub,
        TooltipProvider: TooltipProviderStub,
        Tooltip: TooltipStub,
        TooltipTrigger: TooltipTriggerStub,
        TooltipContent: TooltipContentStub,
        Button: ButtonStub,
      },
    },
  });
}

describe("UsageByModel", () => {
  it("renders the first page of 10 and paginates to the next", async () => {
    const wrapper = mountModel();
    // model-0..model-9 are on page 1 (sorted by requests desc)
    expect(wrapper.text()).toContain("model-0");
    expect(wrapper.text()).not.toContain("model-10");
    // click next (the second ghost Button with a ChevronRight stub)
    const next = wrapper.findAll("button").at(-1)!;
    await next.trigger("click");
    expect(wrapper.text()).toContain("model-10");
    expect(wrapper.text()).not.toContain("model-0");
  });

  it("flips an active column and applies each new column's first direction", async () => {
    const wrapper = mountModel();
    async function clickSort(label: string) {
      const button = wrapper.findAll("button").find((item) => item.text().includes(label));
      await button!.trigger("click");
    }

    await clickSort("home.totalRequests");
    expect(wrapper.text()).toContain("model-14");
    expect(wrapper.text()).not.toContain("model-0");

    await clickSort("home.costUsd");
    expect(wrapper.text()).toContain("model-0");

    await clickSort("logs.model");
    expect(wrapper.text()).toContain("model-0");
  });

  it("merges a model served through several providers into one row", () => {
    // The API groups usage by (model, provider): the same model arriving
    // through an aggregator and its first-party API is two rows, and the panel
    // claims to group by model.
    const wrapper = mount(UsageByModel, {
      props: {
        byModel: [
          { ...fixture[0], model: "claude-sonnet-4-5", provider: "Anthropic", requests: 10 },
          { ...fixture[0], model: "claude-sonnet-4-5", provider: "OpenRouter", requests: 4 },
          { ...fixture[0], model: "gpt-5-mini", provider: "OpenAI", requests: 3 },
        ],
      },
      global: {
        stubs: {
          ScrollArea: ScrollAreaStub,
          Separator: SeparatorStub,
          TooltipProvider: TooltipProviderStub,
          Tooltip: TooltipStub,
          TooltipTrigger: TooltipTriggerStub,
          TooltipContent: TooltipContentStub,
          Button: ButtonStub,
        },
      },
    });

    const rows = wrapper.findAll("[role=button]");
    expect(rows).toHaveLength(2);
    expect(rows[0].text()).toContain("claude-sonnet-4-5");
    expect(rows[0].text()).toContain("14");
    expect(rows[0].text()).toContain("Anthropic, OpenRouter");
    expect(rows[1].text()).toContain("gpt-5-mini");
  });
});

describe("UsageByModel filter affordance and sort shares", () => {
  it("labels rows with dynamic action labels, visible chevrons and cost shares on cost sort", async () => {
    const rows = [
      { ...fixture[0]!, model: "alpha", cost: 1, requests: 500 },
      { ...fixture[1]!, model: "beta", cost: 4, requests: 100 },
    ];
    const wrapper = mount(UsageByModel, {
      props: { byModel: rows, selectedModel: "beta" },
      global: {
        stubs: {
          ScrollArea: ScrollAreaStub,
          Separator: SeparatorStub,
          Tooltip: TooltipStub,
          TooltipTrigger: TooltipTriggerStub,
          TooltipContent: TooltipContentStub,
          Button: ButtonStub,
        },
      },
    });
    const items = wrapper.findAll("[role=button]");
    expect(items[0].attributes("aria-label")).toBe("home.filterByModelNamed:alpha");
    expect(items[1].attributes("aria-label")).toBe("home.clearModelFilter");
    expect(items[1].attributes("title")).toBe("home.clearModelFilter");
    expect(items[1].attributes("aria-pressed")).toBe("true");

    // Selected model set + only 2 rows -> natural height (no h-90 fixed box)
    expect(wrapper.findAll(".h-90").length).toBe(0);

    // Clicking selected row emits select null (clear)
    await items[1].trigger("click");
    expect(wrapper.emitted("select")?.[0]).toEqual([null]);

    // Cost sort shares & bar widths track cost: beta 4/5 = 80%, alpha 1/5 = 20%
    const costBtn = wrapper.findAll("button").find((b) => b.text().includes("home.costUsd"))!;
    await costBtn.trigger("click");
    const updated = wrapper.findAll("[role=button]");
    expect(updated[0].text()).toContain("80.0%");
    expect(updated[1].text()).toContain("20.0%");
    // Cost text on non-link model rows uses neutral text-foreground, not text-primary-ink
    expect(updated[0].find(".text-primary-ink").exists()).toBe(false);
  });
});
