import { mount } from "@vue/test-utils";
import { describe, expect, it, vi } from "vitest";
import { defineComponent, h, ref } from "vue";
import type { HourlyUsageBucket } from "@/types/schemas";
import { formatBucketHour } from "@/utils/usageTime";

vi.mock("vue-i18n", () => ({
  useI18n: () => ({
    t: (k: string, params?: Record<string, unknown>) =>
      params?.n !== undefined ? `${k}:${params.n}` : k,
    locale: "en-US",
  }),
}));
vi.mock("@lucide/vue", () => {
  const Stub = () => null;
  return { Filter: Stub, TrendingUp: Stub, X: Stub };
});
vi.mock("@/composables/useTheme", () => ({
  useTheme: () => ({ isDark: ref(true), palette: ref("default") }),
}));
vi.mock("@/composables/useChartTheme", () => {
  const fakeBase = (
    _theme: unknown,
    overrides: { tooltip?: { title?: unknown; label?: unknown } }
  ) => ({
    plugins: {
      legend: {},
      tooltip: { callbacks: { title: overrides.tooltip?.title, label: overrides.tooltip?.label } },
    },
    scales: {},
  });
  return {
    baseBarChartOptions: fakeBase,
    baseAreaChartOptions: fakeBase,
    useChartTheme: () => ({
      isDark: ref(true),
      themeColors: ref({
        tooltipBg: "#000",
        tooltipTitle: "#fff",
        tooltipBody: "#ccc",
        tooltipBorder: "#333",
        gridColor: "#222",
        tickColor: "#aaa",
        actionBlue: "blue",
        actionViolet: "violet",
        actionAmber: "amber",
      }),
    }),
  };
});

vi.mock("vue-chartjs", async () => {
  const { defineComponent, h } = await import("vue");
  const ChartStub = defineComponent({
    name: "ChartStub",
    props: { data: Object, options: Object, ariaLabel: String },
    setup(props) {
      return () => h("div", { class: "chart-stub", "data-chart-data": JSON.stringify(props.data) });
    },
  });
  return { Bar: ChartStub, Line: ChartStub };
});

import { Bar as ChartStub } from "vue-chartjs";

const ButtonStub = defineComponent({
  name: "Button",
  emits: ["click"],
  setup(_, { slots, emit }) {
    return () => h("button", { onClick: (e: MouseEvent) => emit("click", e) }, slots.default?.());
  },
});
const CheckboxStub = defineComponent({
  name: "Checkbox",
  props: { modelValue: Boolean, disabled: Boolean, ariaLabel: String },
  emits: ["update:modelValue"],
  setup(props, { emit }) {
    return () =>
      h("input", {
        type: "checkbox",
        "aria-label": props.ariaLabel,
        checked: props.modelValue,
        disabled: props.disabled,
        onChange: () => emit("update:modelValue", !props.modelValue),
      });
  },
});

import UsageTrendsChart from "./UsageTrendsChart.vue";

interface ModelRow {
  model: string;
  requests: number;
  cost: number;
  input_tokens: number;
  output_tokens: number;
  cache_creation_tokens: number;
  cache_read_tokens: number;
  cached_prompt_tokens: number;
}

const modelRow = (model: string, requests: number, cost = requests): ModelRow => ({
  model,
  requests,
  cost,
  input_tokens: requests * 10,
  output_tokens: requests * 2,
  cache_creation_tokens: 0,
  cache_read_tokens: 0,
  cached_prompt_tokens: 0,
});

const makeDaily = (models: ModelRow[], date = "2026-12-29") => [
  {
    date,
    requests: models.reduce((s, m) => s + m.requests, 0),
    cost: models.reduce((s, m) => s + m.cost, 0),
    input_tokens: 0,
    output_tokens: 0,
    cache_creation_tokens: 0,
    cache_read_tokens: 0,
    cached_prompt_tokens: 0,
    by_model: models,
  },
];

function mountTrends(props: {
  dailyUsage?: ReturnType<typeof makeDaily>;
  hourlyBuckets?: HourlyUsageBucket[];
  granularity?: "hour" | "day";
  loadError?: boolean;
}) {
  return mount(UsageTrendsChart, {
    props: {
      dailyUsage: props.dailyUsage ?? [],
      hourlyBuckets: props.hourlyBuckets,
      granularity: props.granularity,
      loadError: props.loadError,
    },
    global: {
      stubs: {
        FlightCard: { template: "<div><slot /></div>" },
        PanelHeader: {
          template: '<div><h2>{{ title }}</h2><slot name="title" /><slot /></div>',
          props: ["title"],
        },
        Button: ButtonStub,
        Checkbox: CheckboxStub,
        Popover: { template: "<div><slot /></div>" },
        PopoverTrigger: { template: "<div><slot /></div>" },
        PopoverContent: { template: "<div><slot /></div>" },
      },
    },
  });
}

const eightModels = () =>
  Array.from({ length: 8 }, (_, i) => modelRow(`model-${i + 1}`, (8 - i) * 100));

const plottedModels = (wrapper: ReturnType<typeof mountTrends>): string[] => {
  const data = JSON.parse(wrapper.find(".chart-stub").attributes("data-chart-data")!) as {
    datasets: Array<{ label: string }>;
  };
  return data.datasets.map((d) => d.label);
};

describe("UsageTrendsChart", () => {
  it("checks the plotted Top-5 models in the filter popover and shows the Top-5 label", () => {
    const wrapper = mountTrends({ dailyUsage: makeDaily(eightModels()) });
    const checkboxes = wrapper.findAllComponents(CheckboxStub);
    expect(checkboxes.map((c) => c.props("modelValue"))).toEqual([
      true,
      true,
      true,
      true,
      true,
      false,
      false,
      false,
    ]);
    expect(wrapper.text()).toContain("home.topN:5");
  });

  it("unchecking a model in Top-5 mode removes only that model instead of plotting the complement", async () => {
    const wrapper = mountTrends({ dailyUsage: makeDaily(eightModels()) });
    // Uncheck model-2 (second plotted)
    await wrapper.findAllComponents(CheckboxStub)[1]!.vm.$emit("update:modelValue", false);
    await wrapper.vm.$nextTick();
    expect(plottedModels(wrapper)).toEqual(["model-1", "model-3", "model-4", "model-5"]);
  });

  it("switching from Top-5 to manual selection keeps pluralized labels and All-models fallback", async () => {
    const wrapper = mountTrends({ dailyUsage: makeDaily(eightModels()) });
    const cbs = () => wrapper.findAllComponents(CheckboxStub);

    // Check a 6th model (model-6): Top-5 (5) + model-6 = 6, unless capped at 10 -> stays 6
    await cbs()[5]!.vm.$emit("update:modelValue", true);
    await wrapper.vm.$nextTick();
    expect(wrapper.text()).toContain("home.modelFilterCountMany:6");

    // Uncheck down to 1 model
    for (const idx of [0, 2, 3, 4, 5]) {
      await cbs()[idx]!.vm.$emit("update:modelValue", false);
      await wrapper.vm.$nextTick();
    }
    expect(plottedModels(wrapper)).toEqual(["model-2"]);
    expect(wrapper.text()).toContain("home.modelFilterCountOne:1");

    // Uncheck the last model: falls back to All models (capped at MAX_DISPLAY_MODELS) and labels All Models
    await cbs()[1]!.vm.$emit("update:modelValue", false);
    await wrapper.vm.$nextTick();
    expect(plottedModels(wrapper)).toHaveLength(8);
    expect(wrapper.text()).toContain("home.allModels");
  });

  it("hides the Top-N popover trigger when there is only one model", () => {
    const wrapper = mountTrends({
      dailyUsage: makeDaily([modelRow("solo-model", 42)]),
    });
    expect(wrapper.findComponent(ButtonStub).exists()).toBe(false);
    expect(wrapper.text()).not.toContain("home.topN:5");
  });

  it("renders local half-open tooltip ranges from bucket_start and per-model a11y columns", () => {
    const bucket: HourlyUsageBucket = {
      bucket: "2026-12-29 21:00",
      bucket_start: "2026-12-29T13:00:00Z",
      requests: 30,
      cost: 3,
      input_tokens: 300,
      output_tokens: 60,
      cache_creation_tokens: 0,
      cache_read_tokens: 0,
      cached_prompt_tokens: 0,
      by_model: [modelRow("m-a", 10, 1), modelRow("m-b", 20, 2)],
    };
    const wrapper = mountTrends({ hourlyBuckets: [bucket], granularity: "hour" });
    const data = JSON.parse(wrapper.find(".chart-stub").attributes("data-chart-data")!) as {
      labels: string[];
    };
    expect(data.labels[0]).toBe(formatBucketHour(bucket.bucket_start!, false, "en-US"));

    const options = wrapper.findComponent(ChartStub).props("options") as {
      plugins: {
        tooltip: { callbacks: { title: (items: Array<{ dataIndex: number }>) => string } };
      };
    };
    const title = options.plugins.tooltip.callbacks.title([{ dataIndex: 0 }]);
    expect(title).toContain("–");
    expect(title).not.toContain("~");

    // Per-model columns in the a11y table
    const headers = wrapper.findAll("thead th").map((th) => th.text());
    expect(headers).toContain("m-a");
    expect(headers).toContain("m-b");
    const cells = wrapper.findAll("tbody tr")[0]!.findAll("th, td");
    expect(cells.length).toBe(headers.length);
  });

  it("switches style via the two-option Bar/Area SegmentedControl and disables legend click-to-hide", async () => {
    const wrapper = mountTrends({ dailyUsage: makeDaily(eightModels()) });
    const barOpt = wrapper
      .findAll('[data-slot="segmented-control-item"]')
      .find((el) => el.text() === "home.chartModeBar")!;
    await barOpt.trigger("click");
    const options = wrapper.findComponent(ChartStub).props("options") as {
      plugins: { legend: { onClick: () => void } };
    };
    expect(options.plugins.legend.onClick()).toBeUndefined();
  });

  it("shows an explicit error state and emits retry when loadError is true", async () => {
    const wrapper = mountTrends({
      dailyUsage: makeDaily(eightModels()),
      loadError: true,
    });
    expect(wrapper.text()).toContain("home.chartLoadFailed");
    const retryBtn = wrapper.findAllComponents(ButtonStub).find((b) => b.text() === "common.retry");
    expect(retryBtn).toBeDefined();
    await retryBtn!.trigger("click");
    expect(wrapper.emitted("retry")).toHaveLength(1);
  });
});
