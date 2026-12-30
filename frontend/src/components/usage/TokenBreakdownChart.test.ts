import { mount } from "@vue/test-utils";
import { describe, expect, it, vi } from "vitest";
import { defineComponent, h, ref } from "vue";
import type { HourlyUsageBucket } from "@/types/schemas";
import { formatBucketHour } from "@/utils/usageTime";

vi.mock("vue-i18n", () => ({
  useI18n: () => ({ t: (k: string) => k, locale: "en-US" }),
}));
vi.mock("@lucide/vue", () => ({ BarChart3: () => null }));
vi.mock("@/composables/useTheme", () => ({
  useTheme: () => ({ isDark: ref(true), palette: ref("default") }),
}));
vi.mock("@/composables/useChartTheme", () => ({
  cssColor: () => "teal",
  baseBarChartOptions: (
    _theme: unknown,
    overrides: { tooltip?: { title?: unknown; label?: unknown } }
  ) => ({
    plugins: {
      legend: {},
      tooltip: { callbacks: { title: overrides.tooltip?.title, label: overrides.tooltip?.label } },
    },
    scales: {},
  }),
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
}));

vi.mock("vue-chartjs", async () => {
  const { defineComponent, h } = await import("vue");
  return {
    Bar: defineComponent({
      name: "Bar",
      props: { data: Object, options: Object, ariaLabel: String },
      setup(props) {
        return () =>
          h("div", {
            class: "bar-stub",
            "data-chart-data": JSON.stringify(props.data),
            "data-aria-label": props.ariaLabel,
          });
      },
    }),
  };
});

import { Bar as BarStub } from "vue-chartjs";

const ButtonStub = defineComponent({
  name: "Button",
  emits: ["click"],
  setup(_, { slots, emit }) {
    return () => h("button", { onClick: (e: MouseEvent) => emit("click", e) }, slots.default?.());
  },
});

import TokenBreakdownChart from "./TokenBreakdownChart.vue";

const bucket = (
  bucketLabel: string,
  bucketStart: string | undefined,
  input: number,
  write: number,
  read: number,
  cached: number,
  output: number
): HourlyUsageBucket => ({
  bucket: bucketLabel,
  bucket_start: bucketStart,
  requests: 10,
  cost: 0.1,
  input_tokens: input,
  output_tokens: output,
  cache_creation_tokens: write,
  cache_read_tokens: read,
  cached_prompt_tokens: cached,
});

function mountChart(props: {
  buckets: HourlyUsageBucket[];
  granularity: "hour" | "day";
  loadError?: boolean;
}) {
  return mount(TokenBreakdownChart, {
    props,
    global: {
      stubs: {
        Button: ButtonStub,
        FlightCard: { template: "<div><slot /></div>" },
        PanelHeader: {
          template: '<div><h2>{{ title }}</h2><slot name="title" /><slot /></div>',
          props: ["title"],
        },
      },
    },
  });
}

describe("TokenBreakdownChart", () => {
  it("renders 4 disjoint series (cached, cache write, uncached, output) that sum to total", () => {
    const wrapper = mountChart({
      buckets: [bucket("2026-12-29 13:00", "2026-12-29T05:00:00Z", 10000, 2000, 5000, 0, 1000)],
      granularity: "hour",
    });
    const data = JSON.parse(wrapper.find(".bar-stub").attributes("data-chart-data")!) as {
      labels: string[];
      datasets: Array<{ label: string; data: number[]; backgroundColor: string }>;
    };

    expect(data.datasets.map((d) => d.label)).toEqual([
      "home.inputCached",
      "home.inputCacheWrite",
      "home.inputUncached",
      "home.outputTokensShort",
    ]);
    expect(data.datasets.map((d) => d.data[0])).toEqual([5000, 2000, 3000, 1000]);
    // Header shows compact total: 5000+2000+3000+1000 = 11K
    expect(wrapper.text()).toContain("11.0K");

    // Screen-reader table columns and values stay aligned per row
    const ths = wrapper.findAll("thead th");
    const tds = wrapper.findAll("tbody tr")[0]!.findAll("th, td");
    expect(tds.length).toBe(ths.length);
  });
  it("uses bucket_start as an exact instant for local labels instead of the UTC-shifted string", () => {
    const iso = "2026-12-29T13:00:00Z";
    const wrapper = mountChart({
      buckets: [bucket("2026-12-29 21:00", iso, 100, 0, 0, 0, 10)],
      granularity: "hour",
    });
    const data = JSON.parse(wrapper.find(".bar-stub").attributes("data-chart-data")!) as {
      labels: string[];
    };
    expect(data.labels[0]).toBe(formatBucketHour(iso, false, "en-US"));

    // Tooltip title is a half-open local range with an en dash, never "HH:00 ~ HH:59".
    const options = wrapper.findComponent(BarStub).props("options") as {
      plugins: {
        tooltip: { callbacks: { title: (items: Array<{ dataIndex: number }>) => string } };
      };
    };
    const title = options.plugins.tooltip.callbacks.title([{ dataIndex: 0 }]);
    const start = new Date(iso);
    const end = new Date(start.getTime() + 3_600_000);
    const pad = (n: number) => String(n).padStart(2, "0");
    expect(title).toContain(
      `${pad(start.getHours())}:${pad(start.getMinutes())}–${pad(end.getHours())}:${pad(end.getMinutes())}`
    );
    expect(title).not.toContain("~");
    expect(title).not.toContain("59");
  });

  it("falls back to parseBucketDate on local wall-time bucket strings", () => {
    const wrapper = mountChart({
      buckets: [bucket("2026-12-29 08:00", undefined, 100, 0, 0, 0, 10)],
      granularity: "hour",
    });
    const data = JSON.parse(wrapper.find(".bar-stub").attributes("data-chart-data")!) as {
      labels: string[];
    };
    expect(data.labels[0]).toBe("08:00");
  });

  it("includes short dates on axis labels when hourly buckets span multiple local days", () => {
    const wrapper = mountChart({
      buckets: [
        bucket("2026-12-28 23:00", new Date(2026, 11, 28, 23, 0).toISOString(), 100, 0, 0, 0, 10),
        bucket("2026-12-29 01:00", new Date(2026, 11, 29, 1, 0).toISOString(), 100, 0, 0, 0, 10),
      ],
      granularity: "hour",
    });
    const data = JSON.parse(wrapper.find(".bar-stub").attributes("data-chart-data")!) as {
      labels: string[];
    };
    for (const label of data.labels) {
      expect(label.length).toBeGreaterThan(5); // "Dec 29 08:00" not just "08:00"
    }
  });

  it("formats daily axis labels and full-date tooltip titles via local calendar date", () => {
    const wrapper = mountChart({
      buckets: [bucket("2026-12-29", undefined, 100, 0, 0, 0, 10)],
      granularity: "day",
    });
    const data = JSON.parse(wrapper.find(".bar-stub").attributes("data-chart-data")!) as {
      labels: string[];
    };
    expect(data.labels[0]).toMatch(/Dec/);
    const options = wrapper.findComponent(BarStub).props("options") as {
      plugins: {
        tooltip: { callbacks: { title: (items: Array<{ dataIndex: number }>) => string } };
      };
    };
    expect(options.plugins.tooltip.callbacks.title([{ dataIndex: 0 }])).toContain("2026");
  });

  it("disables canvas legend click-to-hide and keeps sub-toolbar in one non-wrapping row", () => {
    const wrapper = mountChart({
      buckets: [bucket("2026-12-29 08:00", undefined, 100, 0, 0, 0, 10)],
      granularity: "hour",
    });
    const options = wrapper.findComponent(BarStub).props("options") as {
      plugins: { legend: { onClick: () => void } };
    };
    expect(typeof options.plugins.legend.onClick).toBe("function");
    expect(options.plugins.legend.onClick()).toBeUndefined();
    const toolbar = wrapper.find(".h-12");
    expect(toolbar.classes()).toContain("flex-nowrap");
  });

  it("renders a fixed-height error state with a retry button and a fixed-height empty state", async () => {
    const errorWrapper = mountChart({
      buckets: [],
      granularity: "day",
      loadError: true,
    });
    expect(errorWrapper.text()).toContain("home.chartLoadFailed");
    await errorWrapper.find("button").trigger("click");
    expect(errorWrapper.emitted("retry")).toHaveLength(1);

    const emptyWrapper = mountChart({ buckets: [], granularity: "day" });
    const empty = emptyWrapper.find(".h-72");
    expect(empty.exists()).toBe(true);
    expect(empty.classes()).toContain("md:h-85");
  });

  it("does not double-count cache_read_tokens and cached_prompt_tokens on the same row", () => {
    const wrapper = mountChart({
      buckets: [bucket("2026-12-29 13:00", "2026-12-29T05:00:00Z", 10000, 0, 4000, 4000, 1000)],
      granularity: "hour",
    });
    const data = JSON.parse(wrapper.find(".bar-stub").attributes("data-chart-data")!) as {
      datasets: Array<{ data: number[] }>;
    };
    // cached = 4000 (not 8000), write = 0, uncached = 6000 (not 2000), output = 1000
    expect(data.datasets.map((d) => d.data[0])).toEqual([4000, 0, 6000, 1000]);
    expect(wrapper.text()).toContain("40.0%");
  });
});
