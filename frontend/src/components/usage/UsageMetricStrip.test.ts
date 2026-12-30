import { mount } from "@vue/test-utils";
import { describe, expect, it, vi } from "vitest";

vi.mock("vue-i18n", () => ({ useI18n: () => ({ t: (k: string) => k, locale: "en-US" }) }));
// The cell links through the real RouterLink component; a router instance is not
// what this test is about, so the link is reduced to its element.
vi.mock("vue-router", () => ({
  RouterLink: {
    name: "RouterLink",
    props: { to: { type: [String, Object], default: null } },
    template: "<a><slot /></a>",
  },
}));
vi.mock("@lucide/vue", () => {
  const Stub = () => null;
  return {
    Activity: Stub,
    CheckCircle2: Stub,
    Clock: Stub,
    Cpu: Stub,
    DollarSign: Stub,
    Package: Stub,
    Zap: Stub,
  };
});

import UsageMetricStrip from "./UsageMetricStrip.vue";
import type { UsageByProvider, UsageSummary } from "@/types/schemas";

const summary: UsageSummary = {
  total_cost: 3.81,
  total_requests: 1234,
  cancelled_requests: 0,
  total_input_tokens: 100000,
  total_output_tokens: 20000,
  avg_response_time_ms: 1500,
  success_rate: 100,
  avg_ttft_ms: 480,
  avg_tokens_per_second: 41,
  total_cache_creation_tokens: 0,
  total_cache_read_tokens: 5000,
  total_cached_prompt_tokens: 0,
  cache_savings_usd: 0.42,
};

const byProvider: UsageByProvider[] = [
  {
    provider: "anthropic",
    requests: 800,
    cost: 3.0,
    input_tokens: 50000,
    output_tokens: 15000,
    cache_creation_tokens: 0,
    cache_read_tokens: 5000,
    cached_prompt_tokens: 0,
  },
  {
    provider: "ollama",
    requests: 434,
    cost: 0.81,
    input_tokens: 30000,
    output_tokens: 5000,
    cache_creation_tokens: 0,
    cache_read_tokens: 0,
    cached_prompt_tokens: 0,
  },
];

function mountStrip() {
  return mount(UsageMetricStrip, { props: { summary, byProvider } });
}

function mountStripWith(usageSummary: UsageSummary) {
  return mount(UsageMetricStrip, { props: { summary: usageSummary, byProvider } });
}

describe("UsageMetricStrip", () => {
  it("renders the six primary cells with their values and labels", () => {
    const text = mountStrip().text();
    expect(text).toContain("home.totalRequests");
    expect(text).toContain("1.2K"); // formatNumberWithSuffix(1234)
    expect(text).toContain("home.totalCost");
    expect(text).toContain("$3.81"); // formatCostWithPrecision(3.81, 2)
    expect(text).toContain("home.totalTokens");
    expect(text).toContain("home.successRate");
    expect(text).toContain("100.0%"); // formatPercentage(100)
    expect(text).toContain("home.avgThroughput");
    expect(text).toContain("41.0"); // avg_tokens_per_second.toFixed(1)
  });

  it("shows the optimal success tier at 100%", () => {
    const text = mountStrip().text();
    expect(text).toContain("home.statusOptimal");
    // A perfect rate has no error set to inspect; the cell still offers the
    // useful next step, the request log itself.
    expect(text).toContain("home.viewRequests");
    expect(text).not.toContain("home.viewErrors");
  });

  it("links to the error log once the rate drops below 100%", () => {
    const wrapper = mount(UsageMetricStrip, {
      props: { summary: { ...summary, success_rate: 99.9 }, byProvider },
    });
    const text = wrapper.text();
    expect(text).toContain("home.viewErrors");
    expect(text).not.toContain("home.viewRequests");
  });

  it("shows the critical success tier below 95%", () => {
    const wrapper = mount(UsageMetricStrip, {
      props: { summary: { ...summary, success_rate: 90 }, byProvider },
    });
    expect(wrapper.text()).toContain("home.statusCritical");
  });

  it("shows a neutral no-traffic state instead of critical when nothing was requested", () => {
    const wrapper = mount(UsageMetricStrip, {
      props: {
        summary: {
          ...summary,
          total_requests: 0,
          cancelled_requests: 0,
          success_rate: null,
          total_cost: 0,
          total_input_tokens: 0,
          total_output_tokens: 0,
        },
        byProvider: [],
      },
    });
    const text = wrapper.text();
    expect(text).toContain("home.statusNoTraffic");
    expect(text).not.toContain("home.statusCritical");
    expect(text).toContain("—");
    expect(text).toContain("home.noTrafficInRange");
    expect(text).not.toContain("home.viewErrors");
    expect(wrapper.find("a").exists()).toBe(false);
  });

  it("shows N/A instead of a critical tier when every request was cancelled", () => {
    const wrapper = mount(UsageMetricStrip, {
      props: {
        summary: {
          ...summary,
          total_requests: 10,
          cancelled_requests: 10,
          success_rate: null,
        },
        byProvider,
      },
    });
    const text = wrapper.text();
    expect(text).toContain("home.statusCancelledOnly");
    expect(text).toContain("home.notAvailable");
    expect(text).toContain("home.allCancelled");
    expect(text).not.toContain("home.statusCritical");
    expect(text).not.toContain("home.viewErrors");
    expect(wrapper.find("a").exists()).toBe(false);
  });

  it("reports partial cancellations as excluded from the success rate", () => {
    const text = mountStripWith({
      ...summary,
      total_requests: 100,
      cancelled_requests: 10,
      success_rate: 100,
    }).text();
    expect(text).toContain("home.statusOptimal");
    expect(text).toContain("home.cancelledExcluded");
    expect(text).toContain("100.0%");
  });

  it("renders the secondary strip (token distribution + cache, with savings)", () => {
    const text = mountStrip().text();
    expect(text).toContain("home.tokenDistribution");
    expect(text).toContain("home.cacheEfficiency");
    expect(text).toContain("$0.42"); // formatCost(0.42)
    expect(text).toContain("home.cacheHitsShort");
    expect(text).toContain("home.estimatedSavingsShort");
    expect(text).not.toContain("home.throughputCaption");
  });

  it("renders four primary Bento KPI cards above the compact secondary rail", () => {
    const wrapper = mountStrip();
    const primaryCards = wrapper.findAll(":scope > div:first-child > *");
    expect(primaryCards.length).toBe(4);
    expect(wrapper.find(":scope > div:nth-child(2)").classes()).toContain("divide-border/55");
  });

  it("computes cache hit rate excluding non-cache-reporting providers", () => {
    // With the test data: 5000 cache_read_tokens from anthropic (50K input_tokens),
    // ollama has 50K input_tokens but 0 cache tokens.
    // Old behavior: 5000 / 100000 = 5.0%
    // New behavior: 5000 / 50000 = 10.0% (only anthropic's input tokens)
    const text = mountStrip().text();
    expect(text).toContain("10.0%");
  });

  it("shows 0% cache hit when no providers report cache data", () => {
    const noCacheProviders: UsageByProvider[] = [
      {
        provider: "ollama",
        requests: 100,
        cost: 0,
        input_tokens: 10000,
        output_tokens: 5000,
        cache_creation_tokens: 0,
        cache_read_tokens: 0,
        cached_prompt_tokens: 0,
      },
    ];
    const wrapper = mount(UsageMetricStrip, {
      props: {
        summary: { ...summary, total_cache_read_tokens: 0, total_cached_prompt_tokens: 0 },
        byProvider: noCacheProviders,
      },
    });
    expect(wrapper.text()).toContain("0.0%");
  });

  it("caps cache hit rate at 100% when data is corrupted", () => {
    // Duplicated cache columns (rows with both cache_read and cached_prompt
    // set for the same tokens) can push the ratio past 100; the display
    // must never show more than a full share.
    const corruptedProviders: UsageByProvider[] = [
      {
        ...byProvider[0]!,
        input_tokens: 5000,
        cache_read_tokens: 15000,
        cached_prompt_tokens: 15000,
      },
    ];
    const wrapper = mount(UsageMetricStrip, {
      props: { summary, byProvider: corruptedProviders },
    });
    expect(wrapper.text()).toContain("100.0%");
    expect(wrapper.text()).not.toContain("300.0%");
  });

  it("passes window and model context into the error-log link query", () => {
    const wrapper = mount(UsageMetricStrip, {
      props: {
        summary: { ...summary, success_rate: 92 },
        byProvider,
        startDate: "2026-12-28T00:00:00+08:00",
        endDate: "2026-12-29T23:59:59+08:00",
        model: "claude-sonnet-4-5",
      },
    });
    const link = wrapper.findComponent({ name: "RouterLink" });
    expect(link.exists()).toBe(true);
    expect(link.props("to")).toEqual({
      path: "/logs",
      query: {
        tab: "proxy",
        status_code_from: "400",
        status_code_to: "599",
        start_date: "2026-12-28T00:00:00+08:00",
        end_date: "2026-12-29T23:59:59+08:00",
        model: "claude-sonnet-4-5",
      },
    });
  });

  it("omits the status filter and absent window fields on the view-requests link", () => {
    const wrapper = mount(UsageMetricStrip, {
      props: { summary, byProvider, model: "gpt-4o" },
    });
    const link = wrapper.findComponent({ name: "RouterLink" });
    expect(link.props("to")).toEqual({
      path: "/logs",
      query: { tab: "proxy", model: "gpt-4o" },
    });
  });

  it("never double-counts a provider row carrying both cache_read and cached_prompt tokens", () => {
    const bothProviders: UsageByProvider[] = [
      {
        provider: "openai",
        requests: 100,
        cost: 1,
        input_tokens: 10000,
        output_tokens: 1000,
        cache_creation_tokens: 500,
        cache_read_tokens: 4000,
        cached_prompt_tokens: 4000,
      },
    ];
    const wrapper = mount(UsageMetricStrip, {
      props: {
        summary: { ...summary, total_cache_read_tokens: 4000, total_cached_prompt_tokens: 4000 },
        byProvider: bothProviders,
      },
    });
    // 4000 / 10000 = 40.0%, not 8000 / 10000.
    expect(wrapper.text()).toContain("40.0%");
    expect(wrapper.text()).not.toContain("80.0%");
  });

  it("keeps non-interactive KPI icon tiles neutral and spaces tok/req cleanly", () => {
    const wrapper = mountStrip();
    expect(wrapper.text()).toContain("home.tokensPerRequestSuffix");
    const suffix = wrapper.findAll("span").find((s) => s.text() === "home.tokensPerRequestSuffix");
    expect(suffix?.classes()).toContain("ml-1");
    expect(wrapper.findAll(".bg-muted\\/50.text-muted-foreground").length).toBeGreaterThanOrEqual(
      3
    );
    expect(wrapper.find("section").attributes("aria-label")).toBe("home.usageTitle");
  });
});
