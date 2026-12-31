import { mount } from "@vue/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { defineComponent, h, reactive, ref } from "vue";

const authState = vi.hoisted(() => ({ isAdmin: true }));
const routerReplace = vi.hoisted(() => vi.fn(() => Promise.resolve()));
const routeState = reactive({ query: {} as Record<string, string> });
const modelStoreState = vi.hoisted(() => ({
  fetchModels: vi.fn(() =>
    Promise.resolve([
      { name: "catalog-idle-model", providers: [{ provider_name: "openai" }] },
      { name: "zeta-model", providers: [{ provider_name: "anthropic" }] },
    ])
  ),
  models: [] as unknown[],
}));

// Keep the real fallback helpers, stub only the catalog-backed resolvers.
vi.mock("@/utils/icons", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/utils/icons")>()),
  modelIcon: vi.fn(() => null),
  providerIcon: vi.fn(() => null),
}));

vi.mock("vue-i18n", () => ({
  useI18n: () => ({ t: (key: string) => key, locale: ref("en") }),
}));

vi.mock("vue-router", () => ({
  useRouter: () => ({ push: vi.fn(), replace: routerReplace }),
  useRoute: () => routeState,
  RouterLink: defineComponent({
    name: "RouterLink",
    props: ["to"],
    template: "<a><slot /></a>",
  }),
}));

vi.mock("@/stores/models", () => ({
  useModelStore: () => modelStoreState,
}));

// The setup checklist reads these three lists; keep the dashboard tests off the
// network and let the first-run test drive the one fact it needs (log count).
vi.mock("@/services/api/config", () => ({
  configApi: {
    getProviders: vi.fn(() => Promise.resolve([])),
    getModels: vi.fn(() => Promise.resolve([])),
  },
}));

vi.mock("@/services/api/apiKeys", () => ({
  apiKeysApi: { getApiKeys: vi.fn(() => Promise.resolve([])) },
}));

vi.mock("@/stores/auth", () => ({
  useAuthStore: () => authState,
}));

vi.mock("@/utils/error", () => ({
  getErrorMessage: (error: unknown) => String(error),
}));

vi.mock("@/services/api/logs", () => ({
  logsApi: {
    getHourlyUsage: vi.fn(() => Promise.resolve({ buckets: [] })),
    getLogStats: vi.fn(() => Promise.resolve({ latest_timestamp: 1, total: 1 })),
    getUsageStats: vi.fn(),
  },
}));

vi.mock("@/components/usage/FirstRequestChecklist.vue", () => ({
  __esModule: true,
  default: defineComponent({
    name: "FirstRequestChecklist",
    template: "<div data-test='setup-checklist'></div>",
  }),
}));

vi.mock("@/components/providers/ProviderQuotaSummaryStrip.vue", () => ({
  __esModule: true,
  default: defineComponent({
    name: "ProviderQuotaSummaryStrip",
    template: "<div data-test='provider-quota-strip'></div>",
  }),
}));

vi.mock("@/components/providers/ProviderQuotaSection.vue", () => ({
  __esModule: true,
  default: defineComponent({
    name: "ProviderQuotaSection",
    template: "<div data-test='provider-quota-section'></div>",
  }),
}));

vi.mock("@/components/usage", () => ({
  UsageByModel: defineComponent({
    name: "UsageByModel",
    props: ["byModel", "selectedModel"],
    emits: ["select"],
    template:
      "<div data-test='by-model'><button data-test='select-model' @click=\"$emit('select', 'gpt-4o')\"></button></div>",
  }),
  UsageByProvider: defineComponent({
    name: "UsageByProvider",
    props: ["byProvider"],
    template: "<div data-test='by-provider'>home.byProvider</div>",
  }),
  UsageTrendsChart: defineComponent({
    name: "UsageTrendsChart",
    props: ["dailyUsage", "hourlyBuckets", "granularity"],
    template: "<div data-test='trends'>home.usageTrends</div>",
  }),
  UsageMetricStrip: defineComponent({
    name: "UsageMetricStrip",
    props: ["summary", "byProvider", "startDate", "endDate", "model"],
    template: "<div data-test='strip'/>",
  }),
  TokenBreakdownChart: defineComponent({
    name: "TokenBreakdownChart",
    props: ["buckets", "granularity", "loadError"],
    emits: ["retry"],
    template: "<div data-test='token-breakdown'/>",
  }),
}));

vi.mock("@lucide/vue", () => {
  const Stub = () => null;
  return {
    ArrowRight: Stub,
    BarChart3: Stub,
    Boxes: Stub,
    CalendarIcon: Stub,
    Check: Stub,
    ChevronDown: Stub,
    ChevronUp: Stub,
    Copy: Stub,
    Cpu: Stub,
    KeyRound: Stub,
    Layers: Stub,
    Loader2: Stub,
    RefreshCw: Stub,
    Send: Stub,
    Server: Stub,
    Settings: Stub,
    Terminal: Stub,
    X: Stub,
  };
});

import { logsApi } from "@/services/api/logs";
import type { UsageStatsResponse } from "@/types/schemas";
import HomeView from "./HomeView.vue";

const AppLayoutStub = defineComponent({
  name: "AppLayout",
  setup(_, { slots }) {
    return () => h("div", [slots.header?.(), slots.default?.()]);
  },
});

const mounted: Array<{ unmount: () => void }> = [];

const RouterLinkStub = defineComponent({
  name: "RouterLink",
  props: ["to"],
  template: "<a><slot /></a>",
});

function mountHome() {
  const wrapper = mount(HomeView, {
    global: {
      stubs: {
        AppLayout: AppLayoutStub,
        RouterLink: RouterLinkStub,
        I18nT: { template: "<span><slot name='model' /></span>" },
      },
    },
  });
  mounted.push(wrapper);
  return wrapper;
}

async function flushPromises() {
  await new Promise((r) => setTimeout(r, 0));
}

function defaultStats(): UsageStatsResponse {
  return {
    summary: {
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
    },
    by_provider: [],
    by_model: [],
    daily_usage: [],
  };
}

describe("HomeView", () => {
  beforeEach(() => {
    authState.isAdmin = true;
    routeState.query = {};
    routerReplace.mockClear();
    modelStoreState.fetchModels.mockClear();
    vi.mocked(logsApi.getUsageStats).mockReset();
    vi.mocked(logsApi.getUsageStats).mockImplementation(() => Promise.resolve(defaultStats()));
    vi.mocked(logsApi.getHourlyUsage).mockReset();
    vi.mocked(logsApi.getHourlyUsage).mockImplementation(() => Promise.resolve({ buckets: [] }));
    vi.mocked(logsApi.getLogStats).mockReset();
    vi.mocked(logsApi.getLogStats).mockImplementation(() =>
      Promise.resolve({ latest_timestamp: 1, total: 1 })
    );
  });

  afterEach(() => {
    while (mounted.length) mounted.pop()!.unmount();
  });

  it("renders the compact quota strip for admins only, and never ProviderQuotaSection", async () => {
    authState.isAdmin = false;
    const nonAdmin = mountHome();
    await flushPromises();
    expect(nonAdmin.find("[data-test='provider-quota-strip']").exists()).toBe(false);

    authState.isAdmin = true;
    const admin = mountHome();
    await flushPromises();
    expect(admin.find("[data-test='provider-quota-strip']").exists()).toBe(true);
    expect(admin.find("[data-test='provider-quota-section']").exists()).toBe(false);
    expect(nonAdmin.find("[data-test='provider-quota-section']").exists()).toBe(false);
  });

  it("fetches usage stats on mount with a rolling 24h ISO window and local tz offset", async () => {
    mountHome();
    await flushPromises();
    expect(logsApi.getUsageStats).toHaveBeenCalledTimes(1);
    const args = vi.mocked(logsApi.getUsageStats).mock.calls[0]![0] as {
      start_date: string;
      end_date: string;
      tz_offset_minutes: number;
    };
    expect(args.start_date).toMatch(/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}[+-]\d{2}:\d{2}$/);
    expect(args.end_date).toMatch(/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}[+-]\d{2}:\d{2}$/);
    expect(args.tz_offset_minutes).toBe(-new Date().getTimezoneOffset());
    const span = Date.parse(args.end_date) - Date.parse(args.start_date);
    expect(Math.abs(span - 24 * 3_600_000)).toBeLessThan(2000);
    expect(logsApi.getHourlyUsage).toHaveBeenCalledWith(
      expect.objectContaining({
        start_date: args.start_date,
        end_date: args.end_date,
        tz_offset_minutes: args.tz_offset_minutes,
      })
    );
  });

  it("selecting 30d from the preset popover passes offset ISO bounds and syncs URL", async () => {
    const wrapper = mountHome();
    await flushPromises();
    vi.mocked(logsApi.getUsageStats).mockClear();
    routerReplace.mockClear();

    type ViewMethods = { selectPreset: (preset: "30d") => void };
    (wrapper.vm as unknown as ViewMethods).selectPreset("30d");
    await flushPromises();

    const args = vi.mocked(logsApi.getUsageStats).mock.calls[0]![0]!;
    expect(args.start_date).toMatch(/T.*[+-]\d{2}:\d{2}$/);
    expect(args.end_date).toMatch(/T.*[+-]\d{2}:\d{2}$/);
    expect(routerReplace).toHaveBeenCalledWith(
      expect.objectContaining({ query: expect.objectContaining({ preset: "30d" }) })
    );
  });

  it("renders the metric strip + trends + breakdowns after data loads", async () => {
    const wrapper = mountHome();
    await flushPromises();
    expect(wrapper.find("[data-test='strip']").exists()).toBe(true);
    expect(wrapper.find("[data-test='trends']").exists()).toBe(true);
    expect(wrapper.find("[data-test='by-provider']").exists()).toBe(true);
    expect(wrapper.find("[data-test='by-model']").exists()).toBe(true);
    const strip = wrapper.findComponent({ name: "UsageMetricStrip" });
    expect(strip.props("startDate")).toContain("T");
    expect(strip.props("endDate")).toContain("T");
  });

  it("merges catalog models into the dropdown even without traffic", async () => {
    const wrapper = mountHome();
    await flushPromises();
    type ViewMethods = {
      modelOptions: Array<{ value: string; model: string | null }>;
    };
    const options = (wrapper.vm as unknown as ViewMethods).modelOptions;
    expect(options.map((o) => o.model)).toContain("catalog-idle-model");
  });

  it("shows the first-request checklist until an endpoint request exists", async () => {
    vi.mocked(logsApi.getLogStats).mockResolvedValueOnce({
      latest_timestamp: null,
      total: null,
      has_logs: false,
    });
    const wrapper = mountHome();
    await flushPromises();

    expect(logsApi.getLogStats).toHaveBeenCalledWith({
      log_type: "endpoint",
      exists_only: true,
    });
    expect(wrapper.find("[data-test='setup-checklist']").exists()).toBe(true);
    expect(wrapper.find("[data-test='strip']").exists()).toBe(false);
  });

  it("shows one consolidated empty state with label-specific text and wider-range CTA", async () => {
    const emptyStats = makeStats("unused");
    emptyStats.summary.total_requests = 0;
    emptyStats.by_model = [];
    vi.mocked(logsApi.getUsageStats).mockResolvedValueOnce(emptyStats);

    const wrapper = mountHome();
    await flushPromises();

    expect(wrapper.text()).toContain("home.emptyRangeForLabel");
    expect(wrapper.find("[data-test='strip']").exists()).toBe(false);
    expect(wrapper.find("[data-test='by-provider']").exists()).toBe(false);
    // Quota summary remains visible for admins when traffic drops to zero.
    expect(wrapper.find("[data-test='provider-quota-strip']").exists()).toBe(true);

    const wider = wrapper
      .findAll("button")
      .find((button) => button.text().includes("home.showLast30Days"));
    expect(wider).toBeDefined();
    vi.mocked(logsApi.getUsageStats).mockClear();
    await wider!.trigger("click");
    await flushPromises();
    expect(logsApi.getUsageStats).toHaveBeenCalledTimes(1);
  });

  it("empty range with a model filter offers clearing the model filter first", async () => {
    routeState.query = { model: "gpt-4o", preset: "7d" };
    const emptyStats = makeStats("unused");
    emptyStats.summary.total_requests = 0;
    emptyStats.by_model = [];
    vi.mocked(logsApi.getUsageStats).mockResolvedValueOnce(emptyStats);

    const wrapper = mountHome();
    await flushPromises();

    const clearBtn = wrapper
      .findAll("button")
      .find((button) => button.text().includes("home.clearModelFilter"));
    expect(clearBtn).toBeDefined();
    vi.mocked(logsApi.getUsageStats).mockClear();
    await clearBtn!.trigger("click");
    await flushPromises();
    const args = vi.mocked(logsApi.getUsageStats).mock.calls.at(-1)![0]!;
    expect(args.model).toBeUndefined();
  });

  it("restores preset and model from route.query on mount and replaces URL on change", async () => {
    routeState.query = { preset: "7d", model: "gpt-4o" };
    const wrapper = mountHome();
    await flushPromises();

    const args = vi.mocked(logsApi.getUsageStats).mock.calls[0]![0]!;
    expect(args.model).toBe("gpt-4o");
    expect(logsApi.getHourlyUsage).not.toHaveBeenCalled(); // 7d > 36h span

    routerReplace.mockClear();
    const bannerBtn = wrapper
      .findAll("button")
      .find((b) => b.attributes("aria-label") === "home.clearModelFilter");
    expect(bannerBtn).toBeDefined();
    vi.mocked(logsApi.getUsageStats).mockClear();
    await bannerBtn!.trigger("click");
    await flushPromises();

    expect(routerReplace).toHaveBeenCalledWith(
      expect.objectContaining({ query: { preset: "7d" } })
    );
    expect(vi.mocked(logsApi.getUsageStats).mock.calls.at(-1)![0]!.model).toBeUndefined();
  });

  it("restores custom start/end from route.query on mount", async () => {
    routeState.query = { preset: "custom", start: "2026-12-01", end: "2026-12-05" };
    mountHome();
    await flushPromises();
    const args = vi.mocked(logsApi.getUsageStats).mock.calls[0]![0]!;
    expect(args.start_date).toMatch(/^2026-12-01T00:00:00\.000/);
    expect(args.end_date).toMatch(/^2026-12-05T23:59:59\.999/);
  });

  it("builds provider and fallback corridor links with window and model query params", async () => {
    routeState.query = { model: "gpt-4o" };
    const stats = defaultStats();
    stats.summary.fallback_requests = 0;
    stats.by_provider = [
      {
        provider: "ollama",
        requests: 5,
        cost: 0,
        input_tokens: 0,
        output_tokens: 0,
      } as never,
      {
        provider: "openai",
        requests: 50,
        cost: 2,
        input_tokens: 0,
        output_tokens: 0,
      } as never,
    ];
    vi.mocked(logsApi.getUsageStats).mockResolvedValueOnce(stats);

    const wrapper = mountHome();
    await flushPromises();

    const links = wrapper.findAllComponents(RouterLinkStub);
    const openaiLink = links.find((l) => l.text().includes("openai"));
    expect(openaiLink).toBeDefined();
    const to = openaiLink!.props("to") as {
      path: string;
      query: Record<string, string>;
    };
    expect(to.path).toBe("/logs");
    expect(to.query.tab).toBe("proxy");
    expect(to.query.provider).toBe("openai");
    expect(to.query.model).toBe("gpt-4o");
    expect(to.query.start_date).toContain("T");
    expect(to.query.end_date).toContain("T");

    // Highest request count first: openai (50) before ollama (5).
    const providerLinks = links.filter(
      (l) => (l.props("to") as { query?: { provider?: string } })?.query?.provider
    );
    expect((providerLinks[0]!.props("to") as { query: { provider: string } }).query.provider).toBe(
      "openai"
    );

    // Fallback count 0: neutral styling and count label.
    const fallbackLink = links.find(
      (l) =>
        (l.props("to") as { query?: { had_fallback?: string } })?.query?.had_fallback === "true"
    );
    expect(fallbackLink).toBeDefined();
    expect(fallbackLink!.text()).toContain("home.fallbackWithCount");
    expect(fallbackLink!.classes().join(" ")).not.toContain("corridor-magenta");
  });

  it("does not let an older range response repaint the newer range", async () => {
    const older = deferred<UsageStatsResponse>();
    const newer = deferred<UsageStatsResponse>();
    vi.mocked(logsApi.getUsageStats)
      .mockResolvedValueOnce(makeStats("initial-model"))
      .mockImplementationOnce(() => older.promise)
      .mockImplementationOnce(() => newer.promise);

    const wrapper = mountHome();
    await flushPromises();

    type ViewMethods = {
      selectPreset: (preset: "7d" | "30d") => void;
    };
    const view = wrapper.vm as unknown as ViewMethods;
    view.selectPreset("7d");
    view.selectPreset("30d");

    newer.resolve(makeStats("newer-range"));
    await flushPromises();
    older.resolve(makeStats("older-range"));
    await flushPromises();

    const usage = wrapper.findComponent({ name: "UsageByModel" });
    expect(usage.props("byModel")).toEqual([expect.objectContaining({ model: "newer-range" })]);
  });
});

/** The project's TypeScript lib predates Promise.withResolvers. */
function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => {
    resolve = done;
  });
  return { promise, resolve };
}

function makeStats(model: string): UsageStatsResponse {
  return {
    summary: {
      total_cost: 0,
      total_requests: 1,
      cancelled_requests: 0,
      total_input_tokens: 0,
      total_output_tokens: 0,
      avg_response_time_ms: 0,
      success_rate: 100,
      avg_ttft_ms: 0,
      avg_tokens_per_second: 0,
      total_cache_creation_tokens: 0,
      total_cache_read_tokens: 0,
      total_cached_prompt_tokens: 0,
      cache_savings_usd: 0,
    },
    by_provider: [],
    by_model: [
      {
        model,
        provider: "openai",
        requests: 1,
        cost: 0,
        input_tokens: 0,
        output_tokens: 0,
        cache_creation_tokens: 0,
        cache_read_tokens: 0,
        cached_prompt_tokens: 0,
      },
    ],
    daily_usage: [],
  };
}
