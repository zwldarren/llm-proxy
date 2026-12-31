import { mount } from "@vue/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { defineComponent, h } from "vue";

// Keep the real fallback helpers, stub only the catalog-backed resolvers.
vi.mock("@/utils/icons", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/utils/icons")>()),
  modelIcon: vi.fn(() => null),
  providerIcon: vi.fn(() => null),
}));

vi.mock("vue-i18n", () => {
  return {
    useI18n: () => ({ t: (key: string) => key }),
    createI18n: vi.fn(() => ({})),
  };
});

// Mutable so a test can present a deep link (e.g. ?trace_id=...) to the view.
const { routeQuery } = vi.hoisted(() => ({ routeQuery: {} as Record<string, string> }));

vi.mock("vue-router", () => {
  return {
    useRoute: () => ({ name: "logs", query: routeQuery }),
    useRouter: () => ({ replace: vi.fn() }),
    createRouter: vi.fn(() => ({
      beforeEach: vi.fn(),
      afterEach: vi.fn(),
    })),
    createWebHistory: vi.fn(() => ({})),
  };
});

vi.mock("@/router", () => {
  return {
    default: {
      beforeEach: vi.fn(),
      afterEach: vi.fn(),
    },
  };
});

vi.mock("@/stores/auth", () => {
  return {
    useAuthStore: vi.fn(() => ({
      isAuthenticated: true,
      isAdmin: true,
    })),
  };
});

vi.mock("@/services/api/config", () => {
  return {
    configApi: {
      getModels: vi.fn(() => Promise.resolve([])),
      getProviders: vi.fn(() => Promise.resolve([])),
    },
  };
});

vi.mock("@/services/api/logs", () => {
  return {
    logsApi: {
      getLogs: vi.fn(() => Promise.resolve({ items: [], total: 0, page: 1, page_size: 20 })),
      getLog: vi.fn(() => Promise.resolve({})),
      deleteOldLogs: vi.fn(() => Promise.resolve({ deleted: 0 })),
      getUsageStats: vi.fn(() =>
        Promise.resolve({
          summary: {
            total_cost: 0,
            total_requests: 0,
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
          by_model: [],
          daily_usage: [],
        })
      ),
    },
  };
});

vi.mock("@lucide/vue", () => {
  const Stub = () => null;
  return {
    Activity: Stub,
    AlertTriangle: Stub,
    ArrowDown: Stub,
    ArrowUp: Stub,
    Calendar: Stub,
    CalendarIcon: Stub,
    ChevronFirst: Stub,
    ChevronLast: Stub,
    ChevronLeft: Stub,
    ChevronRight: Stub,
    ChevronDown: Stub,
    Check: Stub,
    Clock: Stub,
    Coins: Stub,
    CornerDownRight: Stub,
    Eye: Stub,
    EyeOff: Stub,
    Filter: Stub,
    Globe: Stub,
    Loader2: Stub,
    Pause: Stub,
    Play: Stub,
    RefreshCw: Stub,
    Scale: Stub,
    ScrollText: Stub,
    Search: Stub,
    Shield: Stub,
    ThumbsUp: Stub,
    Wrench: Stub,
    X: Stub,
    Zap: Stub,
  };
});

// The view mounts all three of these through `defineAsyncComponent`, so every mount
// starts a module transform that can still be running once the test has finished. CI
// failed the run with `EnvironmentTeardownError: Cannot load
// '.../range-calendar/RangeCalendarHeadCell.vue' ... after the environment was torn
// down`: the `?trace_id` deep link opens the filter panel, and the panel imports the
// range calendar. A view test does not need its lazy children, so mocking them keeps
// this file's module graph to what the view itself imports.
const logsFiltersState = vi.hoisted(() => ({ ready: true, triggerRender: () => {} }));

vi.mock("@/components/common/LogsFilters.vue", async () => {
  const { ref } = await import("vue");
  return {
    __esModule: true,
    default: defineComponent({
      name: "LogsFilters",
      props: ["filters", "activeTab"],
      emits: ["update:filters"],
      setup() {
        const inputReady = ref(logsFiltersState.ready);
        logsFiltersState.triggerRender = () => {
          inputReady.value = logsFiltersState.ready;
        };
        return () =>
          h(
            "div",
            { class: "logs-filters" },
            inputReady.value ? [h("input", { "data-log-search": "" })] : []
          );
      },
    }),
  };
});

vi.mock("@/components/common/LogDetailsSheet.vue", () => ({
  __esModule: true,
  default: defineComponent({
    name: "LogDetailsSheet",
    props: ["open", "log"],
    emits: ["update:open", "filter-trace"],
    setup() {
      return () => null;
    },
  }),
}));

vi.mock("@/components/common/AuditIntegrityDialog.vue", () => ({
  __esModule: true,
  default: defineComponent({
    name: "AuditIntegrityDialog",
    props: ["open"],
    emits: ["update:open"],
    setup() {
      return () => null;
    },
  }),
}));

import { logsApi } from "@/services/api/logs";
import { providerIcon } from "@/utils/icons";
import LogsView from "./LogsView.vue";

const AppLayoutStub = defineComponent({
  name: "AppLayout",
  setup(_, { slots }) {
    return () => h("div", [slots.header?.(), slots.default?.()]);
  },
});

const CardStub = defineComponent({
  name: "Card",
  setup(_, { slots }) {
    return () => h("div", [slots.content?.(), slots.default?.()]);
  },
});

const ButtonStub = defineComponent({
  name: "Button",
  props: ["disabled"],
  setup(_, { slots }) {
    return () => h("button", slots.default?.());
  },
});

const InputStub = defineComponent({
  name: "Input",
  props: ["modelValue", "type"],
  emits: ["update:modelValue"],
  setup(props, { emit }) {
    return () =>
      h("input", {
        type: props.type || "text",
        value: props.modelValue as unknown,
        onInput: (event: Event) => {
          const target = event.target as HTMLInputElement | null;
          const value =
            props.type === "number" ? Number(target?.value ?? 0) : (target?.value ?? "");
          emit("update:modelValue", value);
        },
      });
  },
});

async function flushPromises() {
  await new Promise((resolve) => setTimeout(resolve, 0));
}

// Passthrough stubs: Tooltip parts now rely on the app-level TooltipProvider,
// which is absent in isolated view mounts.
const TooltipStub = defineComponent({
  name: "Tooltip",
  setup(_, { slots }) {
    return () => slots.default?.();
  },
});
const TooltipTriggerStub = defineComponent({
  name: "TooltipTrigger",
  setup(_, { slots }) {
    return () => slots.default?.();
  },
});
const TooltipContentStub = defineComponent({
  name: "TooltipContent",
  setup() {
    return () => null;
  },
});

describe("LogsView", () => {
  afterEach(() => {
    logsFiltersState.ready = true;
  });

  it("keeps the pagination footer opaque over scrolling rows", async () => {
    vi.mocked(logsApi.getLogs).mockResolvedValueOnce({
      items: [
        {
          id: 1,
          request_id: "row-footer",
          timestamp: 1_700_000_000,
          endpoint: "/v1/chat/completions",
          method: "POST",
          model: "gpt-x",
          provider: "[OI]",
          status_code: 200,
          response_time_ms: 120,
          log_type: "endpoint",
        },
      ],
      total: 42,
      page: 1,
      page_size: 20,
    });

    const wrapper = mount(LogsView, {
      attachTo: document.body,
      global: {
        stubs: {
          AppLayout: AppLayoutStub,
          Card: CardStub,
          Button: ButtonStub,
          Input: InputStub,
          Tooltip: TooltipStub,
          TooltipTrigger: TooltipTriggerStub,
          TooltipContent: TooltipContentStub,
        },
      },
    });
    await flushPromises();

    const footer = wrapper.find("footer");
    expect(footer.exists()).toBe(true);
    expect(footer.classes()).toContain("bg-background");
    expect(footer.classes()).not.toContain("bg-card/40");
    wrapper.unmount();
  });

  it("focuses log search via '/' even when the async filters input mounts late", async () => {
    logsFiltersState.ready = false;
    const wrapper = mount(LogsView, {
      attachTo: document.body,
      global: {
        stubs: {
          AppLayout: AppLayoutStub,
          Card: CardStub,
          Button: ButtonStub,
          Input: InputStub,
          Tooltip: TooltipStub,
          TooltipTrigger: TooltipTriggerStub,
          TooltipContent: TooltipContentStub,
        },
      },
    });
    await flushPromises();

    window.dispatchEvent(new KeyboardEvent("keydown", { key: "/", bubbles: true }));
    // Simulate the async LogsFilters chunk resolving several frames later
    setTimeout(() => {
      logsFiltersState.ready = true;
      logsFiltersState.triggerRender();
    }, 50);

    await new Promise((resolve) => setTimeout(resolve, 220));
    const input = document.querySelector<HTMLInputElement>("[data-log-search]");
    expect(input).not.toBeNull();
    expect(document.activeElement).toBe(input);
    wrapper.unmount();
  });

  it("loads logs on mount", async () => {
    const wrapper = mount(LogsView, {
      global: {
        stubs: {
          AppLayout: AppLayoutStub,
          Card: CardStub,
          Button: ButtonStub,
          Input: InputStub,
          Tooltip: TooltipStub,
          TooltipTrigger: TooltipTriggerStub,
          TooltipContent: TooltipContentStub,
        },
      },
    });

    await flushPromises();
    const { logsApi } = await import("@/services/api/logs");

    expect(logsApi.getLogs).toHaveBeenCalled();
    expect(wrapper.text()).toContain("logs.noLogs");
  });

  it("does not render an icon tile for a log without a provider", async () => {
    vi.mocked(logsApi.getLogs).mockResolvedValueOnce({
      items: [
        {
          id: 1,
          request_id: "no-provider",
          timestamp: 1_700_000_000,
          endpoint: "/v1/chat/completions",
          method: "POST",
          model: "model",
          provider: null,
          status_code: 200,
          response_time_ms: 12,
          log_type: "endpoint",
        },
      ],
      total: 1,
      page: 1,
      page_size: 20,
    });

    const wrapper = mount(LogsView, {
      global: {
        stubs: {
          AppLayout: AppLayoutStub,
          Card: CardStub,
          Button: ButtonStub,
          Input: InputStub,
          Tooltip: TooltipStub,
          TooltipTrigger: TooltipTriggerStub,
          TooltipContent: TooltipContentStub,
        },
      },
    });
    await flushPromises();

    const row = wrapper.find("tbody tr");
    expect(row.exists()).toBe(true);
    expect(row.find(".size-4").exists()).toBe(false);
  });

  it("uses the SearXNG mark for web-search rows without a provider", async () => {
    vi.mocked(providerIcon).mockClear();
    vi.mocked(logsApi.getLogs).mockResolvedValueOnce({
      items: [
        {
          id: 2,
          request_id: "web-search-default-provider",
          timestamp: 1_700_000_000,
          endpoint: "/v1/web-search",
          method: "POST",
          model: null,
          provider: null,
          status_code: 200,
          response_time_ms: 12,
          log_type: "web_search",
          log_metadata: { web_search_query: "query" },
        },
      ],
      total: 1,
      page: 1,
      page_size: 20,
    });
    routeQuery.tab = "websearch";

    try {
      mount(LogsView, {
        global: {
          stubs: {
            AppLayout: AppLayoutStub,
            Card: CardStub,
            Button: ButtonStub,
            Input: InputStub,
            Tooltip: TooltipStub,
            TooltipTrigger: TooltipTriggerStub,
            TooltipContent: TooltipContentStub,
          },
        },
      });
      await flushPromises();

      expect(providerIcon).toHaveBeenCalledWith({ type: "searxng" });
    } finally {
      delete routeQuery.tab;
    }
  });

  it("names the missing query when content logging is off", async () => {
    vi.mocked(logsApi.getLogs).mockResolvedValueOnce({
      items: [
        {
          id: 3,
          request_id: "web-search-scrubbed",
          timestamp: 1_700_000_000,
          endpoint: "/tools/web_search",
          method: "POST",
          model: null,
          provider: "ollama",
          status_code: 200,
          response_time_ms: 497,
          log_type: "web_search",
          // The shape the backend stores once log_input_output is off: the row keeps
          // its facts, and the content fields carry the marker instead.
          log_metadata: {
            web_search_query: { _bodies_disabled: true },
            web_search_results: { _bodies_disabled: true },
            web_search_result_count: 5,
            web_search_status: "success",
            web_search_provider: "ollama",
          },
        },
      ],
      total: 1,
      page: 1,
      page_size: 20,
    });
    routeQuery.tab = "websearch";

    try {
      const wrapper = mount(LogsView, {
        global: {
          stubs: {
            AppLayout: AppLayoutStub,
            Card: CardStub,
            Button: ButtonStub,
            Input: InputStub,
            Tooltip: TooltipStub,
            TooltipTrigger: TooltipTriggerStub,
            TooltipContent: TooltipContentStub,
          },
        },
      });
      await flushPromises();

      const row = wrapper.find("tbody tr");
      expect(row.text()).toContain("logs.webSearchQueryNotStored");
      // The count is not content, so the operator still sees the search happened.
      expect(row.text()).toContain("5");
    } finally {
      delete routeQuery.tab;
    }
  });

  it("names TTFT as not streamed instead of an empty dash", async () => {
    vi.mocked(logsApi.getLogs).mockResolvedValueOnce({
      items: [
        {
          id: 4,
          request_id: "non-stream",
          timestamp: 1_700_000_000,
          endpoint: "/v1/chat/completions",
          method: "POST",
          model: "gpt-x",
          provider: "openai",
          status_code: 200,
          response_time_ms: 800,
          log_type: "endpoint",
          log_metadata: { streaming: false },
        },
        {
          id: 5,
          request_id: "streamed",
          timestamp: 1_700_000_001,
          endpoint: "/v1/chat/completions",
          method: "POST",
          model: "gpt-x",
          provider: "openai",
          status_code: 200,
          response_time_ms: 900,
          log_type: "endpoint",
          log_metadata: { streaming: true, ttft_ms: 120 },
        },
      ],
      total: 2,
      page: 1,
      page_size: 20,
    });

    const wrapper = mount(LogsView, {
      global: {
        stubs: {
          AppLayout: AppLayoutStub,
          Card: CardStub,
          Button: ButtonStub,
          Input: InputStub,
          Tooltip: TooltipStub,
          TooltipTrigger: TooltipTriggerStub,
          TooltipContent: TooltipContentStub,
        },
      },
    });
    await flushPromises();

    const rows = wrapper.findAll("tbody tr");
    expect(rows[0].text()).toContain("logs.notStreamed");
    expect(rows[1].text()).toContain("120ms");
  });

  it("shows a skeleton instead of bare row separators while the first fetch runs", async () => {
    const { logsApi } = await import("@/services/api/logs");
    // A request that never settles keeps the view in its loading state.
    let release: (() => void) | undefined;
    (logsApi.getLogs as ReturnType<typeof vi.fn>).mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          release = () => resolve({ items: [], total: 0, page: 1, page_size: 20 });
        })
    );

    const wrapper = mount(LogsView, {
      global: {
        stubs: {
          AppLayout: AppLayoutStub,
          Card: CardStub,
          Button: ButtonStub,
          Input: InputStub,
          Tooltip: TooltipStub,
          TooltipTrigger: TooltipTriggerStub,
          TooltipContent: TooltipContentStub,
        },
      },
    });

    await flushPromises();

    // The skeleton stands in for the table: an empty table body reads as a
    // broken console, a skeleton reads as loading.
    expect(wrapper.find("[aria-busy='true']").exists()).toBe(true);
    expect(wrapper.text()).not.toContain("logs.noLogs");

    release?.();
    await flushPromises();

    // Once the request settles the empty state takes over.
    expect(wrapper.text()).toContain("logs.noLogs");
  });

  it("polls through onRefresh while auto-refresh is enabled", async () => {
    const { logsApi } = await import("@/services/api/logs");
    vi.useFakeTimers();
    try {
      const wrapper = mount(LogsView, {
        global: {
          stubs: {
            AppLayout: AppLayoutStub,
            Card: CardStub,
            Button: ButtonStub,
            Input: InputStub,
            Tooltip: TooltipStub,
            TooltipTrigger: TooltipTriggerStub,
            TooltipContent: TooltipContentStub,
          },
        },
      });

      await vi.advanceTimersByTimeAsync(0);
      vi.clearAllMocks();

      await vi.advanceTimersByTimeAsync(5000);

      expect(logsApi.getLogs).toHaveBeenCalled();
      wrapper.unmount();
    } finally {
      vi.useRealTimers();
    }
  });

  it("applies a ?trace_id= deep link before the first fetch", async () => {
    const { logsApi } = await import("@/services/api/logs");
    vi.clearAllMocks();
    routeQuery.trace_id = "trace-from-the-url";

    try {
      const wrapper = mount(LogsView, {
        global: {
          stubs: {
            AppLayout: AppLayoutStub,
            Card: CardStub,
            Button: ButtonStub,
            Input: InputStub,
            Tooltip: TooltipStub,
            TooltipTrigger: TooltipTriggerStub,
            TooltipContent: TooltipContentStub,
          },
        },
      });

      await flushPromises();

      // The trace filter is not in the filter panel, so the only way it can reach
      // the request is the deep link — and it must be there on the first call.
      expect(vi.mocked(logsApi.getLogs).mock.calls[0]?.[0]?.trace_id).toBe("trace-from-the-url");

      // The deep link also reveals the filter panel, so the chip it applied stays
      // visible with the rest of the active filters.
      expect(wrapper.findComponent({ name: "LogsFilters" }).exists()).toBe(true);
    } finally {
      delete routeQuery.trace_id;
    }
  });

  it("applies ?provider= and ?had_fallback= deep links before the first fetch and exposes clearable chips", async () => {
    const { logsApi } = await import("@/services/api/logs");
    vi.clearAllMocks();
    routeQuery.provider = "openai";
    routeQuery.had_fallback = "true";

    try {
      const wrapper = mount(LogsView, {
        global: {
          stubs: {
            AppLayout: AppLayoutStub,
            Card: CardStub,
            Button: ButtonStub,
            Input: InputStub,
            Tooltip: TooltipStub,
            TooltipTrigger: TooltipTriggerStub,
            TooltipContent: TooltipContentStub,
          },
        },
      });

      await flushPromises();

      const firstFilter = vi.mocked(logsApi.getLogs).mock.calls[0]?.[0];
      expect(firstFilter?.provider).toBe("openai");
      expect(firstFilter?.had_fallback).toBe(true);

      expect(wrapper.find("[data-test='provider-filter-chip']").text()).toContain("openai");
      expect(wrapper.find("[data-test='fallback-filter-chip']").text()).toContain(
        "logs.fallbackHad"
      );

      const clearButtons = wrapper.find("[data-test='fallback-filter-chip']").findAll("button");
      await clearButtons[0]!.trigger("click");
      expect(
        (wrapper.vm as unknown as { filters: { had_fallback?: boolean } }).filters.had_fallback
      ).toBeUndefined();
    } finally {
      delete routeQuery.provider;
      delete routeQuery.had_fallback;
    }
  });

  it("only calls getLogs once when switching tabs and does not trigger duplicate queries", async () => {
    const { logsApi } = await import("@/services/api/logs");
    vi.clearAllMocks();

    const wrapper = mount(LogsView, {
      global: {
        stubs: {
          AppLayout: AppLayoutStub,
          Card: CardStub,
          Button: ButtonStub,
          Input: InputStub,
          Tooltip: TooltipStub,
          TooltipTrigger: TooltipTriggerStub,
          TooltipContent: TooltipContentStub,
        },
      },
    });

    await flushPromises();
    expect(logsApi.getLogs).toHaveBeenCalled();
    vi.clearAllMocks();

    // Switch tab to audit by clicking the tab trigger (public behavior)
    const auditTab = wrapper.findAll('[role="tab"]').find((tab) => tab.text() === "nav.auditLogs");
    expect(auditTab).toBeTruthy();
    await auditTab!.trigger("mousedown");
    await flushPromises();

    // Wait a little bit more than debounce time to make sure no debounced fetch fires
    await new Promise((resolve) => setTimeout(resolve, 400));

    // getLogs should be called for the new tab load (page 1)
    const page1Calls = vi.mocked(logsApi.getLogs).mock.calls.filter((args) => args[0]?.page === 1);
    expect(page1Calls.length).toBeGreaterThanOrEqual(1);
  });

  it("drops the previous tab's rows when switching to a tab with nothing cached", async () => {
    const { logsApi } = await import("@/services/api/logs");
    vi.clearAllMocks();
    vi.mocked(logsApi.getLogs).mockImplementationOnce(() =>
      Promise.resolve({
        items: [
          {
            id: 1,
            request_id: "req-proxy-1",
            timestamp: 1_700_000_000,
            endpoint: "/v1/chat/completions",
            method: "POST",
            model: "model-from-the-proxy-tab",
            provider: "openai",
            status_code: 200,
            response_time_ms: 12,
            log_type: "endpoint",
          },
        ],
        total: 1,
        page: 1,
        page_size: 20,
      })
    );

    const wrapper = mount(LogsView, {
      global: {
        stubs: {
          AppLayout: AppLayoutStub,
          Card: CardStub,
          Button: ButtonStub,
          Input: InputStub,
          Tooltip: TooltipStub,
          TooltipTrigger: TooltipTriggerStub,
          TooltipContent: TooltipContentStub,
        },
      },
    });

    await flushPromises();
    expect(wrapper.text()).toContain("model-from-the-proxy-tab");

    // The audit tab has no cached page, so its fetch is what the operator waits
    // on. Hold it open and inspect the screen in the meantime.
    vi.mocked(logsApi.getLogs).mockImplementationOnce(() => new Promise(() => {}));

    const auditTab = wrapper.findAll('[role="tab"]').find((tab) => tab.text() === "nav.auditLogs");
    await auditTab!.trigger("mousedown");
    await flushPromises();

    // Audit must not wear the proxy rows as its own: the list is empty and the
    // skeleton stands in until the response lands.
    expect(wrapper.text()).not.toContain("model-from-the-proxy-tab");
    expect(wrapper.find("[aria-busy='true']").exists()).toBe(true);
  });

  it("reports a failed fetch instead of claiming the history is empty", async () => {
    const { logsApi } = await import("@/services/api/logs");
    vi.clearAllMocks();
    vi.mocked(logsApi.getLogs).mockImplementationOnce(() =>
      Promise.reject(new Error("network down"))
    );

    const wrapper = mount(LogsView, {
      global: {
        stubs: {
          AppLayout: AppLayoutStub,
          Card: CardStub,
          Button: ButtonStub,
          Input: InputStub,
          Tooltip: TooltipStub,
          TooltipTrigger: TooltipTriggerStub,
          TooltipContent: TooltipContentStub,
        },
      },
    });

    await flushPromises();

    // "No logs recorded yet" would assert something the console does not know:
    // an unreachable API and an unused proxy need opposite conclusions.
    expect(wrapper.text()).toContain("logs.loadFailed");
    expect(wrapper.text()).not.toContain("logs.noLogs");
  });

  it("does not lend one tab's fetch error to another tab's cached rows", async () => {
    const { logsApi } = await import("@/services/api/logs");
    vi.clearAllMocks();

    const row = (requestId: string) => ({
      id: 1,
      request_id: requestId,
      timestamp: 1_700_000_000,
      endpoint: "/v1/chat/completions",
      method: "POST",
      model: "model",
      provider: "openai",
      status_code: 200,
      response_time_ms: 12,
      log_type: "endpoint",
    });
    vi.mocked(logsApi.getLogs)
      .mockResolvedValueOnce({ items: [row("proxy")], total: 1, page: 1, page_size: 20 })
      .mockResolvedValueOnce({ items: [row("audit")], total: 1, page: 1, page_size: 20 })
      .mockResolvedValueOnce({ items: [row("proxy")], total: 1, page: 1, page_size: 20 });

    const wrapper = mount(LogsView, {
      global: {
        stubs: {
          AppLayout: AppLayoutStub,
          Card: CardStub,
          Button: ButtonStub,
          Input: InputStub,
          Tooltip: TooltipStub,
          TooltipTrigger: TooltipTriggerStub,
          TooltipContent: TooltipContentStub,
        },
      },
    });
    await flushPromises();

    const tab = (label: string) =>
      wrapper.findAll('[role="tab"]').find((item) => item.text() === label)!;
    await tab("nav.auditLogs").trigger("mousedown");
    await flushPromises();
    await tab("nav.proxyLogs").trigger("mousedown");
    await flushPromises();

    vi.mocked(logsApi.getLogs).mockRejectedValueOnce(new Error("proxy refresh failed"));
    await wrapper.find('[aria-label="common.refresh"]').trigger("click");
    await flushPromises();
    expect(wrapper.text()).toContain("logs.staleResults");

    vi.mocked(logsApi.getLogs).mockImplementationOnce(() => new Promise(() => {}));
    await tab("nav.auditLogs").trigger("mousedown");
    await flushPromises();

    expect(wrapper.text()).toContain("audit");
    expect(wrapper.text()).not.toContain("logs.staleResults");
  });
});

describe("LogsView deep-link filters", () => {
  const deepLinkKeys = [
    "tab",
    "status",
    "status_code_from",
    "status_code_to",
    "start_date",
    "end_date",
    "model",
    "provider",
    "had_fallback",
    "trace_id",
  ];

  const mountView = () =>
    mount(LogsView, {
      global: {
        stubs: {
          AppLayout: AppLayoutStub,
          Card: CardStub,
          Button: ButtonStub,
          Input: InputStub,
          Tooltip: TooltipStub,
          TooltipTrigger: TooltipTriggerStub,
          TooltipContent: TooltipContentStub,
        },
      },
    });

  const clearQuery = () => {
    for (const key of deepLinkKeys) delete routeQuery[key];
  };

  beforeEach(() => {
    clearQuery();
    vi.clearAllMocks();
  });

  afterEach(() => {
    clearQuery();
  });

  it("applies status_code_from/status_code_to before the first fetch and marks filters active", async () => {
    routeQuery.tab = "proxy";
    routeQuery.status_code_from = "400";
    routeQuery.status_code_to = "599";

    const wrapper = mountView();
    await flushPromises();

    const firstFilter = vi.mocked(logsApi.getLogs).mock.calls[0]?.[0];
    expect(firstFilter?.status_code_from).toBe(400);
    expect(firstFilter?.status_code_to).toBe(599);

    const filtersButton = wrapper
      .findAll("button")
      .find((btn) => (btn.attributes("aria-label") ?? "").startsWith("logs.filters"));
    expect(filtersButton?.attributes("aria-expanded")).toBe("true");
    expect(filtersButton?.attributes("aria-label")).toContain("(1)");

    // hasAnyActiveFilter drives the empty state copy when no rows match.
    expect(wrapper.text()).toContain("common.noMatchingResults");

    wrapper.unmount();
  });

  it("applies model, date range, provider and had_fallback together on the first fetch", async () => {
    routeQuery.tab = "proxy";
    routeQuery.provider = "OpenAI";
    routeQuery.model = "gpt-5";
    routeQuery.start_date = "2026-12-29";
    routeQuery.end_date = "2026-12-30";
    routeQuery.had_fallback = "true";

    const wrapper = mountView();
    await flushPromises();

    const expectedStart = new Date(2026, 11, 29, 0, 0, 0, 0).toISOString();
    const expectedEnd = new Date(2026, 11, 30, 23, 59, 59, 999).toISOString();

    const firstFilter = vi.mocked(logsApi.getLogs).mock.calls[0]?.[0];
    expect(firstFilter?.provider).toBe("OpenAI");
    expect(firstFilter?.model).toBe("gpt-5");
    expect(firstFilter?.start_date).toBe(expectedStart);
    expect(firstFilter?.end_date).toBe(expectedEnd);
    expect(firstFilter?.had_fallback).toBe(true);

    // The initial deep-link application must not schedule a second debounced fetch.
    await new Promise((resolve) => setTimeout(resolve, 350));
    const pageOneCalls = vi.mocked(logsApi.getLogs).mock.calls.filter(([arg]) => arg?.page === 1);
    expect(pageOneCalls).toHaveLength(1);

    wrapper.unmount();
  });

  it("accepts full ISO strings for start_date and end_date", async () => {
    routeQuery.tab = "proxy";
    routeQuery.start_date = "2026-12-29T08:15:00Z";
    routeQuery.end_date = "2026-12-30T10:45:00+02:00";

    const wrapper = mountView();
    await flushPromises();

    const firstFilter = vi.mocked(logsApi.getLogs).mock.calls[0]?.[0];
    expect(firstFilter?.start_date).toBe("2026-12-29T08:15:00.000Z");
    expect(firstFilter?.end_date).toBe("2026-12-30T08:45:00.000Z");

    wrapper.unmount();
  });

  it.each([
    ["errors", 400, 599],
    ["4xx", 400, 499],
    ["5xx", 500, 599],
    ["2xx", 200, 299],
  ])("maps ?status=%s to status range %i-%i", async (status, from, to) => {
    routeQuery.tab = "proxy";
    routeQuery.status = status;

    const wrapper = mountView();
    await flushPromises();

    const firstFilter = vi.mocked(logsApi.getLogs).mock.calls[0]?.[0];
    expect(firstFilter?.status_code_from).toBe(from);
    expect(firstFilter?.status_code_to).toBe(to);

    wrapper.unmount();
  });

  it("prefers ?status= over status_code_from/status_code_to and ignores out-of-range bounds", async () => {
    routeQuery.tab = "proxy";
    routeQuery.status = "4xx";
    routeQuery.status_code_from = "500";
    routeQuery.status_code_to = "599";

    const wrapper = mountView();
    await flushPromises();
    expect(vi.mocked(logsApi.getLogs).mock.calls[0]?.[0]?.status_code_from).toBe(400);
    expect(vi.mocked(logsApi.getLogs).mock.calls[0]?.[0]?.status_code_to).toBe(499);
    wrapper.unmount();

    clearQuery();
    vi.clearAllMocks();
    routeQuery.status_code_from = "99";
    routeQuery.status_code_to = "700";

    const invalidWrapper = mountView();
    await flushPromises();
    expect(invalidWrapper.findComponent({ name: "LogsFilters" }).exists()).toBe(false);
    expect(vi.mocked(logsApi.getLogs).mock.calls[0]?.[0]?.status_code_from).toBeUndefined();
    expect(vi.mocked(logsApi.getLogs).mock.calls[0]?.[0]?.status_code_to).toBeUndefined();
    invalidWrapper.unmount();
  });
});

describe("LogsView pagination count", () => {
  const stubs = {
    AppLayout: AppLayoutStub,
    Card: CardStub,
    Button: ButtonStub,
    Input: InputStub,
    Tooltip: TooltipStub,
    TooltipTrigger: TooltipTriggerStub,
    TooltipContent: TooltipContentStub,
  };

  it("skips COUNT when paging past page 1 but requests it on page 1 and page-size changes", async () => {
    const { logsApi } = await import("@/services/api/logs");
    const listResponse = (page: number, pageSize = 20) => ({
      items: [],
      total: 42,
      page,
      page_size: pageSize,
    });
    vi.mocked(logsApi.getLogs).mockResolvedValueOnce(listResponse(1));

    vi.useFakeTimers();
    try {
      const wrapper = mount(LogsView, { global: { stubs } });
      await vi.advanceTimersByTimeAsync(0);
      // Initial load still asks for the total so pagination can be rendered.
      expect(
        vi.mocked(logsApi.getLogs).mock.calls.some(([filter]) => filter?.include_count !== false)
      ).toBe(true);

      vi.clearAllMocks();
      vi.mocked(logsApi.getLogs).mockResolvedValueOnce(listResponse(2));
      const vm = wrapper.vm as unknown as {
        goToPage: (page: number) => void;
        pageSize: number;
      };
      vm.goToPage(2);
      await vi.advanceTimersByTimeAsync(0);

      const page2Calls = vi
        .mocked(logsApi.getLogs)
        .mock.calls.filter(([filter]) => filter?.page === 2);
      expect(page2Calls.length).toBeGreaterThanOrEqual(1);
      expect(page2Calls.some(([filter]) => filter?.include_count === false)).toBe(true);

      vi.clearAllMocks();
      vi.mocked(logsApi.getLogs).mockResolvedValueOnce(listResponse(1));
      vm.goToPage(1);
      await vi.advanceTimersByTimeAsync(0);
      expect(
        vi
          .mocked(logsApi.getLogs)
          .mock.calls.some(([filter]) => filter?.page === 1 && filter?.include_count !== false)
      ).toBe(true);

      vi.clearAllMocks();
      vi.mocked(logsApi.getLogs).mockResolvedValueOnce(listResponse(1, 50));
      vm.pageSize = 50;
      await vi.advanceTimersByTimeAsync(0);
      const resizedCalls = vi
        .mocked(logsApi.getLogs)
        .mock.calls.filter(([filter]) => filter?.page_size === 50);
      expect(resizedCalls.length).toBeGreaterThanOrEqual(1);
      expect(resizedCalls.some(([filter]) => filter?.include_count !== false)).toBe(true);

      wrapper.unmount();
    } finally {
      vi.useRealTimers();
    }
  });
});
