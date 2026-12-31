import { createPinia, setActivePinia } from "pinia";
import { flushPromises, mount } from "@vue/test-utils";
import { defineComponent, h, reactive } from "vue";
import { beforeEach, describe, expect, it, vi } from "vitest";
import i18n from "@/i18n";
import { STORAGE_KEYS } from "@/constants/storageKeys";
import type { ProviderRead } from "@/types/schemas";
import ProvidersView from "./ProvidersView.vue";

const getProviders = vi.fn();
const getProviderTypes = vi.fn();
const getProviderQuota = vi.fn();
const refreshProviderQuota = vi.fn();
const routerReplace = vi.fn().mockResolvedValue(undefined);

vi.mock("@/services/api/config", () => ({
  configApi: {
    getProviders: (...args: unknown[]) => getProviders(...args),
    getProviderTypes: (...args: unknown[]) => getProviderTypes(...args),
    getModels: vi.fn().mockResolvedValue([]),
    getProviderQuota: (...args: unknown[]) => getProviderQuota(...args),
    refreshProviderQuota: (...args: unknown[]) => refreshProviderQuota(...args),
  },
  circuitBreakerApi: {
    listStates: vi.fn().mockResolvedValue({ circuits: [] }),
  },
}));

vi.mock("vue-sonner", () => ({
  toast: { success: vi.fn(), error: vi.fn(), warning: vi.fn() },
}));

const viewState = reactive<{ path: string; hash: string; query: Record<string, string> }>({
  path: "/config/providers",
  hash: "",
  query: {},
});

vi.mock("vue-router", () => ({
  RouterLink: { props: ["to"], template: "<a><slot /></a>" },
  useRoute: () => viewState,
  useRouter: () => ({ replace: routerReplace }),
}));

vi.mock("@/components/common/ConfirmDialog.vue", () => ({
  __esModule: true,
  default: defineComponent({ render: () => null }),
}));
vi.mock("@/components/config/ProviderDialog.vue", () => ({
  __esModule: true,
  default: defineComponent({ render: () => null }),
}));
vi.mock("@/components/layout/AppLayout.vue", () => ({
  __esModule: true,
  default: defineComponent({
    setup(_, { slots }) {
      return () => h("div", [slots.header?.(), slots.default?.()]);
    },
  }),
}));
vi.mock("@/components/providers/ProviderQuotaSheet.vue", () => ({
  __esModule: true,
  default: defineComponent({
    props: ["open", "providers", "selectedProviderName"],
    emits: ["update:open", "update:selectedProviderName"],
    setup(props, { emit }) {
      return () =>
        h("div", {
          "data-test": "provider-quota-sheet-stub",
          "data-open": String(props.open),
          "data-selected": props.selectedProviderName ?? "",
          "data-count": String(props.providers?.length ?? 0),
          onClick: () => emit("update:open", false),
        });
    },
  }),
}));

function provider(id: number, name: string, type = "openai"): ProviderRead {
  return {
    id,
    name,
    type,
    base_url: "https://api.example.com",
    models: [],
  } as unknown as ProviderRead;
}

function mountView() {
  return mount(ProvidersView, {
    global: {
      plugins: [i18n],
      stubs: {
        teleport: true,
        AppLayout: defineComponent({
          setup(_, { slots }) {
            return () => h("div", [slots.header?.(), slots.default?.()]);
          },
        }),
        RouterLink: { props: ["to"], template: "<a><slot /></a>" },
        ProviderListItem: {
          props: ["provider", "quotaSupported"],
          emits: ["open-quota"],
          template:
            '<div class="provider-list-item-stub" :data-quota-supported="String(quotaSupported)" @click="$emit(\'open-quota\')">{{ provider.name }}</div>',
        },
        PageHeader: { template: "<div><slot name='actions' /></div>" },
        FilterBar: { template: "<div><slot /></div>" },
        ViewToggle: {
          props: ["modelValue"],
          emits: ["update:modelValue"],
          template: `<div>
            <button data-test="mode-table" @click="$emit('update:modelValue', 'table')">table</button>
            <button data-test="mode-list" @click="$emit('update:modelValue', 'list')">list</button>
          </div>`,
        },
      },
    },
  });
}

describe("ProvidersView", () => {
  beforeEach(() => {
    setActivePinia(createPinia());
    vi.clearAllMocks();
    localStorage.clear();
    viewState.hash = "";
    viewState.query = {};
    getProviderTypes.mockResolvedValue([
      { type: "openai", name_en: "OpenAI", name_zh: "OpenAI", supports_quota: false },
      { type: "opencode-go", name_en: "OpenCode Go", name_zh: "OpenCode Go", supports_quota: true },
      { type: "deepseek", name_en: "DeepSeek", name_zh: "DeepSeek", supports_quota: true },
    ]);
    getProviders.mockResolvedValue([provider(1, "oa-1"), provider(2, "oa-2")]);
    getProviderQuota.mockResolvedValue({
      provider_name: "go-1",
      provider_type: "opencode-go",
      supported: true,
      kind: "subscription",
      status: "ok",
      windows: [{ id: "five_hour", label: "5h", remaining_percent: 70, used_percent: 30 }],
      balances: [],
      companion_linked: false,
      fetched_at: "2026-12-30T00:00:00Z",
      cached: false,
      stale: false,
    });
    refreshProviderQuota.mockResolvedValue({
      provider_name: "go-1",
      provider_type: "opencode-go",
      supported: true,
      kind: "subscription",
      status: "ok",
      windows: [{ id: "five_hour", label: "5h", remaining_percent: 75, used_percent: 25 }],
      balances: [],
      companion_linked: false,
      fetched_at: "2026-12-30T00:00:00Z",
      cached: false,
      stale: false,
    });
  });

  it("focuses on the providers table and hides quota chrome when no provider supports quota", async () => {
    const wrapper = mountView();
    await flushPromises();

    expect(wrapper.find("table").exists()).toBe(true);
    expect(wrapper.text()).toContain("oa-1");
    expect(wrapper.find('[data-test="open-quota-sheet-btn"]').exists()).toBe(false);
    expect(wrapper.find('[data-test="table-quota-refresh-all"]').exists()).toBe(false);
    expect(getProviderQuota).not.toHaveBeenCalled();

    await wrapper.find('[data-test="mode-list"]').trigger("click");
    await flushPromises();
    expect(wrapper.find("table").exists()).toBe(false);
    expect(wrapper.findAll(".provider-list-item-stub")).toHaveLength(2);

    await wrapper.find('[data-test="mode-table"]').trigger("click");
    await flushPromises();
    expect(wrapper.find("table").exists()).toBe(true);
  });

  it("renders inline quota column and header button when quota-capable providers exist", async () => {
    getProviders.mockResolvedValue([
      provider(1, "go-1", "opencode-go"),
      provider(2, "oa-1", "openai"),
    ]);
    const wrapper = mountView();
    await flushPromises();

    expect(getProviderQuota).toHaveBeenCalledWith("go-1", false);
    expect(wrapper.find('[data-test="open-quota-sheet-btn"]').exists()).toBe(true);
    expect(wrapper.find('[data-quota-cell="go-1"]').exists()).toBe(true);

    // Clicking the inline quota cell opens the sheet for that provider.
    await wrapper.find('[data-quota-cell="go-1"]').trigger("click");
    const sheet = wrapper.find('[data-test="provider-quota-sheet-stub"]');
    expect(sheet.attributes("data-open")).toBe("true");
    expect(sheet.attributes("data-selected")).toBe("go-1");

    // Clicking table header refresh force-refreshes quota providers.
    await wrapper.find('[data-test="table-quota-refresh-all"]').trigger("click");
    await flushPromises();
    expect(refreshProviderQuota).toHaveBeenCalledWith("go-1");
  });

  it("opens the quota sheet automatically on #plans-quota or ?quota= deep links", async () => {
    getProviders.mockResolvedValue([
      provider(1, "go-1", "opencode-go"),
      provider(2, "ds-1", "deepseek"),
    ]);
    viewState.hash = "#plans-quota";
    viewState.query = { quota: "ds-1" };

    const wrapper = mountView();
    await flushPromises();

    const sheet = wrapper.find('[data-test="provider-quota-sheet-stub"]');
    expect(sheet.attributes("data-open")).toBe("true");
    expect(sheet.attributes("data-selected")).toBe("ds-1");

    // Closing the sheet clears the deep-link hash/query.
    await sheet.trigger("click");
    expect(routerReplace).toHaveBeenCalledWith({
      path: "/config/providers",
      query: {},
      hash: "",
    });
  });

  it("persists view mode via storage key", async () => {
    const wrapper = mountView();
    await flushPromises();
    await wrapper.find('[data-test="mode-list"]').trigger("click");
    expect(localStorage.getItem(STORAGE_KEYS.PROVIDERS_VIEW_MODE)).toContain("list");
  });
});
