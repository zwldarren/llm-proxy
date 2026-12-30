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

vi.mock("@/services/api/config", () => ({
  configApi: {
    getProviders: (...args: unknown[]) => getProviders(...args),
    getProviderTypes: (...args: unknown[]) => getProviderTypes(...args),
    getModels: vi.fn().mockResolvedValue([]),
    listProviderQuota: vi.fn().mockResolvedValue([]),
  },
  circuitBreakerApi: {
    listStates: vi.fn().mockResolvedValue({ circuits: [] }),
  },
}));

vi.mock("vue-sonner", () => ({
  toast: { success: vi.fn(), error: vi.fn(), warning: vi.fn() },
}));

const viewState = reactive<{ hash: string; query?: Record<string, string> }>({
  hash: "",
  query: undefined,
});

vi.mock("vue-router", () => ({
  RouterLink: { props: ["to"], template: "<a><slot /></a>" },
  useRoute: () => viewState,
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
vi.mock("@/components/providers/ProviderQuotaSection.vue", () => ({
  __esModule: true,
  default: defineComponent({
    inheritAttrs: false,
    setup(_, { attrs }) {
      return () =>
        h(
          "section",
          { id: "plans-quota", ...attrs, "data-test": "provider-quota-section-stub" },
          "Quota section"
        );
    },
  }),
}));

function provider(id: number, name: string): ProviderRead {
  return {
    id,
    name,
    type: "openai",
    base_url: "https://api.example.com",
    models: [],
  } as unknown as ProviderRead;
}

function mountView(attach = false) {
  return mount(ProvidersView, {
    attachTo: attach ? document.body : undefined,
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
          props: ["provider"],
          template: '<div class="provider-list-item-stub">{{ provider.name }}</div>',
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
    viewState.query = undefined;
    getProviderTypes.mockResolvedValue([
      { type: "openai", name_en: "OpenAI", name_zh: "OpenAI", supports_quota: false },
    ]);
    getProviders.mockResolvedValue([provider(1, "oa-1"), provider(2, "oa-2")]);
  });

  it("renders ProviderQuotaSection and defaults to the table view inside the scroll container", async () => {
    const wrapper = mountView();
    await flushPromises();

    const section = wrapper.find('[data-test="provider-quota-section-stub"]');
    expect(section.exists()).toBe(true);
    expect(section.attributes("id")).toBe("plans-quota");
    expect(wrapper.find("table").exists()).toBe(true);
    expect(wrapper.text()).toContain("oa-1");

    await wrapper.find('[data-test="mode-list"]').trigger("click");
    await flushPromises();
    expect(wrapper.find("table").exists()).toBe(false);
    expect(wrapper.findAll(".provider-list-item-stub")).toHaveLength(2);

    await wrapper.find('[data-test="mode-table"]').trigger("click");
    await flushPromises();
    expect(wrapper.find("table").exists()).toBe(true);
  });

  it("renders ProviderQuotaSection even when no providers are configured", async () => {
    getProviders.mockResolvedValue([]);
    const wrapper = mountView();
    await flushPromises();

    expect(wrapper.find('[data-test="provider-quota-section-stub"]').exists()).toBe(true);
  });

  it("scrolls to #plans-quota when loaded with that route hash", async () => {
    const wrapper = mountView(true);
    await flushPromises();
    const el = document.getElementById("plans-quota")!;
    const proto = Object.getPrototypeOf(el);
    const original = proto.scrollIntoView;
    const spy = vi.fn();
    proto.scrollIntoView = spy;
    try {
      viewState.hash = "#plans-quota";
      await flushPromises();
      expect(spy).toHaveBeenCalledWith({ block: "start" });
      wrapper.unmount();
    } finally {
      proto.scrollIntoView = original;
    }
  });

  it("scrolls to a provider card when the quota query arrives after providers load", async () => {
    viewState.query = { quota: "oa-2" };
    viewState.hash = "#plans-quota";
    const spy = vi
      .spyOn(HTMLElement.prototype, "scrollIntoView")
      .mockImplementation(() => undefined);
    try {
      const wrapper = mountView(true);
      await flushPromises();
      expect(spy).toHaveBeenCalledWith({ block: "start" });
      wrapper.unmount();
    } finally {
      spy.mockRestore();
    }
  });

  it("persists view mode via storage key", async () => {
    const wrapper = mountView();
    await flushPromises();
    await wrapper.find('[data-test="mode-list"]').trigger("click");
    expect(localStorage.getItem(STORAGE_KEYS.PROVIDERS_VIEW_MODE)).toContain("list");
  });
});
