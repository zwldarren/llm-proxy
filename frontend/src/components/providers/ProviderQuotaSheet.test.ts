import { createPinia, setActivePinia } from "pinia";
import { flushPromises, mount } from "@vue/test-utils";
import { defineComponent, h } from "vue";
import { beforeEach, describe, expect, it, vi } from "vitest";
import i18n from "@/i18n";
import { STORAGE_KEYS } from "@/constants/storageKeys";
import { TooltipProvider } from "@/components/ui/tooltip";
import type { ProviderQuotaRead, ProviderRead } from "@/types/schemas";
import ProviderQuotaSheet from "./ProviderQuotaSheet.vue";

const getProviderQuota = vi.fn();
const refreshProviderQuota = vi.fn();

vi.mock("@/services/api/config", () => ({
  configApi: {
    getProviderQuota: (...args: unknown[]) => getProviderQuota(...args),
    refreshProviderQuota: (...args: unknown[]) => refreshProviderQuota(...args),
    getProviderQuotaCompanionStatus: vi
      .fn()
      .mockResolvedValue({ connected: false, has_refresh_token: false }),
  },
}));

vi.mock("vue-sonner", () => ({
  toast: { success: vi.fn(), error: vi.fn(), warning: vi.fn() },
}));

vi.mock("@/components/ui/sheet", () => ({
  Sheet: defineComponent({
    props: ["open"],
    setup(props, { slots }) {
      return () => (props.open ? h("div", { "data-sheet-root": "true" }, slots.default?.()) : null);
    },
  }),
  SheetContent: defineComponent({
    setup(_, { slots, attrs }) {
      return () => h("div", attrs, slots.default?.());
    },
  }),
  SheetHeader: defineComponent({
    props: ["title", "description"],
    setup(props, { slots }) {
      return () => h("div", [h("h2", props.title), h("p", props.description), slots.actions?.()]);
    },
  }),
}));

function quotaFor(name: string, remaining = 80): ProviderQuotaRead {
  return {
    provider_name: name,
    provider_type: "opencode-go",
    supported: true,
    kind: "subscription",
    status: "ok",
    windows: [
      {
        id: "weekly",
        label: "Weekly",
        remaining_percent: remaining,
        used_percent: 100 - remaining,
      },
    ],
    balances: [],
    companion_linked: false,
    fetched_at: "2026-12-30T00:00:00Z",
    cached: false,
    stale: false,
  };
}

describe("ProviderQuotaSheet", () => {
  beforeEach(() => {
    setActivePinia(createPinia());
    localStorage.removeItem(STORAGE_KEYS.QUOTA_DISPLAY_MODE);
    vi.clearAllMocks();
    getProviderQuota.mockImplementation((name: string) =>
      Promise.resolve(quotaFor(name, name === "go-1" ? 70 : 40))
    );
    refreshProviderQuota.mockImplementation((name: string) => Promise.resolve(quotaFor(name, 90)));
  });

  it("switches between quota providers and refreshes all providers", async () => {
    const providers = [
      { id: 1, name: "go-1", type: "opencode-go" },
      { id: 2, name: "go-2", type: "opencode-go" },
    ] as ProviderRead[];

    const wrapper = mount(TooltipProvider, {
      global: { plugins: [i18n], stubs: { teleport: true } },
      slots: {
        default: () =>
          h(ProviderQuotaSheet, {
            open: true,
            providers,
            selectedProviderName: "go-1",
          }),
      },
    });
    await flushPromises();

    expect(wrapper.find('[data-test="quota-provider-switcher"]').exists()).toBe(true);
    expect(wrapper.find('[data-provider-quota="go-1"]').exists()).toBe(true);

    // Clicking the second tab emits update:selectedProviderName.
    const tab2 = wrapper.find('[data-quota-tab="go-2"]');
    await tab2.trigger("click");
    const sheetComp = wrapper.findComponent(ProviderQuotaSheet);
    expect(sheetComp.emitted("update:selectedProviderName")).toEqual([["go-2"]]);

    // Clicking Refresh All force-refreshes every provider.
    await wrapper.find('[data-test="quota-sheet-refresh-all"]').trigger("click");
    await flushPromises();
    expect(refreshProviderQuota).toHaveBeenCalledWith("go-1");
    expect(refreshProviderQuota).toHaveBeenCalledWith("go-2");
  });

  it("switches between remaining and used from the toolbar and persists the choice", async () => {
    const providers = [{ id: 1, name: "go-1", type: "opencode-go" }] as ProviderRead[];
    const wrapper = mount(TooltipProvider, {
      global: { plugins: [i18n], stubs: { teleport: true } },
      slots: {
        default: () =>
          h(ProviderQuotaSheet, {
            open: true,
            providers,
            selectedProviderName: "go-1",
          }),
      },
    });
    await flushPromises();

    const row = wrapper.find('[data-quota-window="weekly"]');
    expect(row.find("[data-quota-percent]").text()).toBe("70%");
    expect(wrapper.find('[data-test="quota-pace-legend"]').text()).toContain(
      i18n.global.t("providers.quotaPaceTickRemaining")
    );

    await wrapper.find('[data-test="quota-mode-used"]').trigger("click");
    await flushPromises();
    expect(wrapper.find('[data-quota-window="weekly"] [data-quota-percent]').text()).toBe("30%");
    expect(wrapper.find('[data-test="quota-pace-legend"]').text()).toContain(
      i18n.global.t("providers.quotaPaceTickUsed")
    );
    expect(localStorage.getItem(STORAGE_KEYS.QUOTA_DISPLAY_MODE)).toBe("used");

    await wrapper.find('[data-test="quota-mode-remaining"]').trigger("click");
    await flushPromises();
    expect(wrapper.find('[data-quota-window="weekly"] [data-quota-percent]').text()).toBe("70%");
    expect(localStorage.getItem(STORAGE_KEYS.QUOTA_DISPLAY_MODE)).toBe("remaining");
  });
});
