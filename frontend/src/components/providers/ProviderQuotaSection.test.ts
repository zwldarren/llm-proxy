import { createPinia, setActivePinia } from "pinia";
import { flushPromises, mount } from "@vue/test-utils";
import { beforeEach, describe, expect, it, vi } from "vitest";
import i18n from "@/i18n";
import type { ProviderQuotaRead, ProviderRead } from "@/types/schemas";
import ProviderQuotaSection from "./ProviderQuotaSection.vue";

const getProviders = vi.fn();
const getProviderTypes = vi.fn();
const getProviderQuota = vi.fn();
const refreshProviderQuota = vi.fn();

vi.mock("@/services/api/config", () => ({
  configApi: {
    getProviders: (...args: unknown[]) => getProviders(...args),
    getProviderTypes: (...args: unknown[]) => getProviderTypes(...args),
    getProviderQuota: (...args: unknown[]) => getProviderQuota(...args),
    refreshProviderQuota: (...args: unknown[]) => refreshProviderQuota(...args),
  },
}));

vi.mock("vue-sonner", () => ({
  toast: { success: vi.fn(), error: vi.fn(), warning: vi.fn() },
}));

vi.mock("vue-router", () => ({
  RouterLink: { props: ["to"], template: "<a><slot /></a>" },
}));

function quotaFor(p: ProviderRead): ProviderQuotaRead {
  return {
    provider_name: p.name,
    provider_type: p.type,
    supported: true,
    kind: "subscription",
    status: "ok",
    windows: [{ id: "weekly", label: "Weekly", used_percent: 10, remaining_percent: 90 }],
    balances: [],
    companion_linked: false,
    fetched_at: "2026-12-30T00:00:00Z",
    cached: false,
    stale: false,
  };
}

function mountSection() {
  return mount(ProviderQuotaSection, {
    global: {
      plugins: [i18n],
      stubs: {
        teleport: true,
        RouterLink: { props: ["to"], template: "<a><slot /></a>" },
      },
    },
  });
}

describe("ProviderQuotaSection", () => {
  beforeEach(() => {
    setActivePinia(createPinia());
    vi.clearAllMocks();
    getProviderTypes.mockResolvedValue([
      { type: "opencode-go", name_en: "OpenCode Go", name_zh: "OpenCode Go", supports_quota: true },
      { type: "deepseek", name_en: "DeepSeek", name_zh: "DeepSeek", supports_quota: true },
      { type: "openai", name_en: "OpenAI", name_zh: "OpenAI", supports_quota: false },
    ]);
    getProviderQuota.mockImplementation((name: string) =>
      Promise.resolve(quotaFor({ id: 1, name, type: "opencode-go" } as ProviderRead))
    );
  });

  it("renders quota cards only for providers with upstream quota feeds", async () => {
    const providers = [
      { id: 1, name: "go-1", type: "opencode-go" },
      { id: 2, name: "oa-1", type: "openai" },
      { id: 3, name: "ds-1", type: "deepseek" },
    ] as ProviderRead[];
    getProviders.mockResolvedValue(providers);

    const wrapper = mountSection();
    await flushPromises();

    expect(wrapper.find('[data-provider-quota="go-1"]').exists()).toBe(true);
    expect(wrapper.find('[data-provider-quota="ds-1"]').exists()).toBe(true);
    expect(wrapper.find('[data-provider-quota="oa-1"]').exists()).toBe(false);
    expect(getProviderQuota).toHaveBeenCalledTimes(2);
    expect(getProviderQuota).toHaveBeenCalledWith("go-1", false);
    expect(getProviderQuota).toHaveBeenCalledWith("ds-1", false);
  });

  it("shows an empty state pointing to Providers when none support quota", async () => {
    getProviders.mockResolvedValue([{ id: 2, name: "oa-1", type: "openai" }] as ProviderRead[]);

    const wrapper = mountSection();
    await flushPromises();

    expect(getProviderQuota).not.toHaveBeenCalled();
    expect(wrapper.find('[data-test="provider-quota-empty"]').exists()).toBe(true);
    expect(wrapper.text()).toContain(i18n.global.t("providers.quotaSectionEmpty"));
  });

  it("hoists one estimate disclaimer with full-opacity muted text into the section", async () => {
    getProviders.mockResolvedValue([
      { id: 1, name: "go-1", type: "opencode-go" },
    ] as ProviderRead[]);

    const wrapper = mountSection();
    await flushPromises();

    const disclaimer = i18n.global.t("providers.quotaEstimateDisclaimer");
    expect(wrapper.text()).toContain(disclaimer);
    expect(wrapper.text().split(disclaimer).length - 1).toBe(1);
    const subtitle = wrapper.find("section p");
    expect(subtitle.classes()).toContain("text-muted-foreground");
    expect(subtitle.classes()).toContain("text-pretty");
  });

  it("refreshes every quota provider on Refresh All", async () => {
    getProviders.mockResolvedValue([
      { id: 1, name: "go-1", type: "opencode-go" },
    ] as ProviderRead[]);
    refreshProviderQuota.mockImplementation((name: string) =>
      Promise.resolve(quotaFor({ id: 1, name, type: "opencode-go" } as ProviderRead))
    );

    const wrapper = mountSection();
    await flushPromises();

    const refreshAllButton = wrapper
      .findAll("button")
      .find((b) => b.text().trim() === i18n.global.t("common.refresh"));
    expect(refreshAllButton).toBeDefined();
    await refreshAllButton!.trigger("click");
    await flushPromises();

    expect(refreshProviderQuota).toHaveBeenCalledWith("go-1");
  });
});
