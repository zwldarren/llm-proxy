import { createPinia, setActivePinia } from "pinia";
import { flushPromises, mount } from "@vue/test-utils";
import { beforeEach, describe, expect, it, vi } from "vitest";
import i18n from "@/i18n";
import type { ProviderQuotaRead, ProviderRead } from "@/types/schemas";
import ProviderQuotaSummaryStrip from "./ProviderQuotaSummaryStrip.vue";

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

function quotaFor(overrides: Partial<ProviderQuotaRead> = {}): ProviderQuotaRead {
  return {
    provider_name: "go-1",
    provider_type: "opencode-go",
    supported: true,
    kind: "subscription",
    status: "ok",
    windows: [{ id: "weekly", label: "Weekly", used_percent: 10, remaining_percent: 90 }],
    balances: [],
    companion_linked: false,
    fetched_at: "2026-12-30T00:00:00Z",
    cached: false,
    stale: false,
    ...overrides,
  };
}

function mountStrip() {
  return mount(ProviderQuotaSummaryStrip, {
    global: {
      plugins: [i18n],
      stubs: {
        RouterLink: { props: ["to"], template: '<a :href="to.hash || to.path"><slot /></a>' },
      },
    },
  });
}

describe("ProviderQuotaSummaryStrip", () => {
  beforeEach(() => {
    i18n.global.mergeLocaleMessage("en", {
      providers: { quotaStripDetails: "Details →" },
    });
    setActivePinia(createPinia());
    vi.clearAllMocks();
    getProviderTypes.mockResolvedValue([
      { type: "opencode-go", name_en: "OpenCode Go", name_zh: "OpenCode Go", supports_quota: true },
      { type: "deepseek", name_en: "DeepSeek", name_zh: "DeepSeek", supports_quota: true },
      { type: "openai", name_en: "OpenAI", name_zh: "OpenAI", supports_quota: false },
    ]);
  });

  it("renders nothing when no provider supports quota", async () => {
    getProviders.mockResolvedValue([{ id: 1, name: "oa", type: "openai" }] as ProviderRead[]);
    const wrapper = mountStrip();
    await flushPromises();

    expect(wrapper.find('[data-test="provider-quota-summary-strip"]').exists()).toBe(false);
    expect(getProviderQuota).not.toHaveBeenCalled();
  });

  it("renders compact chips for supported providers using cached quota loads only", async () => {
    getProviders.mockResolvedValue([
      { id: 1, name: "go-1", type: "opencode-go" },
      { id: 2, name: "ds-1", type: "deepseek" },
      { id: 3, name: "oa-1", type: "openai" },
    ] as ProviderRead[]);
    getProviderQuota.mockImplementation((name: string) =>
      Promise.resolve(
        name === "ds-1"
          ? quotaFor({
              provider_name: name,
              kind: "balance",
              windows: [],
              balances: [{ id: "balance", label: "Balance", amount: 12.5, currency: "USD" }],
            })
          : quotaFor({
              provider_name: name,
              windows: [
                { id: "five_hour", label: "5h", remaining_percent: 72, used_percent: 28 },
                { id: "weekly", label: "Weekly", remaining_percent: 35, used_percent: 65 },
              ],
            })
      )
    );

    const wrapper = mountStrip();
    await flushPromises();

    expect(getProviderQuota).toHaveBeenCalledTimes(2);
    expect(getProviderQuota).toHaveBeenCalledWith("go-1", false);
    expect(refreshProviderQuota).not.toHaveBeenCalled();

    const goChip = wrapper.find('[data-quota-chip="go-1"]');
    expect(goChip.text()).toContain("go-1");
    expect(goChip.text()).toContain("7d");
    expect(goChip.text()).toContain("35%");
    expect(goChip.find('[data-chip-state="percent"]').classes()).toContain("text-foreground");
    expect(goChip.attributes("href")).toContain("#plans-quota");
    expect(goChip.classes()).toContain("max-sm:min-h-11");

    const dsChip = wrapper.find('[data-quota-chip="ds-1"]');
    expect(dsChip.find('[data-chip-state="balance"]').text()).toContain("$12.50");

    expect(wrapper.find('[data-quota-chip="oa-1"]').exists()).toBe(false);
    expect(wrapper.find('[data-test="strip-details-link"]').exists()).toBe(true);
  });

  it("uses shared quotaRemainingTone thresholds and surfaces stale + unavailable without raw errors", async () => {
    getProviders.mockResolvedValue([
      { id: 1, name: "warn", type: "opencode-go" },
      { id: 2, name: "crit", type: "opencode-go" },
      { id: 3, name: "stale-ok", type: "opencode-go" },
      { id: 4, name: "bad", type: "openrouter" },
    ] as ProviderRead[]);
    getProviderQuota.mockImplementation((name: string) =>
      Promise.resolve(
        name === "warn"
          ? quotaFor({ windows: [{ id: "weekly", label: "Weekly", remaining_percent: 8 }] })
          : name === "crit"
            ? quotaFor({ windows: [{ id: "weekly", label: "Weekly", remaining_percent: 0 }] })
            : name === "stale-ok"
              ? quotaFor({
                  stale: true,
                  windows: [{ id: "five_hour", label: "5h", remaining_percent: 45 }],
                })
              : quotaFor({
                  provider_name: name,
                  status: "error",
                  available: false,
                  message: "Upstream rejected the API key (401)",
                  windows: [],
                })
      )
    );
    const wrapper = mountStrip();
    await flushPromises();

    expect(
      wrapper.find('[data-quota-chip="warn"] [data-chip-state="percent"]').classes()
    ).toContain("text-status-warning");
    expect(
      wrapper.find('[data-quota-chip="crit"] [data-chip-state="percent"]').classes()
    ).toContain("text-status-error");
    expect(wrapper.find('[data-quota-chip="stale-ok"] [data-chip-stale]').exists()).toBe(true);
    expect(wrapper.find('[data-quota-chip="stale-ok"]').text()).toContain("5h");
    const bad = wrapper.find('[data-quota-chip="bad"]');
    expect(bad.find('[data-chip-state="unavailable"]').text()).toBe(
      i18n.global.t("providers.quotaStateUnavailable")
    );
    expect(bad.text()).not.toContain("401");
    expect(wrapper.text()).not.toContain("401");
  });

  it("force-refreshes quota when the strip refresh button is clicked", async () => {
    getProviders.mockResolvedValue([
      { id: 1, name: "go-1", type: "opencode-go" },
    ] as ProviderRead[]);
    getProviderQuota.mockResolvedValue(quotaFor());
    refreshProviderQuota.mockResolvedValue(quotaFor());

    const wrapper = mountStrip();
    await flushPromises();

    await wrapper.find('[data-test="strip-refresh"]').trigger("click");
    await flushPromises();

    expect(refreshProviderQuota).toHaveBeenCalledWith("go-1");
  });
});
