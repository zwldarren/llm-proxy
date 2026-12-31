import { createPinia, setActivePinia } from "pinia";
import { mount } from "@vue/test-utils";
import { beforeEach, describe, expect, it } from "vitest";
import i18n from "@/i18n";
import { STORAGE_KEYS } from "@/constants/storageKeys";
import { useProviderQuotaStore } from "@/stores/providerQuota";
import type { ProviderQuotaRead, ProviderRead } from "@/types/schemas";
import ProviderQuotaCell from "./ProviderQuotaCell.vue";

function makeProvider(overrides: Partial<ProviderRead> = {}): ProviderRead {
  return {
    id: 1,
    name: "go-1",
    type: "opencode-go",
    ...overrides,
  } as ProviderRead;
}

function makeQuota(overrides: Partial<ProviderQuotaRead> = {}): ProviderQuotaRead {
  return {
    provider_name: "go-1",
    provider_type: "opencode-go",
    supported: true,
    kind: "subscription",
    status: "ok",
    windows: [
      {
        id: "five_hour",
        label: "5h",
        remaining_percent: 70,
        used_percent: 30,
        resets_at: new Date(Date.now() + 4 * 3600_000).toISOString(),
      },
      {
        id: "weekly",
        label: "Weekly",
        remaining_percent: 90,
        used_percent: 10,
      },
    ],
    balances: [],
    companion_linked: false,
    fetched_at: "2026-12-30T00:00:00Z",
    cached: false,
    stale: false,
    ...overrides,
  };
}

describe("ProviderQuotaCell", () => {
  beforeEach(() => {
    setActivePinia(createPinia());
    localStorage.removeItem(STORAGE_KEYS.QUOTA_DISPLAY_MODE);
  });

  it("renders a quiet em-dash when quota is not supported", () => {
    const wrapper = mount(ProviderQuotaCell, {
      props: { provider: makeProvider({ type: "openai" }), quotaSupported: false },
      global: { plugins: [i18n] },
    });
    expect(wrapper.find('[data-quota-cell-state="unsupported"]').text()).toBe("—");
  });

  it("renders the most constrained window with progress bar, +N indicator, and emits open", async () => {
    const store = useProviderQuotaStore();
    store.quotaByProvider["go-1"] = makeQuota();

    const wrapper = mount(ProviderQuotaCell, {
      props: { provider: makeProvider(), quotaSupported: true },
      global: { plugins: [i18n] },
    });

    const btn = wrapper.find('[data-quota-cell="go-1"]');
    expect(btn.exists()).toBe(true);
    expect(btn.attributes("data-quota-cell-state")).toBe("window");
    expect(btn.text()).toContain("70%");
    expect(btn.text()).toContain("5h");
    expect(btn.text()).toContain("+1");
    expect(wrapper.find('[role="progressbar"]').exists()).toBe(true);

    await btn.trigger("click");
    expect(wrapper.emitted("open")).toHaveLength(1);
  });

  it("renders balance-only providers with currency formatting and bounded meters when limited", () => {
    const store = useProviderQuotaStore();
    store.quotaByProvider["or-1"] = makeQuota({
      provider_name: "or-1",
      provider_type: "openrouter",
      kind: "balance",
      windows: [],
      balances: [
        { id: "balance", label: "Balance", amount: 4.3, limit: 25, used: 20.7, currency: "USD" },
      ],
    });

    const wrapper = mount(ProviderQuotaCell, {
      props: { provider: makeProvider({ name: "or-1", type: "openrouter" }), quotaSupported: true },
      global: { plugins: [i18n] },
    });

    const btn = wrapper.find('[data-quota-cell="or-1"]');
    expect(btn.attributes("data-quota-cell-state")).toBe("balance");
    expect(btn.text()).toContain("$4.30");
    expect(btn.text()).toContain("$25.00");
    expect(wrapper.find('[role="progressbar"]').exists()).toBe(true);
  });

  it("renders Link Codex prompt for web_only companion_required providers", () => {
    const store = useProviderQuotaStore();
    store.quotaByProvider["oai"] = makeQuota({
      provider_name: "oai",
      provider_type: "openai-chatgpt",
      supported: false,
      kind: "none",
      status: "web_only",
      code: "companion_required",
      windows: [],
      balances: [],
    });

    const wrapper = mount(ProviderQuotaCell, {
      props: {
        provider: makeProvider({ name: "oai", type: "openai-chatgpt" }),
        quotaSupported: true,
      },
      global: { plugins: [i18n] },
    });

    const btn = wrapper.find('[data-quota-cell="oai"]');
    expect(btn.attributes("data-quota-cell-state")).toBe("action");
    expect(btn.text()).toContain(i18n.global.t("providers.quotaLinkCodexShort"));
  });

  it("supports compact list-item pill mode", async () => {
    const store = useProviderQuotaStore();
    store.quotaByProvider["go-1"] = makeQuota();

    const wrapper = mount(ProviderQuotaCell, {
      props: { provider: makeProvider(), quotaSupported: true, compact: true },
      global: { plugins: [i18n] },
    });

    const btn = wrapper.find('[data-quota-cell="go-1"]');
    expect(btn.text()).toContain("5h");
    expect(btn.text()).toContain("70%");
    await btn.trigger("click");
    expect(wrapper.emitted("open")).toHaveLength(1);
  });

  it("switches label, percent, and bar direction when display mode changes", async () => {
    const store = useProviderQuotaStore();
    store.quotaByProvider["go-1"] = makeQuota();

    const wrapper = mount(ProviderQuotaCell, {
      props: { provider: makeProvider(), quotaSupported: true },
      global: { plugins: [i18n] },
    });
    const btn = wrapper.find('[data-quota-cell="go-1"]');
    expect(btn.text()).toContain("70%");
    expect(btn.text()).toContain(i18n.global.t("providers.quotaLeftTag"));

    store.setDisplayMode("used");
    await wrapper.vm.$nextTick();
    expect(btn.text()).toContain("30%");
    expect(btn.text()).not.toContain("70%");
    expect(btn.text()).toContain(i18n.global.t("providers.quotaUsedTag"));
    expect(btn.find('[data-meter-mode="used"]').exists()).toBe(true);
    expect(localStorage.getItem(STORAGE_KEYS.QUOTA_DISPLAY_MODE)).toBe("used");
  });
});
