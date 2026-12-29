import { createPinia, setActivePinia } from "pinia";
import { flushPromises, mount } from "@vue/test-utils";
import { beforeEach, describe, expect, it, vi } from "vitest";
import i18n from "@/i18n";
import type { ProviderQuotaRead, ProviderRead } from "@/types/schemas";
import ProviderQuotaPanel from "./ProviderQuotaPanel.vue";

const getProviderQuota = vi.fn();
const refreshProviderQuota = vi.fn();
const getProviderQuotaCompanionStatus = vi.fn();
const startProviderQuotaCompanion = vi.fn();
const completeProviderQuotaCompanion = vi.fn();
const disconnectProviderQuotaCompanion = vi.fn();

vi.mock("@/services/api/config", () => ({
  configApi: {
    getProviderQuota: (...args: unknown[]) => getProviderQuota(...args),
    refreshProviderQuota: (...args: unknown[]) => refreshProviderQuota(...args),
    getProviderQuotaCompanionStatus: (...args: unknown[]) =>
      getProviderQuotaCompanionStatus(...args),
    startProviderQuotaCompanion: (...args: unknown[]) => startProviderQuotaCompanion(...args),
    completeProviderQuotaCompanion: (...args: unknown[]) => completeProviderQuotaCompanion(...args),
    disconnectProviderQuotaCompanion: (...args: unknown[]) =>
      disconnectProviderQuotaCompanion(...args),
  },
}));

vi.mock("vue-sonner", () => ({
  toast: { success: vi.fn(), error: vi.fn(), warning: vi.fn() },
}));

function provider(overrides: Partial<ProviderRead> = {}): ProviderRead {
  return {
    id: 1,
    name: "my-go",
    type: "opencode-go",
    ...overrides,
  } as ProviderRead;
}

function quota(overrides: Partial<ProviderQuotaRead> = {}): ProviderQuotaRead {
  return {
    provider_name: "my-go",
    provider_type: "opencode-go",
    supported: true,
    kind: "subscription",
    status: "ok",
    windows: [
      {
        id: "five_hour",
        label: "5h",
        used_percent: 30,
        remaining_percent: 70,
        resets_at: "2026-12-30T05:00:00Z",
        window_seconds: 18000,
        status: "ok",
      },
      {
        id: "weekly",
        label: "Weekly",
        used_percent: 100,
        remaining_percent: 0,
        status: "rate-limited",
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

function mountPanel(p: ProviderRead) {
  return mount(ProviderQuotaPanel, {
    props: { provider: p },
    global: {
      plugins: [i18n],
      stubs: {
        teleport: true,
      },
    },
  });
}

describe("ProviderQuotaPanel", () => {
  beforeEach(() => {
    setActivePinia(createPinia());
    vi.clearAllMocks();
    getProviderQuotaCompanionStatus.mockResolvedValue({
      connected: false,
      has_refresh_token: false,
    });
  });

  it("renders subscription windows with remaining percent, limit flags and reset bars", async () => {
    getProviderQuota.mockResolvedValue(quota());
    const wrapper = mountPanel(provider());
    await flushPromises();

    expect(getProviderQuota).toHaveBeenCalledWith("my-go", false);
    expect(wrapper.find('[data-quota-window="five_hour"]').text()).toContain("70%");
    expect(wrapper.find('[data-quota-window="weekly"]').text()).toContain("0%");
    expect(wrapper.findAll('[role="progressbar"]')).toHaveLength(2);
    expect(wrapper.text()).toContain(i18n.global.t("providers.quotaRateLimited"));
  });

  it("renders DeepSeek balances by currency with granted and top-up breakdown", async () => {
    getProviderQuota.mockResolvedValue(
      quota({
        provider_type: "deepseek",
        kind: "balance",
        available: true,
        windows: [],
        balances: [
          {
            id: "balance",
            label: "Balance",
            amount: 110,
            currency: "CNY",
            granted: 10,
            topped_up: 100,
          },
          { id: "balance", label: "Balance", amount: 2.5, currency: "USD" },
        ],
      })
    );
    const wrapper = mountPanel(provider({ name: "ds", type: "deepseek" }));
    await flushPromises();

    const text = wrapper.text();
    expect(text).toContain("¥110.00");
    expect(text).toContain("¥10.00");
    expect(text).toContain("¥100.00");
    expect(text).toContain("$2.50");
    expect(wrapper.findAll('[role="progressbar"]')).toHaveLength(0);
  });

  it("explains why OpenAI OAuth has no direct quota and links to ChatGPT settings", async () => {
    getProviderQuota.mockResolvedValue(
      quota({
        provider_name: "oai",
        provider_type: "openai-chatgpt",
        supported: false,
        kind: "none",
        status: "web_only",
        code: "companion_required",
        management_url: "https://chatgpt.com/settings/usage",
        windows: [],
        balances: [],
      })
    );
    const wrapper = mountPanel(provider({ name: "oai", type: "openai-chatgpt" }));
    await flushPromises();

    expect(wrapper.text()).toContain(i18n.global.t("providers.quotaExplainWebOnlyTitle"));
    const link = wrapper
      .findAll("a")
      .find((a) => a.attributes("href") === "https://chatgpt.com/settings/usage");
    expect(link).toBeDefined();
    expect(link!.attributes("target")).toBe("_blank");
  });

  it("links a Codex companion by pasting the redirect URL and refreshes quota", async () => {
    getProviderQuota.mockResolvedValue(
      quota({
        provider_name: "oai",
        provider_type: "openai-chatgpt",
        supported: false,
        status: "web_only",
        code: "companion_required",
        windows: [],
      })
    );
    completeProviderQuotaCompanion.mockResolvedValue({
      connected: true,
      account_email: "same@example.com",
      has_refresh_token: true,
    });
    refreshProviderQuota.mockResolvedValue(
      quota({
        provider_name: "oai",
        provider_type: "openai-chatgpt",
        companion_linked: true,
        plan_name: "Plus",
        windows: [{ id: "weekly", label: "Weekly", used_percent: 12, remaining_percent: 88 }],
      })
    );

    startProviderQuotaCompanion.mockResolvedValue({
      authorization_url: "https://auth.openai.com/oauth/authorize?client_id=test",
      state: "xyz",
      redirect_uri: "http://localhost:1455/auth/callback",
      expires_in: 600,
    });

    const wrapper = mountPanel(provider({ name: "oai", type: "openai-chatgpt" }));
    await flushPromises();

    const connectButton = wrapper
      .findAll("button")
      .find(
        (b) =>
          b.text().trim() === i18n.global.t("providers.quotaCompanionConnect") &&
          !b.attributes("variant")
      );
    expect(connectButton).toBeDefined();
    await connectButton!.trigger("click");
    await flushPromises();

    const input = wrapper.find('input[id^="companion-callback-"]');
    expect(input.exists()).toBe(true);
    await input.setValue("http://localhost:1455/auth/callback?code=abc&state=xyz");
    const buttons = wrapper.findAll("button");
    const linkButton = buttons.find(
      (b) => b.text().trim() === i18n.global.t("providers.quotaCompanionComplete")
    );
    expect(linkButton).toBeDefined();
    await linkButton!.trigger("click");
    await flushPromises();

    expect(completeProviderQuotaCompanion).toHaveBeenCalledWith(
      "oai",
      "http://localhost:1455/auth/callback?code=abc&state=xyz"
    );
    expect(refreshProviderQuota).toHaveBeenCalledWith("oai");
    expect(wrapper.text()).toContain("Plus");
    expect(wrapper.text()).toContain("88%");
  });

  it("shows OpenRouter partial key-limit guidance when account credits need a management key", async () => {
    getProviderQuota.mockResolvedValue(
      quota({
        provider_name: "or",
        provider_type: "openrouter",
        kind: "mixed",
        status: "partial",
        code: "credits_requires_management_key",
        windows: [
          {
            id: "key_limit",
            label: "Key limit",
            used_percent: 20,
            remaining_percent: 80,
            reset_interval: "weekly",
          },
        ],
        balances: [
          {
            id: "key_limit",
            label: "Key limit",
            amount: 40,
            limit: 50,
            currency: "USD",
            reset_interval: "weekly",
          },
        ],
      })
    );
    const wrapper = mountPanel(provider({ name: "or", type: "openrouter" }));
    await flushPromises();

    expect(wrapper.text()).toContain("$40.00");
    expect(wrapper.text()).toContain("80%");
    expect(wrapper.text()).toContain(
      i18n.global.t("providers.quotaExplainOpenRouterKeyPartialBody")
    );
  });

  it("refreshes bypassing cache when the refresh button is clicked", async () => {
    getProviderQuota.mockResolvedValue(quota());
    refreshProviderQuota.mockResolvedValue(quota({ stale: false }));
    const wrapper = mountPanel(provider());
    await flushPromises();

    await wrapper
      .findAll("button")
      .find((b) => b.attributes("aria-label") === i18n.global.t("providers.quotaRefresh"))!
      .trigger("click");
    await flushPromises();

    expect(refreshProviderQuota).toHaveBeenCalledWith("my-go");
  });
});
