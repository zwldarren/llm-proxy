import { createPinia, setActivePinia } from "pinia";
import { flushPromises, mount } from "@vue/test-utils";
import { beforeEach, describe, expect, it, vi } from "vitest";
import i18n from "@/i18n";
import type { ProviderQuotaEstimate, ProviderQuotaRead, ProviderRead } from "@/types/schemas";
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

  it("renders estimate windows, allowance, remaining and exhaustion before reset", async () => {
    const future = new Date(Date.now() + 2 * 3600 * 1000).toISOString();
    const laterReset = new Date(Date.now() + 5 * 3600 * 1000).toISOString();
    const estimate: ProviderQuotaEstimate = {
      generated_at: new Date().toISOString(),
      usage_24h: {
        requests: 40,
        input_tokens: 200_000,
        output_tokens: 50_000,
        total_tokens: 250_000,
        equivalent_api_cost_usd: 12.5,
        unpriced_requests: 0,
      },
      usage_7d: {
        requests: 200,
        input_tokens: 1_000_000,
        output_tokens: 300_000,
        total_tokens: 1_300_000,
        equivalent_api_cost_usd: 60,
        unpriced_requests: 0,
      },
      usage_30d: {
        requests: 800,
        input_tokens: 4_000_000,
        output_tokens: 1_200_000,
        total_tokens: 5_200_000,
        equivalent_api_cost_usd: 210,
        unpriced_requests: 0,
      },
      burn_rate_24h_usd_per_day: 12.5,
      burn_rate_7d_usd_per_day: 8.57,
      burn_rate_usd_per_day: 8.57,
      projected_30d_usd: 257.1,
      windows: [
        {
          id: "five_hour",
          label: "5h",
          window_start: new Date(Date.now() - 3600 * 1000).toISOString(),
          resets_at: laterReset,
          usage: {
            requests: 15,
            input_tokens: 80_000,
            output_tokens: 20_000,
            total_tokens: 100_000,
            equivalent_api_cost_usd: 3.2,
            unpriced_requests: 0,
          },
          burn_rate_usd_per_day: 24,
          percent_burn_per_day: 20,
          estimated_limit_usd: 20,
          estimated_remaining_usd: 13.6,
          estimated_exhausted_at: future,
          exhausts_before_reset: true,
          confidence: "medium",
          basis: "blended_mix",
          calibration_pairs: 0,
          models: [],
        },
      ],
      balances: [],
    };
    getProviderQuota.mockResolvedValue(quota({ estimate }));
    const wrapper = mountPanel(provider());
    await flushPromises();

    const section = wrapper.find("[data-quota-estimate]");
    expect(section.exists()).toBe(true);
    expect(section.find('[data-estimate-period="24h"]').text()).toContain("$12.50");
    expect(section.find('[data-estimate-period="7d"]').text()).toContain("$60.00");
    expect(section.find('[data-estimate-period="30d"]').text()).toContain("$210.00");
    expect(section.text()).toContain("$257.10");

    const windowEst = section.find('[data-estimate-window="five_hour"]');
    expect(windowEst.text()).toContain("$13.60");
    expect(windowEst.text()).toContain("$20.00");
    expect(windowEst.text()).toContain("$3.20");
    expect(windowEst.text()).toContain(i18n.global.t("providers.quotaEstimateConfidenceMedium"));
    expect(windowEst.text()).toContain("before reset");
  });

  it("shows pricing unavailable and unpriced request notes, and after-reset timing", async () => {
    const futureExhaust = new Date(Date.now() + 20 * 86400 * 1000).toISOString();
    const soonReset = new Date(Date.now() + 2 * 3600 * 1000).toISOString();
    getProviderQuota.mockResolvedValue(
      quota({
        estimate: {
          generated_at: new Date().toISOString(),
          usage_24h: {
            requests: 10,
            input_tokens: 50_000,
            output_tokens: 10_000,
            total_tokens: 60_000,
            equivalent_api_cost_usd: null,
            unpriced_requests: 10,
          },
          usage_7d: {
            requests: 10,
            input_tokens: 50_000,
            output_tokens: 10_000,
            total_tokens: 60_000,
            equivalent_api_cost_usd: null,
            unpriced_requests: 10,
          },
          usage_30d: {
            requests: 10,
            input_tokens: 50_000,
            output_tokens: 10_000,
            total_tokens: 60_000,
            equivalent_api_cost_usd: null,
            unpriced_requests: 10,
          },
          burn_rate_24h_usd_per_day: null,
          burn_rate_7d_usd_per_day: null,
          burn_rate_usd_per_day: null,
          projected_30d_usd: null,
          windows: [
            {
              id: "weekly",
              label: "Weekly",
              window_start: null,
              resets_at: soonReset,
              usage: {
                requests: 10,
                input_tokens: 50_000,
                output_tokens: 10_000,
                total_tokens: 60_000,
                equivalent_api_cost_usd: 1.25,
                unpriced_requests: 4,
              },
              burn_rate_usd_per_day: 0.1,
              percent_burn_per_day: null,
              estimated_limit_usd: null,
              estimated_remaining_usd: null,
              estimated_exhausted_at: futureExhaust,
              exhausts_before_reset: false,
              confidence: "low",
              basis: "blended_mix",
              calibration_pairs: 0,
              models: [],
            },
          ],
          balances: [],
        },
      })
    );
    const wrapper = mountPanel(provider());
    await flushPromises();

    const text = wrapper.text();
    expect(text).toContain(i18n.global.t("providers.quotaEstimatePricingUnavailableShort"));
    expect(text).toContain("10");
    const windowEst = wrapper.find('[data-estimate-window="weekly"]');
    expect(windowEst.text()).toContain("$1.25");
    expect(windowEst.text()).toContain("4");
    expect(windowEst.text()).not.toContain(
      i18n.global.t("providers.quotaEstimateNotEnoughDataHint")
    );
  });

  it("shows not-enough-data state when no window allowance can be inferred", async () => {
    const baseUsage = {
      requests: 0,
      input_tokens: 0,
      output_tokens: 0,
      total_tokens: 0,
      equivalent_api_cost_usd: 0,
      unpriced_requests: 0,
    };
    getProviderQuota.mockResolvedValue(
      quota({
        estimate: {
          generated_at: new Date().toISOString(),
          usage_24h: baseUsage,
          usage_7d: baseUsage,
          usage_30d: baseUsage,
          burn_rate_24h_usd_per_day: null,
          burn_rate_7d_usd_per_day: null,
          burn_rate_usd_per_day: null,
          projected_30d_usd: null,
          windows: [
            {
              id: "five_hour",
              label: "5h",
              window_start: null,
              resets_at: null,
              usage: baseUsage,
              burn_rate_usd_per_day: null,
              percent_burn_per_day: null,
              estimated_limit_usd: null,
              estimated_remaining_usd: null,
              estimated_exhausted_at: null,
              exhausts_before_reset: null,
              confidence: "low",
              basis: "blended_mix",
              calibration_pairs: 0,
              models: [],
            },
          ],
          balances: [],
        },
      })
    );
    const wrapper = mountPanel(provider());
    await flushPromises();
    const windowEst = wrapper.find('[data-estimate-window="five_hour"]');
    expect(windowEst.text()).toContain(i18n.global.t("providers.quotaEstimateNotEnoughData"));
    expect(windowEst.text()).toContain(i18n.global.t("providers.quotaEstimateNotEnoughDataHint"));
  });

  it("still renders recorded estimate on OpenAI web_only explanation state", async () => {
    const baseUsage = {
      requests: 6,
      input_tokens: 30_000,
      output_tokens: 5_000,
      total_tokens: 35_000,
      equivalent_api_cost_usd: 2.4,
      unpriced_requests: 0,
    };
    getProviderQuota.mockResolvedValue(
      quota({
        provider_name: "oai",
        provider_type: "openai-chatgpt",
        supported: false,
        kind: "none",
        status: "web_only",
        code: "companion_required",
        windows: [],
        balances: [],
        estimate: {
          generated_at: new Date().toISOString(),
          usage_24h: baseUsage,
          usage_7d: { ...baseUsage, equivalent_api_cost_usd: 14 },
          usage_30d: { ...baseUsage, equivalent_api_cost_usd: 40 },
          burn_rate_24h_usd_per_day: 2.4,
          burn_rate_7d_usd_per_day: 2,
          burn_rate_usd_per_day: 2,
          projected_30d_usd: 60,
          windows: [],
          balances: [],
        },
      })
    );
    const wrapper = mountPanel(provider({ name: "oai", type: "openai-chatgpt" }));
    await flushPromises();

    expect(wrapper.text()).toContain(i18n.global.t("providers.quotaExplainWebOnlyTitle"));
    const section = wrapper.find("[data-quota-estimate]");
    expect(section.exists()).toBe(true);
    expect(section.find('[data-estimate-period="24h"]').text()).toContain("$2.40");
    expect(section.text()).toContain("$60.00");
  });

  it("projects USD balance exhaustion inline and skips non-USD balances", async () => {
    getProviderQuota.mockResolvedValue(
      quota({
        kind: "balance",
        windows: [],
        balances: [
          { id: "balance", label: "Balance", amount: 25, currency: "USD" },
          { id: "balance_cny", label: "Balance CNY", amount: 100, currency: "CNY" },
        ],
        estimate: {
          generated_at: new Date().toISOString(),
          usage_24h: {
            requests: 10,
            input_tokens: 1000,
            output_tokens: 1000,
            total_tokens: 2000,
            equivalent_api_cost_usd: 5,
            unpriced_requests: 0,
          },
          usage_7d: {
            requests: 10,
            input_tokens: 1000,
            output_tokens: 1000,
            total_tokens: 2000,
            equivalent_api_cost_usd: 35,
            unpriced_requests: 0,
          },
          usage_30d: {
            requests: 10,
            input_tokens: 1000,
            output_tokens: 1000,
            total_tokens: 2000,
            equivalent_api_cost_usd: 100,
            unpriced_requests: 0,
          },
          burn_rate_24h_usd_per_day: 5,
          burn_rate_7d_usd_per_day: 5,
          burn_rate_usd_per_day: 5,
          projected_30d_usd: 150,
          windows: [],
          balances: [
            {
              id: "balance",
              label: "Balance",
              amount: 25,
              currency: "USD",
              resets_at: null,
              burn_rate_usd_per_day: 5,
              estimated_exhausted_at: new Date(Date.now() + 5 * 86400 * 1000).toISOString(),
              exhausts_before_reset: null,
            },
            {
              id: "balance_cny",
              label: "Balance CNY",
              amount: 100,
              currency: "CNY",
              resets_at: null,
              burn_rate_usd_per_day: null,
              estimated_exhausted_at: null,
              exhausts_before_reset: null,
            },
          ],
        },
      })
    );
    const wrapper = mountPanel(provider());
    await flushPromises();

    expect(wrapper.find('[data-balance-estimate="balance"]').exists()).toBe(true);
    expect(wrapper.find('[data-balance-estimate="balance_cny"]').exists()).toBe(false);
  });

  it("renders model-calibrated per-model equivalents and blended prior wording", async () => {
    const future = new Date(Date.now() + 3 * 3600 * 1000).toISOString();
    const reset = new Date(Date.now() + 5 * 3600 * 1000).toISOString();
    const baseUsage = {
      requests: 30,
      input_tokens: 100_000,
      output_tokens: 20_000,
      total_tokens: 120_000,
      equivalent_api_cost_usd: 15,
      unpriced_requests: 0,
    };
    getProviderQuota.mockResolvedValue(
      quota({
        estimate: {
          generated_at: new Date().toISOString(),
          usage_24h: baseUsage,
          usage_7d: baseUsage,
          usage_30d: baseUsage,
          burn_rate_24h_usd_per_day: 10,
          burn_rate_7d_usd_per_day: 10,
          burn_rate_usd_per_day: 10,
          projected_30d_usd: 300,
          windows: [
            {
              id: "five_hour",
              label: "5h",
              window_start: new Date(Date.now() - 3600 * 1000).toISOString(),
              resets_at: reset,
              usage: baseUsage,
              burn_rate_usd_per_day: 12,
              percent_burn_per_day: 8.5,
              estimated_limit_usd: 1200,
              estimated_remaining_usd: 900,
              estimated_exhausted_at: future,
              exhausts_before_reset: true,
              confidence: "high",
              basis: "model_calibrated",
              calibration_pairs: 14,
              models: [
                {
                  model: "model-a",
                  usage_cost_usd: 10,
                  usage_requests: 20,
                  usage_total_tokens: 80000,
                  quota_percent_per_usd: 0.1,
                  estimated_limit_usd: 1000,
                  estimated_remaining_usd: 750,
                  calibrated: true,
                  confidence: "high",
                },
                {
                  model: "model-b",
                  usage_cost_usd: 5,
                  usage_requests: 10,
                  usage_total_tokens: 40000,
                  quota_percent_per_usd: 0.067,
                  estimated_limit_usd: 1500,
                  estimated_remaining_usd: 1125,
                  calibrated: true,
                  confidence: "medium",
                },
                {
                  model: null,
                  usage_cost_usd: null,
                  usage_requests: 2,
                  usage_total_tokens: 500,
                  quota_percent_per_usd: null,
                  estimated_limit_usd: null,
                  estimated_remaining_usd: null,
                  calibrated: false,
                  confidence: "low",
                },
              ],
            },
            {
              id: "weekly",
              label: "Weekly",
              window_start: null,
              resets_at: reset,
              usage: baseUsage,
              burn_rate_usd_per_day: 10,
              percent_burn_per_day: null,
              estimated_limit_usd: 1100,
              estimated_remaining_usd: 880,
              estimated_exhausted_at: null,
              exhausts_before_reset: null,
              confidence: "low",
              basis: "blended_mix",
              calibration_pairs: 0,
              models: [],
            },
          ],
          balances: [],
        },
      })
    );
    const wrapper = mountPanel(provider());
    await flushPromises();

    const section = wrapper.find("[data-quota-estimate]");
    const fiveHour = section.find('[data-estimate-window="five_hour"]');
    expect(fiveHour.text()).toContain(i18n.global.t("providers.quotaEstimateBasisModelCalibrated"));
    expect(fiveHour.text()).toContain("14");
    expect(fiveHour.text()).toContain(i18n.global.t("providers.quotaEstimateConfidenceHigh"));
    expect(fiveHour.text()).toContain(i18n.global.t("providers.quotaEstimateRemainingLabel"));
    expect(fiveHour.text()).toContain("8.5%/day");
    expect(fiveHour.text()).toContain("model-a");
    expect(fiveHour.text()).toContain("model-b");
    expect(fiveHour.text()).toContain("$1,000.00");
    expect(fiveHour.text()).toContain("$1,500.00");
    expect(fiveHour.text()).toContain(i18n.global.t("providers.quotaEstimateUnattributedModel"));

    const weekly = section.find('[data-estimate-window="weekly"]');
    expect(weekly.text()).toContain(i18n.global.t("providers.quotaEstimateBasisBlendedMix"));
    expect(weekly.find("table").exists()).toBe(false);
  });
});
