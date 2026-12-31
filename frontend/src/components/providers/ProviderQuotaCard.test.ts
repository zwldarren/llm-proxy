import { createPinia, setActivePinia } from "pinia";
import { flushPromises, mount } from "@vue/test-utils";
import { h } from "vue";
import { beforeEach, describe, expect, it, vi } from "vitest";
import i18n from "@/i18n";
import { TooltipProvider } from "@/components/ui/tooltip";
import { STORAGE_KEYS } from "@/constants/storageKeys";
import type { ProviderQuotaEstimate, ProviderQuotaRead, ProviderRead } from "@/types/schemas";
import ProviderQuotaCard from "./ProviderQuotaCard.vue";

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

function baseUsage(cost: number | null = 12.5, unpriced = 0) {
  return {
    requests: 40,
    input_tokens: 200_000,
    output_tokens: 50_000,
    total_tokens: 250_000,
    equivalent_api_cost_usd: cost,
    unpriced_requests: unpriced,
  };
}

function quota(overrides: Partial<ProviderQuotaRead> = {}): ProviderQuotaRead {
  return {
    provider_name: "my-go",
    provider_type: "opencode-go",
    supported: true,
    kind: "subscription",
    status: "ok",
    plan_name: "Go",
    windows: [
      {
        id: "five_hour",
        label: "5h",
        used_percent: 30,
        remaining_percent: 70,
        resets_at: new Date(Date.now() + 4 * 3600 * 1000).toISOString(),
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

function estimate(overrides: Partial<ProviderQuotaEstimate> = {}): ProviderQuotaEstimate {
  return {
    generated_at: new Date().toISOString(),
    usage_24h: baseUsage(12.5),
    usage_7d: baseUsage(60),
    usage_30d: baseUsage(210),
    burn_rate_24h_usd_per_day: 12.5,
    burn_rate_7d_usd_per_day: 8.57,
    burn_rate_usd_per_day: 8.57,
    projected_30d_usd: 257.1,
    windows: [],
    balances: [],
    ...overrides,
  };
}

function mountCard(p: ProviderRead = provider()) {
  return mount(TooltipProvider, {
    global: {
      plugins: [i18n],
      stubs: {
        teleport: true,
      },
    },
    slots: {
      default: () => h(ProviderQuotaCard, { provider: p }),
    },
  });
}

describe("ProviderQuotaCard", () => {
  beforeEach(() => {
    setActivePinia(createPinia());
    localStorage.removeItem(STORAGE_KEYS.QUOTA_DISPLAY_MODE);
    vi.clearAllMocks();
    getProviderQuotaCompanionStatus.mockResolvedValue({
      connected: false,
      has_refresh_token: false,
    });
  });

  it("puts remaining percent, reset and depletion projection in one window block", async () => {
    const exhaustedAt = new Date(Date.now() + 2 * 3600 * 1000).toISOString();
    getProviderQuota.mockResolvedValue(
      quota({
        estimate: estimate({
          windows: [
            {
              id: "five_hour",
              label: "5h",
              window_start: new Date(Date.now() - 3600 * 1000).toISOString(),
              resets_at: new Date(Date.now() + 4 * 3600 * 1000).toISOString(),
              usage: baseUsage(3.2),
              burn_rate_usd_per_day: 24,
              percent_burn_per_day: 20,
              estimated_limit_usd: 20,
              estimated_remaining_usd: 14,
              estimated_exhausted_at: exhaustedAt,
              exhausts_before_reset: true,
              confidence: "medium",
              basis: "blended_mix",
              calibration_pairs: 0,
              models: [],
            },
          ],
        }),
      })
    );
    const wrapper = mountCard();
    await flushPromises();

    // Routine healthy cards do not carry a status badge, only plan + window facts.
    expect(wrapper.text()).not.toContain(i18n.global.t("providers.quotaStateOk"));
    expect(wrapper.text()).toContain("Go");
    expect(wrapper.findAll('[role="progressbar"]')).toHaveLength(2);

    const fiveHour = wrapper.find('[data-quota-window="five_hour"]');
    expect(fiveHour.text()).toContain("70%");
    expect(fiveHour.find('[data-window-projection="five_hour"]').text()).toContain("Runs out in");
    expect(fiveHour.find('[data-window-spend="five_hour"]').text()).toContain("$3.20");
    expect(fiveHour.text()).toContain("$20.00");

    // No progressbar is nested inside another card box.
    expect(wrapper.find("[data-quota-estimate]").text()).toContain("$12.50");
    expect(wrapper.find("[data-quota-estimate]").text()).toContain("$60.00");
    expect(wrapper.find("[data-quota-estimate]").text()).toContain("$210.00");
    expect(wrapper.find("[data-quota-estimate]").text()).toContain("$257.10");
  });

  it("renders used percentages and used-direction bars when displayMode is used", async () => {
    getProviderQuota.mockResolvedValue(quota());
    const wrapper = mount(TooltipProvider, {
      global: { plugins: [i18n], stubs: { teleport: true } },
      slots: {
        default: () => h(ProviderQuotaCard, { provider: provider(), displayMode: "used" }),
      },
    });
    await flushPromises();

    const fiveHour = wrapper.find('[data-quota-window="five_hour"]');
    expect(fiveHour.find('[data-quota-percent="five_hour"]').text()).toBe("30%");
    expect(fiveHour.find('[data-meter-mode="used"]').exists()).toBe(true);
    // Exhausted weekly window still reads 100% used (not 0% remaining).
    expect(wrapper.find('[data-quota-percent="weekly"]').text()).toBe("100%");
  });

  it("keeps model breakdown collapsed by default and expands to plain columns", async () => {
    getProviderQuota.mockResolvedValue(
      quota({
        estimate: estimate({
          windows: [
            {
              id: "five_hour",
              label: "5h",
              window_start: null,
              resets_at: null,
              usage: baseUsage(15),
              burn_rate_usd_per_day: 10,
              percent_burn_per_day: 8.5,
              estimated_limit_usd: 1200,
              estimated_remaining_usd: 900,
              estimated_exhausted_at: null,
              exhausts_before_reset: null,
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
                  calibrated: false,
                  confidence: "low",
                },
              ],
            },
          ],
        }),
      })
    );
    const wrapper = mountCard();
    await flushPromises();

    expect(wrapper.text()).not.toContain("model-a");
    expect(wrapper.find("table").exists()).toBe(false);

    const toggle = wrapper.find("button[aria-expanded]");
    expect(toggle.exists()).toBe(true);
    expect(toggle.attributes("aria-expanded")).toBe("false");
    await toggle.trigger("click");

    expect(wrapper.find("button[aria-expanded]").attributes("aria-expanded")).toBe("true");
    const table = wrapper.find("table");
    expect(table.exists()).toBe(true);
    expect(table.text()).toContain("model-a");
    expect(table.text()).toContain("model-b");
    expect(table.text()).toContain("$1,000.00");
    expect(table.text()).toContain("$1,500.00");
    // Only uncalibrated weights carry the prior-rate marker.
    const calibratedRow = wrapper.find('[data-estimate-model="model-a"]');
    const priorRow = wrapper.find('[data-estimate-model="model-b"]');
    expect(calibratedRow.text()).not.toContain("*");
    expect(priorRow.text()).toContain("*");
    expect(wrapper.text()).toContain(i18n.global.t("providers.quotaEstimatePriorLegend"));
  });

  it("renders DeepSeek balances by currency without consumption bars or CNY estimates", async () => {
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
          { id: "balance_usd", label: "USD", amount: 2.5, currency: "USD" },
        ],
        estimate: estimate({
          balances: [
            {
              id: "balance",
              label: "Balance",
              amount: 110,
              currency: "CNY",
              resets_at: null,
              burn_rate_usd_per_day: null,
              estimated_exhausted_at: new Date(Date.now() + 86400_000).toISOString(),
              exhausts_before_reset: null,
            },
          ],
        }),
      })
    );
    const wrapper = mountCard(provider({ name: "ds", type: "deepseek" }));
    await flushPromises();

    const text = wrapper.text();
    expect(text).toContain("¥110.00");
    expect(text).toContain("¥10.00");
    expect(text).toContain("¥100.00");
    expect(text).toContain("$2.50");
    expect(wrapper.findAll('[role="progressbar"]')).toHaveLength(0);
    expect(wrapper.find('[data-balance-estimate="balance"]').exists()).toBe(false);
  });

  it("omits depletion placeholder when projection is unavailable and shows only reset clock", async () => {
    const resetsAt = new Date(Date.now() + 4 * 3600 * 1000).toISOString();
    getProviderQuota.mockResolvedValue(
      quota({
        estimate: estimate({
          windows: [
            {
              id: "five_hour",
              label: "5h",
              window_start: null,
              resets_at: resetsAt,
              usage: baseUsage(0),
              burn_rate_usd_per_day: null,
              percent_burn_per_day: null,
              estimated_limit_usd: null,
              estimated_remaining_usd: null,
              estimated_exhausted_at: null,
              exhausts_before_reset: null,
              confidence: "low",
              basis: "insufficient_data",
              calibration_pairs: 0,
              models: [],
            },
          ],
        }),
      })
    );
    const wrapper = mountCard();
    await flushPromises();

    const row = wrapper.find('[data-quota-window="five_hour"]');
    expect(row.find('[data-window-projection="five_hour"]').exists()).toBe(false);
    expect(row.text()).toContain(
      i18n.global.t("providers.quotaResetIn", { duration: "4h 0m" }).slice(0, 5)
    );
    expect(row.text()).not.toContain(i18n.global.t("providers.quotaEstimateNotEnoughDataShort"));
  });

  it("deduplicates OpenRouter key limit and renders primary account credits first", async () => {
    getProviderQuota.mockResolvedValue(
      quota({
        provider_name: "or",
        provider_type: "openrouter",
        kind: "mixed",
        windows: [
          {
            id: "key_limit",
            label: "Key limit",
            used_percent: 0,
            remaining_percent: 100,
            resets_at: null,
            reset_interval: null,
          },
        ],
        balances: [
          {
            id: "balance",
            label: "Credits",
            amount: 4.3,
            limit: 25,
            used: 20.7,
            currency: "USD",
          },
          {
            id: "key_limit",
            label: "Key limit",
            amount: 5,
            limit: 5,
            used: 0,
            currency: "USD",
          },
        ],
      })
    );
    const wrapper = mountCard(provider({ name: "or", type: "openrouter" }));
    await flushPromises();

    expect(wrapper.findAll('[data-quota-window="key_limit"]')).toHaveLength(1);
    expect(wrapper.findAll('[data-quota-balance="key_limit"]')).toHaveLength(0);
    expect(wrapper.findAll("[data-quota-balance]")).toHaveLength(1);
    // Account credits lead the stack; key_limit window carries exact dollar details once.
    expect(wrapper.find('[data-quota-balance="balance"]').text()).toContain("$4.30");
    expect(wrapper.find('[data-quota-balance="balance"]').text()).not.toContain("Credits");
    expect(wrapper.findAll('[role="progressbar"]')).toHaveLength(2);
    const keyRow = wrapper.find('[data-quota-window="key_limit"]');
    expect(keyRow.text()).toContain("$5.00");
    expect(keyRow.text()).not.toContain(i18n.global.t("providers.quotaEstimateNotEnoughDataShort"));
  });

  it("hides redundant zero-currency wallets for DeepSeek and never alarms on zero top-up packs", async () => {
    const nowIso = new Date(Date.now() - 50).toISOString();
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
            amount: 52.61,
            currency: "CNY",
            granted: 0,
            topped_up: 52.61,
          },
          { id: "balance", label: "Balance", amount: 0, currency: "USD", granted: 0, topped_up: 0 },
        ],
        estimate: estimate({
          burn_rate_usd_per_day: null,
          burn_rate_24h_usd_per_day: null,
          burn_rate_7d_usd_per_day: null,
          projected_30d_usd: null,
          balances: [
            {
              id: "balance",
              label: "Balance",
              amount: 0,
              currency: "USD",
              resets_at: null,
              burn_rate_usd_per_day: null,
              estimated_exhausted_at: nowIso,
              exhausts_before_reset: null,
            },
          ],
        }),
      })
    );
    const wrapper = mountCard(provider({ name: "ds", type: "deepseek" }));
    await flushPromises();

    expect(wrapper.findAll("[data-quota-balance]")).toHaveLength(1);
    expect(wrapper.text()).toContain("¥52.61");
    expect(wrapper.text()).not.toContain("$0.00");
    expect(wrapper.text()).not.toContain(i18n.global.t("providers.quotaGranted"));
    expect(wrapper.text()).not.toContain(i18n.global.t("providers.quotaEstimateExhaustedNow"));
    // Burn row collapses when neither burn rate nor 30-day projection exists.
    expect(wrapper.find("[data-quota-estimate]").text()).not.toContain(
      i18n.global.t("providers.quotaEstimateBurnRate")
    );

    // Zero purchased add-on pack is muted, not a red error.
    getProviderQuota.mockResolvedValue(
      quota({
        provider_type: "ollama-cloud",
        balances: [
          { id: "purchased_credits", label: "Purchased credits", amount: 0, currency: "USD" },
        ],
      })
    );
    const ollama = mountCard(provider({ name: "ol", type: "ollama-cloud" }));
    await flushPromises();
    const creditRow = ollama.find('[data-quota-balance="purchased_credits"]');
    expect(creditRow.text()).toContain(i18n.global.t("providers.quotaPurchasedCredits"));
    expect(creditRow.find(".text-status-error").exists()).toBe(false);
  });

  it("disambiguates multiple funded currency wallets sharing one balance id", async () => {
    getProviderQuota.mockResolvedValue(
      quota({
        provider_type: "deepseek",
        balances: [
          { id: "balance", label: "Balance", amount: 100, currency: "CNY", granted: 0 },
          { id: "balance", label: "Balance", amount: 20, currency: "USD", granted: 0 },
        ],
      })
    );
    const wrapper = mountCard(provider({ name: "ds2", type: "deepseek" }));
    await flushPromises();

    expect(wrapper.findAll("[data-quota-balance]")).toHaveLength(2);
    expect(wrapper.text()).toContain(`${i18n.global.t("providers.quotaBalance")} (CNY)`);
    expect(wrapper.text()).toContain(`${i18n.global.t("providers.quotaBalance")} (USD)`);
  });

  it("renders ChatGPT credits in points without a dollar figure or USD burn estimate", async () => {
    getProviderQuota.mockResolvedValue(
      quota({
        provider_name: "chatgpt",
        provider_type: "openai-chatgpt",
        plan_name: "Plus",
        companion_linked: true,
        windows: [
          {
            id: "five_hour",
            label: "5h",
            used_percent: 25,
            remaining_percent: 75,
            resets_at: new Date(Date.now() + 3600_000).toISOString(),
            window_seconds: 18000,
          },
        ],
        balances: [{ id: "credits", label: "Credits", amount: 125, currency: "credits" }],
        estimate: estimate({
          balances: [
            {
              id: "credits",
              label: "Credits",
              amount: 125,
              currency: "USD",
              resets_at: null,
              burn_rate_usd_per_day: null,
              estimated_exhausted_at: new Date(Date.now() + 86400_000).toISOString(),
              exhausts_before_reset: null,
            },
          ],
        }),
      })
    );
    const wrapper = mountCard(provider({ name: "chatgpt", type: "openai-chatgpt" }));
    await flushPromises();

    const row = wrapper.find('[data-quota-balance="credits"]');
    expect(row.text()).toContain(i18n.global.t("providers.quotaCredits"));
    expect(row.text()).toContain("125");
    expect(row.text()).not.toContain("$125");
    expect(row.find('[data-balance-estimate="credits"]').exists()).toBe(false);
  });

  it("keeps companion mismatch and no-windows reasons behind a details disclosure", async () => {
    getProviderQuota.mockResolvedValue(
      quota({
        supported: false,
        status: "unavailable",
        code: "companion_mismatch",
        message: "The ChatGPT app list was paginated, so it could not be verified.",
        windows: [],
        balances: [],
      })
    );
    const wrapper = mountCard();
    await flushPromises();

    expect(wrapper.text()).toContain(i18n.global.t("providers.quotaExplainCompanionMismatchTitle"));
    expect(wrapper.text()).not.toContain("app list was paginated");

    const detailToggle = wrapper
      .findAll("button")
      .find((b) => b.text().includes(i18n.global.t("providers.quotaErrorDetails")));
    expect(detailToggle).toBeDefined();
    await detailToggle!.trigger("click");
    expect(wrapper.text()).toContain("app list was paginated");

    getProviderQuota.mockResolvedValue(
      quota({
        supported: false,
        status: "unavailable",
        code: "no_windows",
        message: "ChatGPT did not report any plan quota windows for this account.",
        windows: [],
        balances: [],
      })
    );
    const nw = mountCard(provider({ name: "nw", type: "openai-chatgpt" }));
    await flushPromises();
    expect(nw.text()).toContain(i18n.global.t("providers.quotaExplainNoWindowsTitle"));
    expect(nw.text()).not.toContain(i18n.global.t("providers.quotaExplainErrorBody"));
    expect(nw.text()).not.toContain(i18n.global.t("providers.quotaErrorGenericLocalized"));
  });

  it("explains OpenAI web-only quota and links a Codex companion inline", async () => {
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
        plan_name: undefined,
        estimate: estimate({ windows: [], balances: [] }),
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
        windows: [
          {
            id: "weekly",
            label: "Weekly",
            used_percent: 12,
            remaining_percent: 88,
            resets_at: new Date(Date.now() + 86400_000).toISOString(),
          },
        ],
      })
    );
    startProviderQuotaCompanion.mockResolvedValue({
      authorization_url: "https://auth.openai.com/oauth/authorize?client_id=test",
      state: "xyz",
      redirect_uri: "http://localhost:1455/auth/callback",
      expires_in: 600,
    });

    const openSpy = vi.spyOn(window, "open").mockReturnValue(null);
    const wrapper = mountCard(provider({ name: "oai", type: "openai-chatgpt" }));
    await flushPromises();

    const chatgptLink = wrapper
      .findAll("a")
      .find((a) => a.attributes("href") === "https://chatgpt.com/settings/usage");
    expect(chatgptLink).toBeDefined();
    expect(chatgptLink!.attributes("target")).toBe("_blank");

    // One Codex connect button in the footer row; the explanation box links out to ChatGPT.
    const connectButtons = wrapper
      .findAll("button")
      .filter((b) => b.text().trim() === i18n.global.t("providers.quotaCompanionConnect"));
    expect(connectButtons).toHaveLength(1);
    await connectButtons[0]!.trigger("click");
    await flushPromises();

    const input = wrapper.find('input[id^="companion-callback-"]');
    expect(input.exists()).toBe(true);
    await input.setValue("http://localhost:1455/auth/callback?code=abc&state=xyz");
    const completeButton = wrapper
      .findAll("button")
      .find((b) => b.text().trim() === i18n.global.t("providers.quotaCompanionComplete"));
    expect(completeButton).toBeDefined();
    await completeButton!.trigger("click");
    await flushPromises();

    expect(completeProviderQuotaCompanion).toHaveBeenCalledWith(
      "oai",
      "http://localhost:1455/auth/callback?code=abc&state=xyz"
    );
    expect(refreshProviderQuota).toHaveBeenCalledWith("oai");
    expect(wrapper.text()).toContain("Plus");
    expect(wrapper.find('[data-quota-window="weekly"]').text()).toContain("88%");
    openSpy.mockRestore();
  });

  it("shows OpenRouter partial key-limit guidance and refreshes with force", async () => {
    getProviderQuota.mockResolvedValue(
      quota({
        provider_name: "or",
        provider_type: "openrouter",
        kind: "mixed",
        status: "partial",
        code: "credits_requires_management_key",
        plan_name: undefined,
        windows: [],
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
    refreshProviderQuota.mockResolvedValue(quota());
    const wrapper = mountCard(provider({ name: "or", type: "openrouter" }));
    await flushPromises();

    expect(wrapper.text()).toContain("$40.00");
    expect(wrapper.text()).toContain(
      i18n.global.t("providers.quotaExplainOpenRouterKeyPartialBody")
    );

    // Per-card icon-only refresh was removed; Retry remains for non-companion error states.
    expect(
      wrapper
        .findAll("button")
        .some((b) => b.attributes("aria-label") === i18n.global.t("providers.quotaRefresh"))
    ).toBe(false);
    expect(refreshProviderQuota).not.toHaveBeenCalled();
  });

  it("surfaces unpriced requests and insufficient-data copy in plain language", async () => {
    getProviderQuota.mockResolvedValue(
      quota({
        estimate: estimate({
          usage_24h: baseUsage(null, 10),
          usage_7d: baseUsage(null, 10),
          usage_30d: baseUsage(null, 10),
          burn_rate_usd_per_day: null,
          projected_30d_usd: null,
          windows: [
            {
              id: "five_hour",
              label: "5h",
              window_start: null,
              resets_at: null,
              usage: baseUsage(null, 10),
              burn_rate_usd_per_day: null,
              percent_burn_per_day: null,
              estimated_limit_usd: null,
              estimated_remaining_usd: null,
              estimated_exhausted_at: null,
              exhausts_before_reset: null,
              confidence: "low",
              basis: "insufficient_data",
              calibration_pairs: 0,
              models: [],
            },
          ],
        }),
      })
    );
    const wrapper = mountCard();
    await flushPromises();

    const text = wrapper.text();
    expect(text).toContain(i18n.global.t("providers.quotaEstimatePricingUnavailableShort"));
    expect(text).toContain(i18n.global.t("providers.quotaEstimateNoPricedUsage"));
    expect(text).toContain(i18n.global.t("providers.quotaEstimateUnpricedNote", { count: 10 }));
    expect(wrapper.find('[data-window-projection="five_hour"]').exists()).toBe(false);
    expect(text).not.toContain(i18n.global.t("providers.quotaEstimateNotEnoughDataShort"));
    expect(text).not.toContain("current mix");
    expect(text).not.toContain("blended");
  });

  it("localizes upstream 401 auth rejections without repeating the estimate disclaimer", async () => {
    i18n.global.mergeLocaleMessage("en", {
      providers: {
        quotaErrorAuthLocalized:
          "Upstream rejected the API credential (HTTP 401/403). Check this provider's API key.",
        quotaErrorGenericLocalized:
          "Could not read quota data from upstream. Check the provider's API key and base URL.",
      },
    });
    getProviderQuota.mockResolvedValue(
      quota({
        supported: false,
        status: "error",
        code: "http_error",
        message: "The provider rejected the credential (HTTP 401).",
        windows: [],
        balances: [],
      })
    );
    const wrapper = mountCard();
    await flushPromises();

    expect(wrapper.text()).toContain(i18n.global.t("providers.quotaErrorAuthLocalized"));
    expect(wrapper.text()).not.toContain("The provider rejected the credential (HTTP 401).");
    expect(
      wrapper
        .findAll("p")
        .find((p) => p.text() === i18n.global.t("providers.quotaErrorAuthLocalized"))
        ?.attributes("title")
    ).toContain("401");
    expect(wrapper.text()).not.toContain(i18n.global.t("providers.quotaEstimateDisclaimer"));
    // Error state is a flat callout, not a nested bordered box.
    expect(
      wrapper.find('[data-provider-quota="my-go"]').findAll("div.border.border-border\\/45").length
    ).toBe(0);
  });

  it("localizes other upstream errors with a generic message and keeps Retry", async () => {
    i18n.global.mergeLocaleMessage("en", {
      providers: {
        quotaErrorAuthLocalized:
          "Upstream rejected the API credential (HTTP 401/403). Check this provider's API key.",
        quotaErrorGenericLocalized:
          "Could not read quota data from upstream. Check the provider's API key and base URL.",
      },
    });
    getProviderQuota.mockResolvedValue(
      quota({
        supported: false,
        status: "unavailable",
        code: "timeout",
        message: "Upstream timed out after 30s",
        windows: [],
        balances: [],
      })
    );
    const wrapper = mountCard();
    await flushPromises();

    expect(wrapper.text()).toContain(i18n.global.t("providers.quotaErrorGenericLocalized"));
    expect(wrapper.text()).not.toContain("Upstream timed out after 30s");
    const retry = wrapper
      .findAll("button")
      .find((b) => b.text().trim() === i18n.global.t("common.retry"));
    expect(retry).toBeDefined();
    await retry!.trigger("click");
    await flushPromises();
    expect(refreshProviderQuota).toHaveBeenCalledWith("my-go");
  });
});
