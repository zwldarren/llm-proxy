import { createPinia, setActivePinia } from "pinia";
import { flushPromises, mount } from "@vue/test-utils";
import { beforeEach, describe, expect, it, vi } from "vitest";
import i18n from "@/i18n";
import type { ProviderQuotaRead, ProviderRead } from "@/types/schemas";
import ProviderQuotaSummaryCell from "./ProviderQuotaSummaryCell.vue";

const getProviderQuota = vi.fn();

vi.mock("@/services/api/config", () => ({
  configApi: {
    getProviderQuota: (...args: unknown[]) => getProviderQuota(...args),
    refreshProviderQuota: vi.fn(),
  },
}));

vi.mock("@/components/providers/ProviderQuotaPanel.vue", () => ({
  default: { template: "<div />" },
}));

function provider(type = "opencode-go"): ProviderRead {
  return { id: 1, name: "p1", type } as ProviderRead;
}

function baseQuota(overrides: Partial<ProviderQuotaRead> = {}): ProviderQuotaRead {
  return {
    provider_name: "p1",
    provider_type: "opencode-go",
    supported: true,
    kind: "subscription",
    status: "ok",
    windows: [{ id: "five_hour", label: "5h", used_percent: 20, remaining_percent: 80 }],
    balances: [],
    companion_linked: false,
    fetched_at: "2026-12-30T00:00:00Z",
    cached: false,
    stale: false,
    ...overrides,
  };
}

describe("ProviderQuotaSummaryCell", () => {
  beforeEach(() => {
    setActivePinia(createPinia());
    vi.clearAllMocks();
  });

  it("renders explicit window line first and estimate burn hint after it", async () => {
    getProviderQuota.mockResolvedValue(
      baseQuota({
        estimate: {
          generated_at: "2026-12-30T00:00:00Z",
          usage_24h: {
            requests: 5,
            input_tokens: 1000,
            output_tokens: 500,
            total_tokens: 1500,
            equivalent_api_cost_usd: 2,
            unpriced_requests: 0,
          },
          usage_7d: {
            requests: 5,
            input_tokens: 1000,
            output_tokens: 500,
            total_tokens: 1500,
            equivalent_api_cost_usd: 7,
            unpriced_requests: 0,
          },
          usage_30d: {
            requests: 5,
            input_tokens: 1000,
            output_tokens: 500,
            total_tokens: 1500,
            equivalent_api_cost_usd: 20,
            unpriced_requests: 0,
          },
          burn_rate_24h_usd_per_day: 2,
          burn_rate_7d_usd_per_day: 1,
          burn_rate_usd_per_day: 1,
          projected_30d_usd: 30,
          windows: [
            {
              id: "five_hour",
              label: "5h",
              window_start: "2026-12-29T19:00:00Z",
              resets_at: null,
              usage: {
                requests: 5,
                input_tokens: 1000,
                output_tokens: 500,
                total_tokens: 1500,
                equivalent_api_cost_usd: 2,
                unpriced_requests: 0,
              },
              burn_rate_usd_per_day: 2,
              percent_burn_per_day: 10,
              estimated_limit_usd: 100,
              estimated_remaining_usd: 50,
              estimated_exhausted_at: null,
              exhausts_before_reset: null,
              confidence: "medium",
              basis: "model_calibrated",
              calibration_pairs: 4,
              models: [],
            },
          ],
          balances: [],
        },
      })
    );
    const wrapper = mount(ProviderQuotaSummaryCell, {
      props: { provider: provider() },
      global: { plugins: [i18n] },
    });
    await flushPromises();

    expect(wrapper.text()).toContain("80%");
    expect(wrapper.text()).toContain(
      i18n.global.t("providers.quotaEstimateCompactRemaining", { amount: "$50.00" })
    );
  });
});
