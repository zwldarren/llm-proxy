import { flushPromises, mount } from "@vue/test-utils";
import { beforeEach, describe, expect, it, vi } from "vitest";
import i18n from "@/i18n";
import ModelsSyncDialog from "./ModelsSyncDialog.vue";

const pricingPreview = vi.fn();
const metadataPreview = vi.fn();
const applyPricing = vi.fn();
const applyMetadata = vi.fn();

vi.mock("@/services/api/config", () => ({
  pricingApi: {
    fetchPreview: () => pricingPreview(),
    applyPricing: (payload: unknown) => applyPricing(payload),
  },
  metadataApi: {
    fetchPreview: () => metadataPreview(),
    applyMetadata: (payload: unknown) => applyMetadata(payload),
  },
}));

vi.mock("vue-sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));

/** One new mapping with two sources and one whose stored rate overwrites. */
const PRICING_PREVIEW = {
  success: true,
  dry_run: true,
  total_models: 2,
  total_provider_mappings: 2,
  updated_count: 2,
  skipped_count: 0,
  unchanged_count: 0,
  results: [
    {
      mapping_id: 1,
      model_name: "gpt-4o-mini",
      provider_model_name: "gpt-4o-mini",
      provider: "openai",
      updated: false,
      message: "",
      selected_source: "openai",
      new_input_cost: 0.15,
      new_output_cost: 0.6,
      available_sources: [
        {
          source: "openai",
          input_cost_per_1m: 0.15,
          output_cost_per_1m: 0.6,
          tiers: [],
          service_tier_pricing: {},
        },
        {
          source: "aihubmix",
          input_cost_per_1m: 0.2,
          output_cost_per_1m: 0.8,
          tiers: [],
          service_tier_pricing: {},
        },
      ],
    },
    {
      mapping_id: 2,
      model_name: "deepseek-chat",
      provider_model_name: "deepseek-chat",
      provider: "deepseek",
      old_input_cost: 0.27,
      old_output_cost: 1.1,
      new_input_cost: 0.28,
      new_output_cost: 1.12,
      updated: false,
      message: "",
      selected_source: "deepseek",
      available_sources: [
        {
          source: "deepseek",
          input_cost_per_1m: 0.28,
          output_cost_per_1m: 1.12,
          tiers: [],
          service_tier_pricing: {},
        },
      ],
    },
  ],
};

const emptyMeta = (over: Record<string, unknown>) => ({
  source: "",
  supports_images: null,
  supports_audio_input: null,
  supports_video_input: null,
  attachment: null,
  reasoning: null,
  tool_call: null,
  structured_output: null,
  temperature: null,
  open_weights: null,
  status: null,
  family: null,
  knowledge: null,
  release_date: null,
  context_length: null,
  max_output_tokens: null,
  ...over,
});

const METADATA_PREVIEW = {
  success: true,
  total_models: 2,
  changed_count: 2,
  unchanged_count: 0,
  nodata_count: 0,
  results: [
    {
      model_name: "gpt-4o-mini",
      old: emptyMeta({ source: "", family: "gpt" }),
      available_sources: [
        emptyMeta({
          source: "openai",
          family: "gpt",
          max_output_tokens: 16384,
          tool_call: true,
        }),
        emptyMeta({
          source: "aihubmix",
          family: "gpt",
          max_output_tokens: 8192,
          tool_call: true,
        }),
      ],
      selected_source: "openai",
      message: "",
    },
    {
      model_name: "deepseek-chat",
      old: emptyMeta({ source: "", reasoning: false }),
      available_sources: [
        emptyMeta({ source: "deepseek", reasoning: true, max_output_tokens: 8192 }),
      ],
      selected_source: "deepseek",
      message: "",
    },
  ],
};

const stubs = {
  Dialog: { template: "<div><slot /></div>" },
  DialogContent: { template: "<div><slot /></div>" },
  DialogHeader: { template: '<div><slot /><slot name="actions" /></div>' },
  DialogTitle: { template: "<h2><slot /></h2>" },
  DialogDescription: { template: "<p><slot /></p>" },
};

async function mountDialog() {
  const wrapper = mount(ModelsSyncDialog, {
    props: { open: true },
    global: { plugins: [i18n], stubs },
  });
  await flushPromises();
  return wrapper;
}

type Wrapper = Awaited<ReturnType<typeof mountDialog>>;

function buttonByText(wrapper: Wrapper, text: string) {
  const button = wrapper.findAll("button").find((b) => b.text().includes(text));
  if (!button) throw new Error(`button not found: ${text}`);
  return button;
}

beforeEach(() => {
  vi.clearAllMocks();
  pricingPreview.mockResolvedValue(PRICING_PREVIEW);
  metadataPreview.mockResolvedValue(METADATA_PREVIEW);
  applyPricing.mockResolvedValue({ success: true, applied_count: 1, failed_count: 0, results: [] });
  applyMetadata.mockResolvedValue({
    success: true,
    applied_count: 1,
    failed_count: 0,
    results: [],
  });
});

describe("ModelsSyncDialog", () => {
  it("shows price and capability diffs in one table without section tabs", async () => {
    const wrapper = await mountDialog();

    expect(pricingPreview).toHaveBeenCalledOnce();
    expect(metadataPreview).toHaveBeenCalledOnce();
    expect(wrapper.findAll('[role="tab"]')).toHaveLength(0);

    const bodyRows = wrapper.findAll("tbody tr");
    expect(bodyRows).toHaveLength(2);
    // The first row carries both its price diff and its capability diff together.
    expect(bodyRows[0]!.text()).toContain("0.15");
    expect(bodyRows[0]!.text()).toContain("16,384");
    expect(bodyRows[0]!.text()).toContain("openai");

    // Row 1 is a pure fill (preselected); row 2 overwrites price (left unchecked).
    expect(wrapper.text()).toContain("1 mapping repriced · 1 model updated");
    expect(wrapper.text()).toContain("1 row with overwrites left unchecked");
    expect(buttonByText(wrapper, "Apply 2 updates").exists()).toBe(true);
  });

  it("applies pricing and capabilities in a single click, without a confirm step", async () => {
    const wrapper = await mountDialog();

    await buttonByText(wrapper, "Apply 2 updates").trigger("click");
    await flushPromises();

    expect(applyPricing).toHaveBeenCalledOnce();
    expect(applyPricing.mock.calls[0]![0]).toEqual({
      updates: [{ mapping_id: 1, input_cost_per_1m: 0.15, output_cost_per_1m: 0.6 }],
    });
    expect(applyMetadata).toHaveBeenCalledOnce();
    expect(applyMetadata.mock.calls[0]![0]).toEqual({
      updates: [{ model_name: "gpt-4o-mini", max_output_tokens: 16384, tool_call: true }],
    });
    expect(wrapper.findAll("button").some((b) => b.text().includes("Confirm"))).toBe(false);
    expect(wrapper.emitted("applied")).toBeTruthy();
    expect(wrapper.emitted("update:open")?.at(-1)?.[0]).toBe(false);
  });

  it("refetches both previews from the header action", async () => {
    const wrapper = await mountDialog();

    await buttonByText(wrapper, "Refetch").trigger("click");
    await flushPromises();

    expect(pricingPreview).toHaveBeenCalledTimes(2);
    expect(metadataPreview).toHaveBeenCalledTimes(2);
  });

  it("still syncs pricing when the capability preview fails to load", async () => {
    metadataPreview.mockRejectedValue(new Error("upstream 503"));
    const wrapper = await mountDialog();

    expect(wrapper.text()).toContain("Capabilities failed to load and is not included");
    expect(buttonByText(wrapper, "Apply 1 update").exists()).toBe(true);

    await buttonByText(wrapper, "Apply 1 update").trigger("click");
    await flushPromises();

    expect(applyPricing).toHaveBeenCalledOnce();
    expect(applyMetadata).not.toHaveBeenCalled();
    expect(wrapper.emitted("update:open")?.at(-1)?.[0]).toBe(false);
  });

  it("keeps the dialog open and reports the failure when one write fails", async () => {
    applyMetadata.mockRejectedValue(new Error("boom"));
    const wrapper = await mountDialog();

    await buttonByText(wrapper, "Apply 2 updates").trigger("click");
    await flushPromises();

    expect(applyPricing).toHaveBeenCalledOnce();
    expect(applyMetadata).toHaveBeenCalledOnce();
    expect(wrapper.emitted("update:open")).toBeFalsy();
    // Pricing already landed, so the parent model list refreshes.
    expect(wrapper.emitted("applied")).toBeTruthy();
    expect(wrapper.find('[role="alert"]').text()).toContain("1 metadata updates failed");
  });
});
