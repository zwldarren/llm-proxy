// frontend/src/composables/useModelForm.test.ts
import { describe, expect, it } from "vitest";
import { nextTick } from "vue";
import { emptyModelForm, useModelForm } from "./useModelForm";
import type { ModelProviderMapping, ModelRead } from "@/types/schemas";

function savedProvider(overrides: Partial<ModelProviderMapping> = {}): ModelProviderMapping {
  return {
    provider_name: "openai",
    provider_model_name: "gpt-4o",
    ...overrides,
  };
}

function savedModel(overrides: Partial<ModelRead> = {}): ModelRead {
  return {
    id: 1,
    name: "gpt-4o",
    providers: [savedProvider()],
    ...overrides,
  };
}

function validDraft() {
  const form = useModelForm();
  form.openForCreate();
  form.form.value.name = "gpt-4o";
  form.form.value.providers[0]!.provider_name = "openai";
  form.form.value.providers[0]!.provider_model_name = "gpt-4o";
  return form;
}

describe("useModelForm capabilities", () => {
  it("maps proxy-bound capabilities onto their supports_* fields", () => {
    const form = useModelForm();
    expect(form.getCapability("vision")).toBe(false);

    form.setCapability("vision", true);
    expect(form.form.value.supports_images).toBe(true);
    expect(form.getCapability("vision")).toBe(true);
  });

  it("maps informational capabilities onto their same-named fields", () => {
    const form = useModelForm();
    form.setCapability("reasoning", true);
    expect(form.form.value.reasoning).toBe(true);
    expect(form.form.value.supports_images).toBe(false);
  });
});

describe("useModelForm null proxies", () => {
  it("proxies empty string to null and back for the description", () => {
    const form = useModelForm();
    expect(form.descriptionModel.value).toBe("");

    form.descriptionModel.value = "Hello";
    expect(form.form.value.description).toBe("Hello");

    form.descriptionModel.value = "";
    expect(form.form.value.description).toBeNull();
  });

  it("uses the none sentinel for an unset status", () => {
    const form = useModelForm();
    expect(form.statusModel.value).toBe("none");

    form.statusModel.value = "beta";
    expect(form.form.value.status).toBe("beta");

    form.statusModel.value = "none";
    expect(form.form.value.status).toBeNull();
  });

  it("trims family and stores null for blank input", () => {
    const form = useModelForm();
    form.familyModel.value = "  claude-sonnet  ";
    expect(form.form.value.family).toBe("claude-sonnet");

    form.familyModel.value = "   ";
    expect(form.form.value.family).toBeNull();
  });
});

describe("useModelForm provider rows", () => {
  it("adds and removes provider rows", () => {
    const form = useModelForm();
    form.openForCreate();
    expect(form.form.value.providers).toHaveLength(1);

    form.addProvider();
    expect(form.form.value.providers).toHaveLength(2);

    form.removeProvider(0);
    expect(form.form.value.providers).toHaveLength(1);
  });

  it("edits a row only after saveProviderEdit commits it", () => {
    const form = useModelForm();
    form.openForCreate();

    form.openProviderEditDialog(0);
    expect(form.showProviderEditDialog.value).toBe(true);

    form.editingProviderData.value.provider_name = "azure";
    expect(form.form.value.providers[0]!.provider_name).toBe("");

    form.saveProviderEdit();
    expect(form.form.value.providers[0]!.provider_name).toBe("azure");
    expect(form.showProviderEditDialog.value).toBe(false);
    expect(form.editingProviderIndex.value).toBeNull();
  });
});

describe("useModelForm seeding", () => {
  it("openForCreate seeds one blank provider row", () => {
    const form = useModelForm();
    form.openForCreate();
    expect(form.form.value).toEqual({
      ...emptyModelForm(),
      providers: [
        expect.objectContaining({ provider_name: "", provider_model_name: "", priority: 0 }),
      ],
    });
  });

  it("openForEdit sorts providers by priority descending and null-fills costs", () => {
    const form = useModelForm();
    form.openForEdit(
      savedModel({
        providers: [
          savedProvider({ provider_name: "low", priority: 1 }),
          savedProvider({ provider_name: "high", priority: 10, input_cost_per_1m: 0.5 }),
        ],
      })
    );

    expect(form.form.value.providers.map((p) => p.provider_name)).toEqual(["high", "low"]);
    expect(form.form.value.providers[0]!.input_cost_per_1m).toBe(0.5);
    expect(form.form.value.providers[1]!.input_cost_per_1m).toBeNull();
    expect(form.form.value.providers[1]!.parameter_overrides).toEqual({});
  });

  it("openForEdit keeps a stored weight and defaults a missing one to 1", () => {
    const form = useModelForm();
    form.openForEdit(
      savedModel({
        providers: [savedProvider({ provider_name: "heavy", weight: 3 }), savedProvider()],
      })
    );

    expect(form.form.value.providers[0]!.weight).toBe(3);
    expect(form.form.value.providers[1]!.weight).toBe(1);
    expect(form.buildPayload().providers.map((p) => p.weight)).toEqual([3, 1]);
  });

  it("openForEdit keeps the model parameter overrides for the builder", () => {
    const form = useModelForm();
    form.openForEdit(savedModel({ parameter_overrides: { temperature: 0.7 } }));
    expect(form.parameterOverrides.value).toEqual({ temperature: 0.7 });
  });

  it("seeds a non-eligible model already normalized, so it opens clean", async () => {
    // A saved row can still carry a routing profile from when it was eligible:
    // the clear watcher does not run on save. Normalizing a tick after the draft
    // was seeded made the sheet dirty before the operator typed anything, so its
    // first Cancel asked to discard edits nobody had made.
    const form = useModelForm();
    form.openForEdit(
      savedModel({ auto_eligible: true, quality_tier: "PREMIUM", routing_assignments: ["auto"] })
    );
    await nextTick();
    form.openForEdit(
      savedModel({ auto_eligible: false, quality_tier: "PREMIUM", routing_assignments: ["auto"] })
    );
    const seeded = JSON.stringify(form.form.value);

    await nextTick();

    expect(form.form.value.quality_tier).toBeNull();
    expect(form.form.value.routing_assignments).toBeNull();
    expect(JSON.stringify(form.form.value)).toBe(seeded);
  });

  it("openForEdit keeps a stored capability flag in the payload", () => {
    // Regression: a capability missing from the load path is sent as false by
    // the PUT, silently clearing the flag on every edit.
    const form = useModelForm();
    form.openForEdit(savedModel({ supports_systemone: true, supports_realtime: true }));

    expect(form.getCapability("systemone")).toBe(true);
    expect(form.buildPayload().supports_systemone).toBe(true);
  });

  it("openForEdit seeds model and provider pricing tiers", () => {
    const form = useModelForm();
    form.openForEdit(
      savedModel({
        pricing_tiers: [{ threshold: 272000, input_cost_per_1m: 5 }],
        providers: [
          savedProvider({ pricing_tiers: [{ threshold: 200000, input_cost_per_1m: 6 }] }),
        ],
      })
    );

    expect(form.form.value.pricing_tiers).toEqual([{ threshold: 272000, input_cost_per_1m: 5 }]);
    expect(form.form.value.providers[0]!.pricing_tiers).toEqual([
      { threshold: 200000, input_cost_per_1m: 6 },
    ]);
  });
});

describe("useModelForm cross-field rules", () => {
  it("clears the routing profile when auto-eligibility is switched off", async () => {
    const form = useModelForm();
    form.openForCreate();
    form.form.value.auto_eligible = true;
    await nextTick();
    form.form.value.quality_tier = "PREMIUM";
    form.form.value.routing_assignments = ["fast"];
    form.form.value.routing_benchmark_slug = "deepseek/deepseek-v4.1-flash-1214";

    form.form.value.auto_eligible = false;
    await nextTick();

    expect(form.form.value.quality_tier).toBeNull();
    expect(form.form.value.routing_assignments).toBeNull();
    expect(form.form.value.routing_benchmark_slug).toBeNull();
  });
});

describe("useModelForm validate", () => {
  it("rejects a blank name on the General tab", () => {
    const form = useModelForm();
    form.openForCreate();
    form.form.value.providers[0]!.provider_name = "openai";
    form.form.value.providers[0]!.provider_model_name = "gpt-4o";
    expect(form.validate()).toEqual({
      name: { messageKey: "models.nameRequired", tab: "general" },
    });
  });

  it("rejects a draft without providers", () => {
    const form = useModelForm();
    form.openForCreate();
    form.form.value.name = "gpt-4o";
    form.removeProvider(0);
    expect(form.validate()).toEqual({
      providers: { messageKey: "models.atLeastOneProvider", tab: "general" },
    });
  });

  it("keys provider row errors by row index and provider field", () => {
    const form = useModelForm();
    form.openForCreate();
    form.form.value.name = "gpt-4o";
    form.addProvider();
    form.form.value.providers[1]!.provider_name = "openai";
    form.form.value.providers[1]!.provider_model_name = "gpt-4o";

    expect(form.validate()).toEqual({
      "providers.0.provider_name": { messageKey: "models.providerNameRequired", tab: "general" },
      "providers.0.provider_model_name": {
        messageKey: "models.providerModelNameRequired",
        tab: "general",
      },
    });

    form.form.value.providers[0]!.provider_name = "openai";
    form.form.value.providers[0]!.provider_model_name = "   ";
    expect(form.validate()).toEqual({
      "providers.0.provider_model_name": {
        messageKey: "models.providerModelNameRequired",
        tab: "general",
      },
    });
  });

  it("rejects negative costs and duplicate tiers on the Pricing tab", () => {
    const form = validDraft();
    form.form.value.input_cost_per_1m = -1;
    form.form.value.pricing_tiers = [
      { threshold: 200000, input_cost_per_1m: null },
      { threshold: 200000, input_cost_per_1m: null },
    ];

    expect(form.validate()).toEqual({
      input_cost_per_1m: { messageKey: "models.costNonNegative", tab: "pricing" },
      pricing_tiers: {
        messageKey: "models.pricingTiersDuplicate",
        tab: "pricing",
        params: { thresholds: "200000" },
      },
    });
  });

  it("rejects unknown timezones and overlapping windows on the Pricing tab", () => {
    const form = validDraft();
    form.form.value.pricing_time_windows = [
      { start: "01:00", end: "04:00", timezone: "Not/AZone", days: [], input_cost_per_1m: 2 },
    ];
    expect(form.validate().pricing_time_windows?.messageKey).toBe(
      "models.pricingWindowUnknownTimezone"
    );

    form.form.value.pricing_time_windows = [
      { start: "01:00", end: "04:00", timezone: "UTC", days: [], input_cost_per_1m: 2 },
      { start: "03:00", end: "05:00", timezone: "UTC", days: [], input_cost_per_1m: 3 },
    ];
    expect(form.validate().pricing_time_windows).toEqual({
      messageKey: "models.pricingWindowsOverlap",
      tab: "pricing",
    });
  });

  it("rejects invalid homepage URLs and negative limits on the Advanced tab", () => {
    const form = validDraft();
    form.form.value.homepage_url = "javascript:alert(1)";
    form.form.value.context_length = -5;
    form.form.value.max_output_tokens = -1;

    expect(form.validate()).toEqual({
      homepage_url: { messageKey: "models.homepageUrlInvalid", tab: "advanced" },
      context_length: { messageKey: "models.limitNonNegative", tab: "advanced" },
      max_output_tokens: { messageKey: "models.limitNonNegative", tab: "advanced" },
    });

    form.form.value.homepage_url = "HTTPS://example.com";
    expect(form.validate()).toEqual({
      context_length: { messageKey: "models.limitNonNegative", tab: "advanced" },
      max_output_tokens: { messageKey: "models.limitNonNegative", tab: "advanced" },
    });
  });

  it("rejects routing priors outside [0, 1] on the Routing tab", () => {
    const form = validDraft();
    form.form.value.auto_eligible = true;
    form.form.value.routing_capabilities = { coding: 1.5 };
    expect(form.validate().routing_capabilities).toMatchObject({
      messageKey: "models.routingPriorOutOfRange",
      tab: "routing",
    });
  });

  it("rejects an invalid benchmark target slug on the Routing tab", () => {
    const form = validDraft();
    form.form.value.auto_eligible = true;
    form.form.value.routing_benchmark_slug = "deepseek/deepseek v4.1";
    expect(form.validate().routing_benchmark_slug).toMatchObject({
      messageKey: "models.routingBenchmarkSlugInvalid",
      tab: "routing",
    });
  });

  it("accepts an auto-eligible model without a quality tier override", () => {
    const form = validDraft();
    form.form.value.auto_eligible = true;
    expect(form.form.value.quality_tier).toBeNull();
    expect(form.validate()).toEqual({});
    expect(form.buildPayload().quality_tier).toBeNull();
  });

  it("accepts an auto-eligible model with an explicit quality tier override", () => {
    const form = validDraft();
    form.form.value.auto_eligible = true;
    form.form.value.quality_tier = "BALANCED";
    expect(form.validate()).toEqual({});
  });

  it("accepts a complete draft", () => {
    expect(validDraft().validate()).toEqual({});
  });
});

describe("useModelForm buildPayload", () => {
  it("trims the model name", () => {
    const form = validDraft();
    form.form.value.name = "  gpt-4o  ";
    expect(form.buildPayload().name).toBe("gpt-4o");
  });

  it("sends an explicit quality tier override when auto-eligible", () => {
    const form = validDraft();
    form.form.value.auto_eligible = true;
    form.form.value.quality_tier = "PREMIUM";

    expect(form.buildPayload().quality_tier).toBe("PREMIUM");
  });

  it("clears the routing profile when the draft is not auto-eligible", () => {
    // A stored model can carry a tier while auto_eligible is false; the
    // watcher never fires in that case, so the payload cleanup must.
    const form = useModelForm();
    form.openForEdit(savedModel({ auto_eligible: false, quality_tier: "PREMIUM" }));

    const payload = form.buildPayload();
    expect(payload.quality_tier).toBeNull();
    expect(payload.routing_assignments).toBeNull();
    expect(payload.routing_benchmark_slug).toBeNull();
  });

  it("trims the benchmark target slug and nulls a blank value", () => {
    const form = validDraft();
    form.form.value.auto_eligible = true;
    form.form.value.routing_benchmark_slug = "  deepseek/deepseek-v4.1-flash-1214  ";
    expect(form.buildPayload().routing_benchmark_slug).toBe("deepseek/deepseek-v4.1-flash-1214");

    form.validate();
    const empty = validDraft();
    empty.form.value.auto_eligible = true;
    empty.form.value.routing_benchmark_slug = "   ";
    expect(empty.buildPayload().routing_benchmark_slug).toBeNull();
  });

  it("sends null parameter overrides when none are configured", () => {
    const form = validDraft();
    expect(form.buildPayload().parameter_overrides).toBeNull();

    form.parameterOverrides.value = { temperature: 0.7 };
    expect(form.buildPayload().parameter_overrides).toEqual({ temperature: 0.7 });
  });

  it("null-fills unset provider cost fields", () => {
    const form = validDraft();
    const payload = form.buildPayload();
    expect(payload.providers[0]).toEqual(
      expect.objectContaining({
        provider_name: "openai",
        provider_model_name: "gpt-4o",
        input_cost_per_1m: null,
        web_search_cost_per_1k: null,
        parameter_overrides: {},
      })
    );
  });

  it("sends a neutral weight for a provider row the form never touched", () => {
    const payload = validDraft().buildPayload();
    expect(payload.providers[0]!.weight).toBe(1);
  });

  it("sends null pricing tiers when none are configured", () => {
    const payload = validDraft().buildPayload();
    expect(payload.pricing_tiers).toBeNull();
    expect(payload.providers[0]!.pricing_tiers).toBeNull();
  });

  it("passes pricing tiers through for the model and its providers", () => {
    const form = validDraft();
    form.form.value.pricing_tiers = [{ threshold: 272000, input_cost_per_1m: 5 }];
    form.form.value.providers[0]!.pricing_tiers = [{ threshold: 200000, input_cost_per_1m: 6 }];

    const payload = form.buildPayload();
    expect(payload.pricing_tiers).toEqual([{ threshold: 272000, input_cost_per_1m: 5 }]);
    expect(payload.providers[0]!.pricing_tiers).toEqual([
      { threshold: 200000, input_cost_per_1m: 6 },
    ]);
  });
});
