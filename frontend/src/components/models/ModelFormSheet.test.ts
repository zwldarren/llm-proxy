import { DOMWrapper, flushPromises, mount } from "@vue/test-utils";
import { afterEach, describe, expect, it, vi } from "vitest";
import { nextTick } from "vue";
import i18n from "@/i18n";
import { useModelForm } from "@/composables/useModelForm";
import { Select } from "@/components/ui/select";
import { Tabs } from "@/components/ui/tabs";
import type { ModelRead, ModelRoutingProfileRead } from "@/types/schemas";

// Sheet and Tabs render portals/conditional panes that hide the routing tab
// from the assertion surface; keep the slot structure and test the routing form.
vi.mock("@/components/ui/sheet", () => ({
  __esModule: true,
  Sheet: { inheritAttrs: false, template: "<div><slot /></div>" },
  SheetContent: { inheritAttrs: false, template: "<div><slot /></div>" },
  SheetHeader: { inheritAttrs: false, template: "<div><slot /></div>" },
  SheetFooter: { inheritAttrs: false, template: "<div><slot /></div>" },
}));
vi.mock("@/components/ui/tabs", () => ({
  __esModule: true,
  Tabs: {
    inheritAttrs: false,
    props: ["modelValue"],
    emits: ["update:modelValue"],
    template: '<div data-testid="tabs" :data-model-value="modelValue"><slot /></div>',
  },
  TabsList: { inheritAttrs: false, template: "<div><slot /></div>" },
  TabsTrigger: { inheritAttrs: false, template: "<button><slot /></button>" },
  TabsContent: { inheritAttrs: false, template: "<div><slot /></div>" },
}));
// The app mounts TooltipProvider globally; tooltips are not under test here.
vi.mock("@/components/ui/tooltip", () => ({
  __esModule: true,
  Tooltip: { inheritAttrs: false, template: "<div><slot /></div>" },
  TooltipTrigger: { inheritAttrs: false, template: "<div><slot /></div>" },
  TooltipContent: { inheritAttrs: false, template: "<div><slot /></div>" },
}));

import ModelFormSheet from "./ModelFormSheet.vue";

const stubs = {
  BrandMark: true,
  ProviderModelSelector: true,
  ParameterOverridesBuilder: true,
  CapabilityToggle: {
    name: "CapabilityToggle",
    props: ["label", "field", "helpText"],
    template: '<div class="cap-toggle" :data-cap-field="field">{{ label }}</div>',
  },
  PricingTierEditor: true,
  PricingTimeWindowEditor: true,
  ServiceTierPricingEditor: true,
};

const mountedWrappers: Array<{ unmount: () => void }> = [];

afterEach(() => {
  for (const w of mountedWrappers.splice(0)) w.unmount();
  document.body.innerHTML = "";
});

function mountSheet(
  modelForm = useModelForm(),
  routingProfile: ModelRoutingProfileRead | null = null
) {
  const wrapper = mount(ModelFormSheet, {
    attachTo: document.body,
    props: {
      open: true,
      isEditing: false,
      isSaving: false,
      isLoading: false,
      providers: [],
      providersReady: true,
      modelForm,
      routingProfile,
    },
    global: { plugins: [i18n], stubs },
  });
  mountedWrappers.push(wrapper);
  return { wrapper, form: modelForm };
}

function savedModel(overrides: Partial<ModelRead> = {}): ModelRead {
  return {
    id: 1,
    name: "gpt-4o",
    providers: [{ provider_name: "openai", provider_model_name: "gpt-4o" }],
    ...overrides,
  };
}

describe("ModelFormSheet advanced routing overrides", () => {
  it("keeps quality tier and task priors collapsed by default", async () => {
    const form = useModelForm();
    form.openForCreate();
    const { wrapper } = mountSheet(form);

    const trigger = wrapper.find('[data-slot="collapsible-trigger"]');
    expect(trigger.exists()).toBe(true);
    expect(trigger.text()).toContain("Advanced routing overrides");
    expect(trigger.text()).toContain("Auto (recommended)");
    expect(trigger.text()).not.toContain("Custom");

    const closedContent = wrapper.find('[data-slot="collapsible-content"]');
    expect(closedContent.attributes("data-state")).toBe("closed");
    expect(closedContent.attributes("hidden")).toBeDefined();
    expect(wrapper.find("#qualityTier").exists()).toBe(false);
    expect(wrapper.find("#cap-coding").exists()).toBe(false);

    await trigger.trigger("click");
    await nextTick();

    const openContent = wrapper.find('[data-slot="collapsible-content"]');
    expect(openContent.attributes("data-state")).toBe("open");
    expect(openContent.attributes("hidden")).toBeUndefined();
    expect(wrapper.find("#qualityTier").exists()).toBe(true);
    const codingInput = wrapper.find("#cap-coding");
    expect(codingInput.exists()).toBe(true);
    expect(codingInput.element.parentElement?.classList).toContain("w-full");
    expect(codingInput.element.parentElement?.parentElement?.classList).toContain("w-28");
    const codingLabel = wrapper.find('label[for="cap-coding"]');
    expect(codingLabel.classes()).toContain("whitespace-nowrap");
    expect(codingLabel.classes()).not.toContain("font-mono");
  });

  it("shows the automatic profile hint only when auto-eligible is on", async () => {
    const form = useModelForm();
    form.openForCreate();
    const { wrapper } = mountSheet(form);

    expect(wrapper.text()).not.toContain("Quality tier and task priors are filled automatically");

    form.form.value.auto_eligible = true;
    await nextTick();

    expect(wrapper.text()).toContain("Quality tier and task priors are filled automatically");
  });

  it("maps the Automatic option to a null override and a manual tier back", async () => {
    const form = useModelForm();
    form.openForCreate();
    form.form.value.auto_eligible = true;
    const { wrapper } = mountSheet(form);
    await wrapper.find('[data-slot="collapsible-trigger"]').trigger("click");
    await nextTick();

    const qualitySelect = wrapper
      .findAllComponents(Select)
      .find((component) => component.props("modelValue") === "auto");
    expect(qualitySelect).toBeTruthy();

    await qualitySelect!.vm.$emit("update:modelValue", "BALANCED");
    await nextTick();
    expect(form.form.value.quality_tier).toBe("BALANCED");
    const trigger = wrapper.find('[data-slot="collapsible-trigger"]');
    expect(trigger.text()).toContain("Custom");
    expect(trigger.text()).not.toContain("Auto (recommended)");

    await qualitySelect!.vm.$emit("update:modelValue", "auto");
    await nextTick();
    expect(form.form.value.quality_tier).toBeNull();
    expect(trigger.text()).toContain("Auto (recommended)");
  });

  it("preserves stored overrides on edit and keeps Custom while task priors remain", async () => {
    const form = useModelForm();
    form.openForEdit(
      savedModel({
        auto_eligible: true,
        quality_tier: "PREMIUM",
        routing_capabilities: { coding: 0.8 },
      })
    );
    const { wrapper } = mountSheet(form);

    const trigger = wrapper.find('[data-slot="collapsible-trigger"]');
    expect(trigger.text()).toContain("Custom");
    expect(trigger.text()).not.toContain("Auto (recommended)");

    await trigger.trigger("click");
    await nextTick();

    const qualitySelect = wrapper
      .findAllComponents(Select)
      .find((component) => component.props("modelValue") === "PREMIUM");
    expect(qualitySelect).toBeTruthy();

    await qualitySelect!.vm.$emit("update:modelValue", "auto");
    await nextTick();
    expect(form.form.value.quality_tier).toBeNull();
    expect(trigger.text()).toContain("Custom");

    form.form.value.routing_capabilities = null;
    await nextTick();
    expect(trigger.text()).toContain("Auto (recommended)");
    expect(trigger.text()).not.toContain("Custom");
  });

  it("edits the Artificial Analysis benchmark target in a popover from the derived profile", async () => {
    const form = useModelForm();
    form.openForEdit(savedModel({ auto_eligible: true }));
    const { wrapper } = mountSheet(form, {
      effective_quality_tier: "BALANCED",
      quality_tier_source: "benchmark",
      effective_overall_prior: 0.4,
      synced_overall_prior: 0.4,
      synced_task_capabilities: {},
      effective_task_capabilities: {},
      synced_agentic_prior: null,
      has_manual_overrides: false,
      benchmark_slug_override: null,
      matched_slug: "deepseek/deepseek-v4.1-flash",
    });

    const target = wrapper.find('[data-model-field="routing_benchmark_slug"]');
    expect(target.text()).toContain("deepseek/deepseek-v4.1-flash");
    await target.trigger("click");
    await flushPromises();

    const inputElement = document.body.querySelector<HTMLInputElement>("#routingBenchmarkSlug");
    expect(inputElement).not.toBeNull();
    const input = new DOMWrapper(inputElement!);

    await input.setValue("deepseek/wrong target");
    await input.trigger("keydown.enter");
    await nextTick();
    expect(document.body.querySelector("#routingBenchmarkSlug")).not.toBeNull();
    expect(document.body.textContent).toContain("Enter a single OpenRouter model id");
    expect(form.form.value.routing_benchmark_slug).toBeNull();

    await input.setValue(" deepseek/deepseek-v4.1-flash-1214 ");
    await input.trigger("keydown.enter");
    await flushPromises();
    expect(form.form.value.routing_benchmark_slug).toBe("deepseek/deepseek-v4.1-flash-1214");
    expect(document.body.querySelector("#routingBenchmarkSlug")).toBeNull();
    expect(target.text()).toContain("deepseek/deepseek-v4.1-flash-1214");

    await target.trigger("click");
    await flushPromises();
    const reopenInput = new DOMWrapper(
      document.body.querySelector<HTMLInputElement>("#routingBenchmarkSlug")!
    );
    await reopenInput.setValue("deepseek/unsaved-draft");
    const popoverButtons = () =>
      Array.from(
        document.body.querySelectorAll<HTMLButtonElement>('[data-slot="popover-content"] button')
      );
    await new DOMWrapper(
      popoverButtons().find((button) => button.textContent?.trim() === "Cancel")!
    ).trigger("click");
    await vi.waitFor(() => {
      expect(document.body.querySelector("#routingBenchmarkSlug")).toBeNull();
    });
    expect(form.form.value.routing_benchmark_slug).toBe("deepseek/deepseek-v4.1-flash-1214");

    await target.trigger("click");
    await flushPromises();
    expect(document.body.querySelector("#routingBenchmarkSlug")).not.toBeNull();
    await new DOMWrapper(
      popoverButtons().find((button) => button.textContent?.includes("Restore auto-match"))!
    ).trigger("click");
    await flushPromises();
    expect(form.form.value.routing_benchmark_slug).toBeNull();
    expect(target.text()).toContain("deepseek/deepseek-v4.1-flash");
  });

  it("warns when a saved benchmark target does not match any catalog score", async () => {
    const form = useModelForm();
    form.openForEdit(
      savedModel({ auto_eligible: true, routing_benchmark_slug: "deepseek/missing-model" })
    );
    const { wrapper } = mountSheet(form, {
      effective_quality_tier: "BALANCED",
      quality_tier_source: "price",
      effective_overall_prior: null,
      synced_overall_prior: null,
      synced_task_capabilities: {},
      effective_task_capabilities: {},
      synced_agentic_prior: null,
      has_manual_overrides: false,
      benchmark_slug_override: "deepseek/missing-model",
      matched_slug: null,
    });

    expect(wrapper.text()).toContain(
      "No benchmark score matched this target in the current catalog"
    );
  });

  it("displays derived routing profile and synced capability placeholders", async () => {
    const form = useModelForm();
    form.openForEdit(savedModel({ auto_eligible: true }));
    const { wrapper } = mountSheet(form, {
      effective_quality_tier: "BALANCED",
      quality_tier_source: "benchmark",
      effective_overall_prior: 0.4,
      synced_overall_prior: 0.4,
      synced_task_capabilities: { coding: 0.434 },
      effective_task_capabilities: { coding: 0.434 },
      synced_agentic_prior: 0.55,
      has_manual_overrides: false,
      benchmark_slug_override: null,
      matched_slug: "deepseek/deepseek-v4.1-flash-1214",
    });

    expect(wrapper.text()).toContain("Effective tier");
    expect(wrapper.text()).toContain("Balanced");
    expect(wrapper.text()).not.toContain("AA benchmark");
    expect(wrapper.text()).not.toContain("AA 0.40");
    expect(wrapper.text()).toContain("Benchmark score 0.40");
    expect(wrapper.text()).toContain(
      "Overall benchmark score (0–1) synced from OpenRouter's catalog"
    );
    expect(wrapper.text()).toContain("deepseek/deepseek-v4.1-flash-1214");

    await wrapper.find('[data-slot="collapsible-trigger"]').trigger("click");
    await nextTick();

    expect(wrapper.find("#cap-coding").attributes("placeholder")).toBe("Auto 0.43");
  });
});

describe("ModelFormSheet validation feedback", () => {
  it("switches to the failing field's tab, focuses it and renders an inline alert", async () => {
    const form = useModelForm();
    form.openForCreate();
    const modelForm = form;
    const { wrapper } = mountSheet(modelForm);

    await wrapper.findComponent(Tabs).vm.$emit("update:modelValue", "pricing");
    await nextTick();
    expect(wrapper.find('[data-testid="tabs"]').attributes("data-model-value")).toBe("pricing");

    const errors = form.validate();
    await wrapper.setProps({ validationErrors: errors });
    await flushPromises();

    // Missing name owns General; provider row errors sit under General too.
    expect(wrapper.find('[data-testid="tabs"]').attributes("data-model-value")).toBe("general");
    const nameInput = wrapper.find("#modelName");
    expect(nameInput.attributes("aria-invalid")).toBe("true");
    const describedBy = nameInput.attributes("aria-describedby") ?? "";
    expect(describedBy).toContain("model-error-name");
    const alert = wrapper.find('[role="alert"]#model-error-name');
    expect(alert.exists()).toBe(true);
    expect(alert.text()).toBe("Model name is required.");
    expect(document.activeElement).toBe(nameInput.element);

    // Editing the input clears its inline error.
    await nameInput.setValue("gpt-4o");
    expect(wrapper.find('[role="alert"]#model-error-name').exists()).toBe(false);
    expect(nameInput.attributes("aria-invalid")).toBeUndefined();
  });

  it("shows Pricing field errors inline on Pricing and focuses the cost input", async () => {
    const form = useModelForm();
    form.openForCreate();
    form.form.value.name = "gpt-4o";
    form.form.value.providers[0]!.provider_name = "openai";
    form.form.value.providers[0]!.provider_model_name = "gpt-4o";
    form.form.value.input_cost_per_1m = -2;

    const wrapper = mountSheet(form).wrapper;
    await wrapper.setProps({ validationErrors: form.validate() });
    await flushPromises();

    expect(wrapper.find('[data-testid="tabs"]').attributes("data-model-value")).toBe("pricing");
    const cost = wrapper.find("#inputCost");
    expect(cost.attributes("aria-invalid")).toBe("true");
    expect(cost.attributes("aria-describedby")).toContain("model-error-input_cost_per_1m");
    const alert = wrapper.find('[role="alert"]#model-error-input_cost_per_1m');
    expect(alert.text()).toContain("Price cannot be negative");
    expect(document.activeElement).toBe(cost.element);
  });

  it("marks a missing provider model name under that mapping row", async () => {
    const form = useModelForm();
    form.openForCreate();
    form.form.value.name = "gpt-4o";
    form.form.value.providers[0]!.provider_name = "openai";

    const wrapper = mountSheet(form).wrapper;
    await wrapper.setProps({ validationErrors: form.validate() });
    await flushPromises();

    const group = wrapper.find('[data-model-field="providers.0.provider_model_name"]');
    expect(group.attributes("aria-invalid")).toBe("true");
    const alert = wrapper.find('[role="alert"]#model-error-providers-0-provider_model_name');
    expect(alert.exists()).toBe(true);
    expect(alert.text()).toBe("Model name is required for each provider.");
  });

  it("marks an invalid homepage URL inline on the Catalog tab", async () => {
    const form = useModelForm();
    form.openForCreate();
    form.form.value.name = "gpt-4o";
    form.form.value.providers[0]!.provider_name = "openai";
    form.form.value.providers[0]!.provider_model_name = "gpt-4o";
    form.form.value.homepage_url = "not-a-url";

    const wrapper = mountSheet(form).wrapper;
    await wrapper.setProps({ validationErrors: form.validate() });
    await flushPromises();

    expect(wrapper.find('[data-testid="tabs"]').attributes("data-model-value")).toBe("advanced");
    const input = wrapper.find("#modelHomepageUrl");
    expect(input.attributes("aria-invalid")).toBe("true");
    expect(wrapper.find('[role="alert"]#model-error-homepage_url').exists()).toBe(true);
  });
});

describe("ModelFormSheet labels and grouping", () => {
  it("labels the last tab Catalog and writes limits help in product terms", () => {
    const form = useModelForm();
    form.openForCreate();
    const { wrapper } = mountSheet(form);

    const tabLabels = wrapper.findAll("button").map((b) => b.text());
    expect(tabLabels).toContain("Catalog");
    expect(tabLabels).not.toContain("Advanced");
    expect(wrapper.text()).toContain(
      "Maximum context window in tokens (from the models.dev catalog)"
    );
    expect(wrapper.text()).not.toContain("models.dev: limit.context");
    expect(wrapper.text()).toContain("(see Settings → Provider Selection)");
    expect(wrapper.text()).not.toContain("Settings → Advanced");
  });

  it("splits capabilities into request-gating, catalog-only and informational groups", () => {
    const form = useModelForm();
    form.openForCreate();
    const { wrapper } = mountSheet(form);

    expect(wrapper.text()).toContain("Gates routing and requests");
    expect(wrapper.text()).toContain("Marks the catalog only");

    // Six request/routing-gating toggles come before the four catalog-only modality labels.
    const toggles = wrapper.findAllComponents({ name: "CapabilityToggle" });
    const labels = toggles.map((t) => t.props("label") as string);
    expect(labels.slice(0, 10)).toEqual([
      "Image input",
      "Audio input",
      "Video input",
      "Rerank",
      "Realtime",
      "System One / Decisions",
      "Image generation",
      "TTS",
      "STT",
      "Embedding",
    ]);
    expect(labels[10]).toBe("Reasoning");
  });

  it("explains what 'Not set' means for reasoning effort by tier", () => {
    const form = useModelForm();
    form.openForCreate();
    const { wrapper } = mountSheet(form);
    expect(wrapper.text()).toContain(
      "Leave a tier on 'Not set' to use the model's own default reasoning effort."
    );
  });
});
