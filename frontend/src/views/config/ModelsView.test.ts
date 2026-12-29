import { flushPromises, mount } from "@vue/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { defineComponent, h, ref } from "vue";
import i18n from "@/i18n";
import { toast } from "vue-sonner";
import { Checkbox } from "@/components/ui/checkbox";
import type { ModelRead } from "@/types/schemas";
import type { useModelForm } from "@/composables/useModelForm";

const storeState = vi.hoisted(() => ({
  models: [] as ModelRead[],
  createModel: vi.fn(),
  updateModel: vi.fn(),
  fetchModels: vi.fn(),
  fetchProviders: vi.fn(),
}));

vi.mock("vue-sonner", () => ({
  toast: { success: vi.fn(), error: vi.fn() },
}));

vi.mock("vue-router", () => ({
  useRouter: () => ({ push: vi.fn() }),
  useRoute: () => ({ query: {} }),
}));

vi.mock("@/composables/useViewMode", () => ({
  useViewMode: () => ref("table"),
}));

vi.mock("@/stores/models", () => ({
  useModelStore: () => ({
    models: storeState.models,
    loading: false,
    ready: true,
    fetchModels: storeState.fetchModels,
    createModel: storeState.createModel,
    updateModel: storeState.updateModel,
  }),
}));

vi.mock("@/stores/providers", () => ({
  useProviderStore: () => ({
    providers: [{ name: "openai" }],
    ready: true,
    loading: false,
    fetchProviders: storeState.fetchProviders,
  }),
}));

vi.mock("@/services/api/config", () => ({
  smartRoutingApi: {
    getStatus: vi.fn().mockResolvedValue({ profiles: {} }),
  },
}));

vi.mock("@/components/models/ModelFormSheet.vue", () => ({
  __esModule: true,
  default: {
    name: "ModelFormSheet",
    props: ["open", "validationErrors", "modelForm"],
    emits: ["save", "close", "go-to-providers", "update:open"],
    template: "<div class='model-form-sheet-stub' />",
  },
}));
vi.mock("@/components/models/ModelProviderEditSheet.vue", () => ({
  __esModule: true,
  default: { template: "<div />" },
}));
vi.mock("@/components/models/ModelsBatchEditDialog.vue", () => ({
  __esModule: true,
  default: { template: "<div />" },
}));
vi.mock("@/components/models/ModelsImportDialog.vue", () => ({
  __esModule: true,
  default: { template: "<div />" },
}));
vi.mock("@/components/models/ModelsSyncDialog.vue", () => ({
  __esModule: true,
  default: { template: "<div />" },
}));

import ModelFormSheet from "@/components/models/ModelFormSheet.vue";
import ModelsView from "./ModelsView.vue";

function savedModel(overrides: Partial<ModelRead> = {}): ModelRead {
  return {
    id: 1,
    name: "gpt-4o",
    providers: [{ provider_name: "openai", provider_model_name: "gpt-4o", priority: 0 }],
    auto_eligible: true,
    quality_tier: "PREMIUM",
    capabilities: ["vision", "audio_input"],
    ...overrides,
  };
}

const AppLayoutStub = defineComponent({
  name: "AppLayout",
  setup(_, { slots }) {
    return () => h("div", [slots.header?.(), slots.default?.()]);
  },
});

function mountView() {
  return mount(ModelsView, {
    attachTo: document.body,
    global: {
      plugins: [i18n],
      stubs: {
        AppLayout: AppLayoutStub,
        Tooltip: { template: "<div><slot /></div>" },
        TooltipTrigger: { template: "<div><slot /></div>" },
        TooltipContent: { template: "<div><slot /></div>" },
      },
    },
  });
}

describe("ModelsView", () => {
  beforeEach(() => {
    storeState.models = [savedModel()];
    storeState.createModel.mockReset().mockResolvedValue(savedModel());
    storeState.updateModel.mockReset().mockResolvedValue(savedModel());
    vi.mocked(toast.error).mockClear();
    vi.mocked(toast.success).mockClear();
  });

  afterEach(() => {
    document.body.innerHTML = "";
    vi.restoreAllMocks();
  });

  it("imports Check and X icons so they render SVGs without resolve warnings", async () => {
    const warnSpy = vi.spyOn(console, "warn");
    const wrapper = mountView();
    await flushPromises();

    // Select one row so the batch bar (with its X icon) appears.
    await wrapper.findAllComponents(Checkbox)[1]!.vm.$emit("update:modelValue", true);

    const warnings = warnSpy.mock.calls.flat().map(String).join("\n");
    expect(warnings).not.toContain("Failed to resolve component: X");
    expect(warnings).not.toContain("Failed to resolve component: Check");

    // Routing marker renders its Check icon, and clear-selection renders X.
    const row = wrapper.findAll("tbody tr").find((tr) => tr.text().includes("gpt-4o"))!;
    expect(row.find('span[role="img"][tabindex="0"] svg').exists()).toBe(true);
    const clearBtn = wrapper.findAll("button").find((b) => b.text().includes("Clear"))!;
    expect(clearBtn.find("svg").exists()).toBe(true);

    wrapper.unmount();
  });

  it("keeps field validation failures out of toasts and passes errors to the sheet", async () => {
    const wrapper = mountView();
    await flushPromises();

    const addButton = wrapper.findAll("button").find((b) => b.text().includes("Add Model"))!;
    await addButton.trigger("click");
    const sheet = wrapper.findComponent(ModelFormSheet);
    await sheet.vm.$emit("save");
    await flushPromises();

    expect(toast.error).not.toHaveBeenCalled();
    expect(storeState.createModel).not.toHaveBeenCalled();
    const errors = sheet.props("validationErrors") as Record<string, { tab: string }>;
    expect(errors.name?.tab).toBe("general");
    expect(errors["providers.0.provider_model_name"]).toBeTruthy();

    // Fixing the draft lets the next save reach the store without a stale toast.
    const form = sheet.props("modelForm") as ReturnType<typeof useModelForm>;
    form.form.value.name = "gpt-4o";
    form.form.value.providers[0]!.provider_name = "openai";
    form.form.value.providers[0]!.provider_model_name = "gpt-4o";
    await sheet.vm.$emit("save");
    await flushPromises();

    expect(storeState.createModel).toHaveBeenCalledOnce();
    expect(sheet.props("validationErrors")).toEqual({});
    wrapper.unmount();
  });

  it("gives capability glyphs an sr-only list and the routing dot a text label", async () => {
    const wrapper = mountView();
    await flushPromises();

    const row = wrapper.findAll("tbody tr").find((tr) => tr.text().includes("gpt-4o"))!;
    expect(row.find(".sr-only").text()).toBe("Capabilities: Image input, Audio input");
    expect(row.find('span[role="img"][tabindex="0"]').attributes("aria-label")).toContain(
      "Auto-Eligible"
    );
    expect(row.text()).toContain("Premium");

    wrapper.unmount();
  });
});
