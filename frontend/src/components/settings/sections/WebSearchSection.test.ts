import { mount, type VueWrapper } from "@vue/test-utils";
import { ref } from "vue";
import { describe, expect, it, vi } from "vitest";

vi.mock("vue-i18n", () => ({ useI18n: () => ({ t: (key: string) => key }) }));

vi.mock("@/components/ui/select", () => ({
  Select: {
    props: { modelValue: { type: String, default: "" } },
    emits: ["update:modelValue"],
    template:
      '<select :value="modelValue" @change="$emit(\'update:modelValue\', $event.target.value)"><slot /></select>',
  },
  SelectContent: { template: "<slot />" },
  SelectItem: { props: ["value"], template: '<option :value="value"><slot /></option>' },
  SelectTrigger: { template: "<slot />" },
  SelectValue: { template: "<span />" },
}));

import type { AutoSaveState } from "@/composables/useSettingAutoSave";
import type { WebSearchConfig, WebSearchProviderDetails } from "@/types/schemas";
import WebSearchSection from "./WebSearchSection.vue";

const PROVIDERS: WebSearchProviderDetails[] = [
  {
    name: "alpha",
    label: "Alpha Search",
    fields: [
      { name: "url", label: "Instance URL", type: "text", required: true },
      { name: "api_key", label: "API key", type: "password", required: true },
      {
        name: "timeout",
        label: "Timeout (seconds)",
        type: "number",
        required: false,
        default: 30,
        min: 1,
        max: 300,
      },
      {
        name: "verify",
        label: "Verify results",
        type: "boolean",
        required: false,
        default: false,
        description: "Verify each result.",
      },
    ],
  },
  {
    name: "beta",
    label: "Beta Search",
    fields: [
      {
        name: "base_url",
        label: "Base URL",
        type: "text",
        required: false,
        default: "https://beta.example",
      },
    ],
  },
];

function mountSection(config: WebSearchConfig, saveResult = true) {
  const dirty = ref(false);
  const error = ref<string | null>(null);
  const state = ref<WebSearchConfig>(config);
  const save = vi.fn(async () => {
    if (saveResult) dirty.value = false;
    return saveResult;
  });
  const restore = vi.fn(() => {
    dirty.value = false;
    error.value = null;
  });
  const autoSave = {
    state,
    pending: ref(false),
    dirty,
    error,
    initialize: vi.fn(),
    restore,
    save,
  } as unknown as AutoSaveState<WebSearchConfig>;
  const wrapper = mount(WebSearchSection, {
    props: { autoSave, providers: PROVIDERS },
  });
  return { wrapper, state, autoSave, dirty };
}

function fieldInput(wrapper: VueWrapper, provider: string, name: string) {
  return wrapper.find(`#websearch-${provider}-${name}`);
}

describe("WebSearchSection", () => {
  it("renders provider options and only the selected provider's fields", () => {
    const { wrapper } = mountSection({
      enabled: true,
      provider: "alpha",
      alpha: {
        url: "https://search.example",
        api_key: "****",
        timeout: 30,
        verify: false,
      },
    });

    expect(wrapper.findAll("option").map((option) => option.text())).toEqual([
      "Alpha Search",
      "Beta Search",
    ]);
    expect((fieldInput(wrapper, "alpha", "api_key").element as HTMLInputElement).type).toBe("text");
    expect(fieldInput(wrapper, "alpha", "api_key").attributes("readonly")).toBeDefined();
    expect((fieldInput(wrapper, "alpha", "api_key").element as HTMLInputElement).value).toBe(
      "****"
    );
    expect(fieldInput(wrapper, "beta", "base_url").exists()).toBe(false);
  });

  it("uses descriptor bounds and defaults without creating blocks on mount", () => {
    const { wrapper, state } = mountSection({ enabled: true, provider: "alpha" });

    const timeout = fieldInput(wrapper, "alpha", "timeout");
    expect(timeout.attributes("aria-valuemin")).toBe("1");
    expect(timeout.attributes("aria-valuemax")).toBe("300");
    expect((timeout.element as HTMLInputElement).value).toBe("30");
    expect(state.value.alpha).toBeUndefined();
  });

  it("switches providers from the catalog and creates only that block", async () => {
    const { wrapper, state } = mountSection({
      enabled: true,
      provider: "alpha",
      alpha: { url: "https://search.example", api_key: "" },
    });

    await wrapper.find("select").setValue("beta");

    expect(state.value.provider).toBe("beta");
    expect(state.value.beta).toEqual({ base_url: "https://beta.example" });
    expect(state.value.alpha).toEqual({ url: "https://search.example", api_key: "" });
    expect((fieldInput(wrapper, "beta", "base_url").element as HTMLInputElement).value).toBe(
      "https://beta.example"
    );
  });

  it("masks a stored key until Replace is clicked and keeps **** out of typed edits", async () => {
    const { wrapper, state } = mountSection({
      enabled: true,
      provider: "alpha",
      alpha: { api_key: "****" },
    });

    const storedInput = fieldInput(wrapper, "alpha", "api_key");
    expect(storedInput.attributes("readonly")).toBeDefined();
    expect(storedInput.attributes("type")).toBe("text");

    await wrapper
      .findAll("button")
      .find((button) => button.text() === "settings.webSearchReplaceKey")!
      .trigger("click");

    const replacement = fieldInput(wrapper, "alpha", "api_key");
    expect(replacement.attributes("type")).toBe("password");
    expect(replacement.attributes("readonly")).toBeUndefined();
    // Entering Replace must not immediately write an empty secret into the draft.
    expect((state.value.alpha as Record<string, unknown>).api_key).toBe("****");

    await replacement.setValue("new-secret");
    expect((state.value.alpha as Record<string, unknown>).api_key).toBe("new-secret");

    await wrapper
      .findAll("button")
      .find((button) => button.text() === "common.cancel")!
      .trigger("click");
    expect((state.value.alpha as Record<string, unknown>).api_key).toBe("****");
  });

  it("writes boolean and text edits into the selected block", async () => {
    const { wrapper, state } = mountSection({
      enabled: true,
      provider: "alpha",
      alpha: {
        url: "https://search.example",
        api_key: "****",
        timeout: 30,
        verify: false,
      },
    });

    await wrapper.find("#websearch-alpha-verify").trigger("click");
    await fieldInput(wrapper, "alpha", "url").setValue("https://new.example");

    expect(state.value.alpha).toEqual({
      url: "https://new.example",
      api_key: "****",
      timeout: 30,
      verify: true,
    });
  });

  it("validates URL scheme inline before calling save and clears errors on edit", async () => {
    const { wrapper, autoSave, dirty } = mountSection({
      enabled: true,
      provider: "alpha",
      alpha: {
        url: "localhost:8888",
        api_key: "****",
      },
    });
    dirty.value = true;
    await wrapper.find("form").trigger("submit");

    expect(autoSave.save).not.toHaveBeenCalled();
    expect(wrapper.find("#websearch-alpha-url-error").text()).toBe(
      "settings.webSearchUrlMissingScheme"
    );

    await fieldInput(wrapper, "alpha", "url").setValue("http://localhost:8888");
    expect(wrapper.find("#websearch-alpha-url-error").exists()).toBe(false);

    await wrapper.find("form").trigger("submit");
    expect(autoSave.save).toHaveBeenCalledTimes(1);
  });

  it("keeps secret replacement open when save fails and closes on success", async () => {
    const { wrapper, autoSave, dirty } = mountSection(
      {
        enabled: true,
        provider: "alpha",
        alpha: { url: "http://localhost:8888", api_key: "****" },
      },
      false
    );
    await wrapper
      .findAll("button")
      .find((button) => button.text() === "settings.webSearchReplaceKey")!
      .trigger("click");
    await fieldInput(wrapper, "alpha", "api_key").setValue("new-secret");
    dirty.value = true;

    await wrapper.find("form").trigger("submit");
    expect(autoSave.save).toHaveBeenCalledTimes(1);
    expect(fieldInput(wrapper, "alpha", "api_key").attributes("type")).toBe("password");

    vi.mocked(autoSave.save).mockResolvedValueOnce(true);
    await wrapper.find("form").trigger("submit");
    expect(fieldInput(wrapper, "alpha", "api_key").attributes("readonly")).toBeDefined();
  });
});
