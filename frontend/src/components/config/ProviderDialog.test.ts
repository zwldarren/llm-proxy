import { flushPromises, mount } from "@vue/test-utils";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { nextTick } from "vue";
import type { ProviderRead } from "@/types/schemas";

vi.mock("vue-i18n", async (importOriginal) => {
  const actual = await importOriginal<typeof import("vue-i18n")>();
  return {
    ...actual,
    useI18n: () => ({
      t: (key: string, params?: Record<string, unknown>) =>
        params ? `${key} ${Object.values(params).join(" ")}` : key,
    }),
  };
});
vi.mock("vue-sonner", () => ({
  toast: { success: vi.fn(), error: vi.fn(), warning: vi.fn() },
}));
vi.mock("@lucide/vue", () => {
  const Stub = () => null;
  return {
    ExternalLink: Stub,
    Eye: Stub,
    EyeOff: Stub,
    KeyRound: Stub,
    Loader2: Stub,
    Pencil: Stub,
    Plus: Stub,
    RefreshCw: Stub,
    Server: Stub,
    Trash2: Stub,
    Undo2: Stub,
    Unlink: Stub,
  };
});
vi.mock("@/composables/useProviderTypes", async () => {
  const { ref } = await import("vue");
  return {
    useProviderTypes: () => ({
      typeOptions: ref([{ label: "OpenAI", value: "openai" }]),
      providerMark: () => null,
      ensureLoaded: vi.fn(),
    }),
  };
});
vi.mock("@/components/ui/sheet", () => ({
  Sheet: { inheritAttrs: false, template: "<div><slot /></div>" },
  SheetContent: { inheritAttrs: false, template: "<div><slot /></div>" },
  SheetHeader: {
    inheritAttrs: false,
    template: "<div><slot name='title' /><slot name='description' /></div>",
  },
  SheetFooter: { inheritAttrs: false, template: "<div><slot /></div>" },
}));
vi.mock("@/components/ui/tabs", () => ({
  Tabs: { inheritAttrs: false, template: "<div><slot /></div>" },
  TabsList: { inheritAttrs: false, template: "<div><slot /></div>" },
  TabsTrigger: { inheritAttrs: false, template: "<button type='button'><slot /></button>" },
  TabsContent: { inheritAttrs: false, template: "<div><slot /></div>" },
}));
vi.mock("@/components/ui/select", () => ({
  Select: { inheritAttrs: false, template: "<div><slot /></div>" },
  SelectContent: { inheritAttrs: false, template: "<div><slot /></div>" },
  SelectItem: { inheritAttrs: false, props: ["value"], template: "<div><slot /></div>" },
  SelectTrigger: { inheritAttrs: false, template: "<button type='button'><slot /></button>" },
  SelectValue: { inheritAttrs: false, template: "<span />" },
}));
vi.mock("@/components/common/BrandMark.vue", () => ({
  default: { inheritAttrs: false, template: "<span />" },
}));
vi.mock("@/components/common/ConfirmDialog.vue", () => ({
  default: {
    props: ["open", "title"],
    emits: ["update:open", "confirm"],
    template:
      "<div v-if='open' data-testid='discard-confirm'><button type='button' data-testid='confirm-discard' @click=\"$emit('confirm')\">OK</button></div>",
  },
}));

const revealProviderKey = vi.fn();
const createProvider = vi.fn();
const updateProvider = vi.fn();
vi.mock("@/services/api/config", () => ({
  configApi: {
    revealProviderKey: (...args: unknown[]) => revealProviderKey(...args),
    resetProviderKeyCooldown: vi.fn(),
    createProvider: (...args: unknown[]) => createProvider(...args),
    updateProvider: (...args: unknown[]) => updateProvider(...args),
    getProviderOAuthStatus: vi.fn(),
  },
}));

import ProviderDialog from "./ProviderDialog.vue";

function makeProvider(overrides: Partial<ProviderRead> = {}): ProviderRead {
  return {
    name: "test-provider",
    type: "openai",
    base_url: null,
    api_version: null,
    timeout: 300,
    rate_limit: null,
    custom_headers: {},
    provider_models: [],
    enabled: true,
    priority: 0,
    provider_metadata: {},
    parameter_overrides: {},
    endpoint_base_urls: {},
    icon_url: null,
    native_web_search: false,
    app_attribution: { url: null, title: null, categories: [], visibility: null },
    id: 1,
    api_keys: [],
    oauth_status: null,
    masked_api_key: "",
    ...overrides,
  } as ProviderRead;
}

async function mountDialog(provider: ProviderRead | null = null) {
  // The sheet is populated by the open watcher, so it has to transition from
  // closed to open the way the page opens it.
  const wrapper = mount(ProviderDialog, { props: { open: false, provider } });
  await wrapper.setProps({ open: true });
  await nextTick();
  return wrapper;
}

function buttonByText(wrapper: ReturnType<typeof mount>, text: string) {
  const button = wrapper.findAll("button").find((candidate) => candidate.text().includes(text));
  if (!button) throw new Error(`No button matching "${text}"`);
  return button;
}

async function enableMultiKeyMode(wrapper: ReturnType<typeof mount>) {
  await wrapper.find("#provider-multi-key").trigger("click");
  await nextTick();
}

function buttonByTitle(wrapper: ReturnType<typeof mount>, title: string) {
  const button = wrapper
    .findAll("button")
    .find((candidate) => candidate.attributes("title") === title);
  if (!button) throw new Error(`No button titled "${title}"`);
  return button;
}

beforeEach(() => {
  vi.clearAllMocks();
  revealProviderKey.mockResolvedValue({ name: "test-provider", api_key: "sk-full-secret" });
  createProvider.mockResolvedValue(makeProvider());
  updateProvider.mockResolvedValue(makeProvider());
});

describe("ProviderDialog API keys", () => {
  it("defaults to single-key mode and only opens the ring UI when multiple keys are enabled", async () => {
    const wrapper = await mountDialog();

    expect(wrapper.findAll('input[id^="key-value-"]')).toHaveLength(1);
    expect(wrapper.findAll('input[id^="key-label-"]')).toHaveLength(0);
    expect(wrapper.text()).not.toContain("providers.addKey");

    await enableMultiKeyMode(wrapper);

    expect(wrapper.text()).toContain("providers.keyRingHelp");
    await buttonByText(wrapper, "providers.addKey").trigger("click");
    await nextTick();

    expect(wrapper.findAll('input[id^="key-value-"]')).toHaveLength(2);
    expect(wrapper.findAll('input[id^="key-label-"]')).toHaveLength(2);
  });

  it("shows the masked value, reveals read-only, and never resends a revealed secret", async () => {
    const provider = makeProvider({
      api_keys: [
        {
          id: 7,
          label: "primary",
          masked_api_key: "sk-...cdef",
          weight: 2,
          enabled: true,
          cooldown: null,
        },
      ],
    });
    const wrapper = await mountDialog(provider);

    const masked = wrapper.find('input[id^="key-value-"]');
    expect((masked.element as HTMLInputElement).value).toBe("sk-...cdef");
    expect((masked.element as HTMLInputElement).readOnly).toBe(true);

    await buttonByTitle(wrapper, "providers.keyReveal").trigger("click");
    await flushPromises();

    const revealed = wrapper.find('input[id^="key-value-"]');
    expect((revealed.element as HTMLInputElement).value).toBe("sk-full-secret");
    expect((revealed.element as HTMLInputElement).readOnly).toBe(true);

    await wrapper.find("form").trigger("submit");
    await vi.waitFor(() => expect(updateProvider).toHaveBeenCalledTimes(1));
    const [name, payload] = updateProvider.mock.calls[0] as [string, Record<string, unknown>];
    expect(name).toBe("test-provider");
    expect(payload.api_keys).toEqual([{ id: 7, label: "primary", weight: 2, enabled: true }]);
  });

  it("puts an existing key removal behind a restorable tombstone", async () => {
    const provider = makeProvider({
      api_keys: [
        {
          id: 7,
          label: "primary",
          masked_api_key: "sk-...cdef",
          weight: 1,
          enabled: true,
          cooldown: null,
        },
      ],
    });
    const wrapper = await mountDialog(provider);

    await enableMultiKeyMode(wrapper);
    await buttonByTitle(wrapper, "providers.keyRemove").trigger("click");

    expect(wrapper.text()).toContain("providers.keyPendingRemoval");
    expect(wrapper.find('input[id^="key-value-"]').exists()).toBe(false);

    await buttonByText(wrapper, "common.undo").trigger("click");
    expect(wrapper.find('input[id^="key-value-"]').exists()).toBe(true);
  });

  it("creates a keyless provider from an untouched blank row", async () => {
    const wrapper = await mountDialog();
    await wrapper.find("input#name").setValue("keyless");

    await wrapper.find("form").trigger("submit");
    await vi.waitFor(() => expect(createProvider).toHaveBeenCalledTimes(1));

    const payload = createProvider.mock.calls[0][0] as Record<string, unknown>;
    expect(payload.api_key).toBe("");
    expect(payload.api_keys).toBeUndefined();
  });

  it("blocks a touched row without a secret and an invalid weight, then submits inline", async () => {
    const wrapper = await mountDialog();
    await wrapper.find("input#name").setValue("multi");
    await enableMultiKeyMode(wrapper);
    await buttonByText(wrapper, "providers.addKey").trigger("click");
    await nextTick();

    await wrapper.findAll('input[id^="key-label-"]')[0]!.setValue("primary");
    await wrapper.find("form").trigger("submit");
    await vi.waitFor(() => expect(wrapper.text()).toContain("providers.keyValueRequired"));
    expect(createProvider).not.toHaveBeenCalled();

    await wrapper.findAll('input[id^="key-value-"]')[0]!.setValue("sk-new");
    await wrapper.findAll('input[id^="key-weight-"]')[0]!.setValue("-1");
    await wrapper.find("form").trigger("submit");
    await vi.waitFor(() => expect(wrapper.text()).toContain("providers.keyWeightInvalid"));
    expect(createProvider).not.toHaveBeenCalled();

    await wrapper.findAll('input[id^="key-weight-"]')[0]!.setValue("2");
    await wrapper.find("form").trigger("submit");
    await vi.waitFor(() => expect(createProvider).toHaveBeenCalledTimes(1));
    const payload = createProvider.mock.calls[0][0] as Record<string, unknown>;
    expect(payload.api_keys).toEqual([
      { id: null, label: "primary", weight: 2, enabled: true, api_key: "sk-new" },
    ]);
  });

  it("requires one live key before switching multi-key mode off, and saves the pending removal", async () => {
    const provider = makeProvider({
      api_keys: [
        {
          id: 7,
          label: "primary",
          masked_api_key: "sk-...cdef",
          weight: 1,
          enabled: true,
          cooldown: null,
        },
        {
          id: 8,
          label: "backup",
          masked_api_key: "sk-...dcba",
          weight: 1,
          enabled: true,
          cooldown: null,
        },
      ],
    });
    const wrapper = await mountDialog(provider);

    // Existing multi-key providers open in multi-key mode.
    expect(wrapper.findAll('input[id^="key-label-"]')).toHaveLength(2);

    // Two live keys: switching off is refused and the list stays.
    await wrapper.find("#provider-multi-key").trigger("click");
    await nextTick();
    expect(wrapper.findAll('input[id^="key-label-"]')).toHaveLength(2);

    // Tombstone the second key, then switching off collapses to the live key.
    await wrapper.findAll("button[title='providers.keyRemove']")[1]!.trigger("click");
    await wrapper.find("#provider-multi-key").trigger("click");
    await nextTick();

    expect(wrapper.findAll('input[id^="key-label-"]')).toHaveLength(0);
    expect(wrapper.findAll('input[id^="key-value-"]')).toHaveLength(1);
    expect((wrapper.find('input[id^="key-value-"]').element as HTMLInputElement).value).toBe(
      "sk-...cdef"
    );

    // Saving from single-key mode still drops the tombstoned key.
    await wrapper.find("form").trigger("submit");
    await vi.waitFor(() => expect(updateProvider).toHaveBeenCalledTimes(1));
    const [, payload] = updateProvider.mock.calls[0] as [string, Record<string, unknown>];
    expect(payload.api_keys).toEqual([{ id: 7, label: "primary", weight: 1, enabled: true }]);
  });

  it("replaces a single stored key with only the secret changing", async () => {
    const provider = makeProvider({
      api_keys: [
        {
          id: 7,
          label: "primary",
          masked_api_key: "sk-...cdef",
          weight: 2,
          enabled: true,
          cooldown: null,
        },
      ],
    });
    const wrapper = await mountDialog(provider);

    await buttonByTitle(wrapper, "providers.keyRotate").trigger("click");
    const input = wrapper.find('input[id^="key-value-"]');
    await input.setValue("sk-replacement");
    await wrapper.find("form").trigger("submit");
    await vi.waitFor(() => expect(updateProvider).toHaveBeenCalledTimes(1));

    const [, payload] = updateProvider.mock.calls[0] as [string, Record<string, unknown>];
    expect(payload.api_keys).toEqual([
      { id: 7, label: "primary", weight: 2, enabled: true, api_key: "sk-replacement" },
    ]);
  });
});

describe("ProviderDialog quota tab removal", () => {
  it("never renders a Quota tab even for quota-capable provider types and closes after create", async () => {
    const wrapper = await mountDialog(makeProvider({ type: "opencode-go" }));
    expect(wrapper.findAll("button").some((b) => b.text().includes("providers.quotaTab"))).toBe(
      false
    );

    const createWrapper = await mountDialog(null);
    expect(
      createWrapper.findAll("button").some((b) => b.text().includes("providers.quotaTab"))
    ).toBe(false);
  });
});

describe("ProviderDialog unsaved-change guard", () => {
  it("closes immediately when the form is untouched", async () => {
    const wrapper = await mountDialog();
    await buttonByText(wrapper, "common.cancel").trigger("click");

    expect(wrapper.emitted("update:open")).toEqual([[false]]);
    expect(wrapper.find('[data-testid="discard-confirm"]').exists()).toBe(false);
  });

  it("asks before discarding a modified form and closes on confirm", async () => {
    const wrapper = await mountDialog();
    await wrapper.find("input#name").setValue("draft-provider");

    await buttonByText(wrapper, "common.cancel").trigger("click");
    expect(wrapper.emitted("update:open")).toBeUndefined();
    expect(wrapper.find('[data-testid="discard-confirm"]').exists()).toBe(true);

    await wrapper.find('[data-testid="confirm-discard"]').trigger("click");
    expect(wrapper.emitted("update:open")).toEqual([[false]]);
  });
});
