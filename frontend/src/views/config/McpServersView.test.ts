import { flushPromises, mount } from "@vue/test-utils";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { ref } from "vue";
import type { McpServerRead } from "@/types/schemas";

vi.mock("vue-sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));
vi.mock("@/components/common/PageHeader.vue", () => ({
  default: { template: "<div><slot name='actions' /></div>" },
}));
vi.mock("@/components/layout/AppLayout.vue", () => ({
  default: { name: "AppLayout", template: "<div><slot name='header' /><slot /></div>" },
}));
vi.mock("@/components/ui/sheet", () => ({
  Sheet: { inheritAttrs: false, template: "<div><slot /></div>" },
  SheetContent: { inheritAttrs: false, template: "<div><slot /></div>" },
  SheetHeader: {
    inheritAttrs: false,
    template: "<div><slot name='title' /><slot name='description' /></div>",
  },
  SheetFooter: { inheritAttrs: false, template: "<div><slot /></div>" },
}));
vi.mock("@/components/ui/select", () => ({
  Select: { inheritAttrs: false, template: "<div><slot /></div>" },
  SelectContent: { inheritAttrs: false, template: "<div><slot /></div>" },
  SelectItem: { inheritAttrs: false, props: ["value"], template: "<div><slot /></div>" },
  SelectTrigger: { inheritAttrs: false, template: "<button type='button'><slot /></button>" },
  SelectValue: { inheritAttrs: false, template: "<span />" },
}));
vi.mock("@/components/mcp/McpServerTable.vue", () => ({
  default: {
    props: ["servers"],
    template:
      "<div><button v-for='s in servers' :key='s.name' class='row-edit' @click=\"$emit('edit', s)\">{{ s.name }}</button></div>",
  },
}));
vi.mock("@/components/mcp/McpServerList.vue", () => ({ default: { template: "<div />" } }));
vi.mock("@/components/mcp/McpPolicyNotice.vue", () => ({
  default: {
    emits: ["navigate"],
    template:
      "<button type='button' data-testid='policy-link' @click=\"$emit('navigate')\">open policy</button>",
  },
}));

const createMcpServer = vi.fn();
const updateMcpServer = vi.fn();
vi.mock("@/stores/mcpServers", () => ({
  useMcpServerStore: () => ({
    mcpServers: [
      {
        id: 1,
        name: "existing",
        type: "stdio",
        command: "npx",
        args: [],
        enabled: true,
        created_at: "2026-01-01T00:00:00Z",
        updated_at: "2026-01-01T00:00:00Z",
      },
    ] as McpServerRead[],
    loading: false,
    ready: true,
    mcpServerCapabilities: {},
    capabilitiesFailed: {},
    fetchMcpServers: vi.fn().mockResolvedValue([]),
    getMcpServerStatus: vi.fn().mockResolvedValue({ name: "existing", status: "stopped" }),
    getMcpServerCapabilities: vi.fn().mockResolvedValue({ tools: [], prompts: [], resources: [] }),
    setCapabilities: vi.fn(),
    setCapabilitiesFailed: vi.fn(),
    removeCapabilities: vi.fn(),
    createMcpServer: (...args: unknown[]) => createMcpServer(...args),
    updateMcpServer: (...args: unknown[]) => updateMcpServer(...args),
  }),
}));
vi.mock("@/stores/settings", () => ({
  useSettingsStore: () => ({
    mcpSecurityConfig: ref({
      allowed_commands: ["npx"],
      blocked_commands: [],
      allowed_env_keys: [],
    }).value,
    fetchMcpSecurity: vi.fn().mockResolvedValue({}),
  }),
}));

import { createI18n } from "vue-i18n";
import en from "@/i18n/en";
const i18n = createI18n({
  legacy: true,
  locale: "en",
  missingWarn: false,
  fallbackWarn: false,
  messages: { en },
});
import McpServersView from "./McpServersView.vue";

function buttonByText(wrapper: ReturnType<typeof mount>, text: string) {
  const found = wrapper.findAll("button").find((b) => b.text().includes(text));
  if (!found) throw new Error(`missing button ${text}`);
  return found;
}

describe("McpServersView draft persistence and validation (F23/F24)", () => {
  beforeEach(() => {
    sessionStorage.clear();
    vi.clearAllMocks();
  });

  it("validates inline and focuses the first invalid field without saving", async () => {
    const wrapper = mount(McpServersView, {
      attachTo: document.body,
      global: {
        plugins: [i18n],
        stubs: { AppLayout: { template: "<main><slot name='header' /><slot /></main>" } },
      },
    });
    await flushPromises();
    await buttonByText(wrapper, en.mcpServers.addServer).trigger("click");
    await wrapper.vm.$nextTick();

    await buttonByText(wrapper, en.common.save).trigger("click");
    await flushPromises();

    const nameInput = wrapper.find("#mcp-name");
    expect(nameInput.attributes("aria-invalid")).toBe("true");
    expect(wrapper.find("#mcp-name-error").attributes("role")).toBe("alert");
    expect(document.activeElement?.id).toBe("mcp-name");
    expect(createMcpServer).not.toHaveBeenCalled();
    wrapper.unmount();
  });

  it("persists the draft on policy navigation and restores it on next open", async () => {
    const wrapper = mount(McpServersView, {
      attachTo: document.body,
      global: {
        plugins: [i18n],
        stubs: { AppLayout: { template: "<main><slot name='header' /><slot /></main>" } },
      },
    });
    await flushPromises();
    await buttonByText(wrapper, en.mcpServers.addServer).trigger("click");
    await wrapper.find("#mcp-name").setValue("my-server");
    await wrapper.find("#command").setValue("python3");

    await wrapper.find('[data-testid="policy-link"]').trigger("click");
    // Unmount simulates leaving the route for Settings.
    wrapper.unmount();

    const reopened = mount(McpServersView, {
      attachTo: document.body,
      global: {
        plugins: [i18n],
        stubs: { AppLayout: { template: "<main><slot name='header' /><slot /></main>" } },
      },
    });
    await flushPromises();
    await buttonByText(reopened, en.mcpServers.addServer).trigger("click");
    await reopened.vm.$nextTick();

    expect((reopened.find("#mcp-name").element as HTMLInputElement).value).toBe("my-server");
    expect((reopened.find("#command").element as HTMLInputElement).value).toBe("python3");
    expect(reopened.text()).toContain(en.mcpServers.draftRestored);
    reopened.unmount();
  });

  it("clears the stored draft on explicit cancel", async () => {
    const wrapper = mount(McpServersView, {
      attachTo: document.body,
      global: {
        plugins: [i18n],
        stubs: { AppLayout: { template: "<main><slot name='header' /><slot /></main>" } },
      },
    });
    await flushPromises();
    await buttonByText(wrapper, en.mcpServers.addServer).trigger("click");
    await wrapper.find("#mcp-name").setValue("temporary");
    await wrapper.find('[data-testid="policy-link"]').trigger("click");
    expect(sessionStorage.getItem("mcp-server-draft:create")).not.toBeNull();

    await buttonByText(wrapper, en.common.cancel).trigger("click");
    expect(sessionStorage.getItem("mcp-server-draft:create")).toBeNull();
    wrapper.unmount();
  });
});
