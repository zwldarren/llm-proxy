import { mount } from "@vue/test-utils";
import { afterEach, describe, expect, it, vi } from "vitest";
import ChatSettings from "./ChatSettings.vue";
import type { ReasoningEffort, SettingEffect } from "@/adapters/endpointProfiles";

vi.mock("vue-i18n", () => ({
  useI18n: () => ({ t: (key: string) => key }),
}));

const baseProps = () => ({
  open: true,
  endpoint: "/v1/messages",
  effects: [] as SettingEffect[],
  temperature: 0.7,
  temperatureEnabled: false,
  maxTokens: 4096,
  maxTokensEnabled: true,
  topP: 1,
  topPEnabled: false,
  frequencyPenalty: 0.5,
  frequencyPenaltyEnabled: true,
  presencePenalty: 0,
  presencePenaltyEnabled: false,
  systemPrompt: "",
  systemPromptEnabled: false,
  reasoningEffort: "" as ReasoningEffort | "",
  reasoningEffortEnabled: false,
  streamEnabled: true,
  customVariables: [{ key: "model", value: "gpt-4o", type: "string" as const, enabled: true }],
  tools: [{ name: "t", description: "", parameters: "{ bad", enabled: true }],
  webSearch: {
    enabled: false,
    maxUses: null,
    searchContextSize: "medium" as const,
    includeSources: false,
  },
  serverWebSearchEnabled: false,
});

afterEach(() => {
  document.body.innerHTML = "";
});

describe("ChatSettings drawer", () => {
  it("uses an accessible dialog primitive (aria-modal, Escape to close) without opacity-dimmed help text", async () => {
    const wrapper = mount(ChatSettings, {
      props: baseProps(),
      attachTo: document.body,
    });
    await wrapper.vm.$nextTick();
    await new Promise((r) => setTimeout(r, 30));

    const sheet = document.querySelector<HTMLElement>('[data-slot="sheet-content"]');
    expect(sheet).toBeTruthy();
    expect(sheet!.getAttribute("role")).toBe("dialog");
    expect(sheet!.getAttribute("aria-modal")).toBe("true");
    // TTS playback lives on the message read-aloud popover, not in request settings.
    expect(sheet!.textContent).not.toContain("chat.ttsModel");
    // Disabled controls never dim their explanatory copy with opacity-50.
    // Wrapper divs never dim their help copy with an opacity-50 wrapper.
    expect(sheet!.querySelectorAll("div.opacity-50")).toHaveLength(0);
    // Server-disabled warning only appears while web search is switched on.
    expect(sheet!.textContent).not.toContain("chat.webSearchServerDisabledHelp");
    // Custom reserved key and bad tool schema surface inline errors.
    expect(sheet!.querySelectorAll('[role="alert"]').length).toBe(2);

    document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
    await new Promise((r) => setTimeout(r, 20));
    expect(wrapper.emitted("update:open")?.some((args) => args[0] === false)).toBe(true);
    wrapper.unmount();
  });

  it("renders named chips for ignored settings instead of only a count", async () => {
    const props = baseProps();
    props.effects = [
      {
        id: "frequencyPenalty",
        status: "ignored",
        fields: [],
        isDefault: false,
      },
      {
        id: "customParams",
        key: "model",
        status: "rejected",
        fields: [],
        isDefault: false,
      },
    ];
    const wrapper = mount(ChatSettings, { props, attachTo: document.body });
    await new Promise((r) => setTimeout(r, 30));

    const sheet = document.querySelector<HTMLElement>('[data-slot="sheet-content"]')!;
    const chip = Array.from(sheet.querySelectorAll("button")).find(
      (b) => b.textContent?.trim() === "chat.frequencyPenalty"
    );
    expect(chip).toBeTruthy();
    expect(sheet.textContent).toContain("chat.endpointSwitchIgnored");
    chip!.click();
    await new Promise((r) => setTimeout(r, 20));

    wrapper.unmount();
  });
});
