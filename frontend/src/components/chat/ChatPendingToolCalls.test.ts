import { mount } from "@vue/test-utils";
import { describe, expect, it, vi } from "vitest";
import ChatPendingToolCalls from "./ChatPendingToolCalls.vue";
import type { ToolCall } from "@/types/schemas";

vi.mock("vue-i18n", () => ({
  useI18n: () => ({ t: (key: string) => key }),
}));

const tc: ToolCall = {
  id: "call_123",
  type: "function",
  function: { name: "get_current_weather", arguments: '{"location":"SF"}' },
};

describe("ChatPendingToolCalls", () => {
  it("labels the call identifier as Tool call ID, not Request ID", () => {
    const wrapper = mount(ChatPendingToolCalls, {
      props: {
        pendingToolCalls: [tc],
        toolOutputs: { call_123: "" },
      },
    });
    expect(wrapper.text()).toContain("chat.toolCallIdLabel");
    expect(wrapper.text()).toContain("call_123");
    expect(wrapper.text()).not.toContain("logs.requestId");
    wrapper.unmount();
  });

  it("allows blank output to submit, but blocks invalid JSON with inline alert", async () => {
    const wrapper = mount(ChatPendingToolCalls, {
      props: {
        pendingToolCalls: [tc],
        toolOutputs: { call_123: "" },
      },
    });
    const buttons = wrapper.findAll("button");
    const submit = buttons.at(-1)!;
    const cancel = buttons.at(-2)!;

    expect(submit.attributes("disabled")).toBeUndefined();
    await submit.trigger("click");
    expect(wrapper.emitted("submit")).toHaveLength(1);

    await wrapper.get("textarea").setValue("{ not json");
    await wrapper.setProps({ toolOutputs: { call_123: "{ not json" } });
    expect(wrapper.get("textarea").attributes("aria-invalid")).toBe("true");
    expect(wrapper.get('[role="alert"]').text()).toBe("chat.toolOutputInvalidJson");
    expect(submit.attributes("disabled")).toBeDefined();

    await submit.trigger("click");
    expect(wrapper.emitted("submit")).toHaveLength(1);

    await cancel.trigger("click");
    expect(wrapper.emitted("cancel")).toHaveLength(1);
    wrapper.unmount();
  });
});
