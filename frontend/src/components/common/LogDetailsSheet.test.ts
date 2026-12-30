import { mount } from "@vue/test-utils";
import { describe, expect, it } from "vitest";
import { TooltipProvider } from "@/components/ui/tooltip";
import LogCollapsibleRow from "@/components/common/LogCollapsibleRow.vue";
import LogHeadersRow from "@/components/common/LogHeadersRow.vue";
import LogRequestTools from "@/components/common/LogRequestTools.vue";
import LogRequestView from "@/components/common/LogRequestView.vue";
import LogResponseView from "@/components/common/LogResponseView.vue";
import LogTextBlock from "@/components/common/LogTextBlock.vue";
import i18n from "@/i18n";
import type { LogRead } from "@/types/schemas";
import type { RequestToolInfo } from "@/utils/logRequestParser";

function mountWithTooltip(
  component: object,
  props: Record<string, unknown>,
  slots?: Record<string, string>
) {
  return mount(
    {
      components: { TooltipProvider, Target: component },
      template: `<TooltipProvider><Target v-bind="targetProps" /></TooltipProvider>`,
      data: () => ({ targetProps: props }),
    },
    {
      global: { plugins: [i18n] },
      slots,
    }
  );
}

describe("Log details UX primitives", () => {
  it("applies buttonClass to the CollapsibleTrigger in LogCollapsibleRow", () => {
    const wrapper = mount(LogCollapsibleRow, {
      props: {
        open: false,
        buttonClass: "px-3 py-2.5 hover:bg-muted/20",
      },
      slots: {
        header: "<span>System</span>",
        default: "<p>Body</p>",
      },
      global: { plugins: [i18n] },
    });

    const trigger = wrapper.find("button");
    expect(trigger.exists()).toBe(true);
    expect(trigger.classes()).toContain("px-3");
    expect(trigger.classes()).toContain("py-2.5");
  });

  it("wraps prose cleanly and offers a copy button for non-truncated text in LogTextBlock", () => {
    const wrapper = mountWithTooltip(LogTextBlock, {
      text: "Hello world from assistant response",
    });

    const textEl = wrapper.find(".whitespace-pre-wrap");
    expect(textEl.classes()).toContain("break-words");
    expect(textEl.classes()).not.toContain("break-all");

    const copyBtn = wrapper.find("button");
    expect(copyBtn.exists()).toBe(true);
  });

  it("auto-collapses LogRequestTools when more than 3 tools are offered and expands on click", async () => {
    const tools: RequestToolInfo[] = Array.from({ length: 5 }, (_, idx) => ({
      name: `tool_${idx + 1}`,
      kind: "function",
      description: `Tool description ${idx + 1}`,
    }));

    const wrapper = mount(LogRequestTools, {
      props: { tools, toolChoice: "auto" },
      global: { plugins: [i18n] },
    });

    // Collapsed by default for >3 tools so messages remain visible first
    expect(wrapper.text()).toContain("(5)");
    expect(wrapper.text()).not.toContain("tool_1");

    // Clicking the section toggle expands the tool list
    await wrapper.find("button").trigger("click");
    expect(wrapper.text()).toContain("tool_1");
    expect(wrapper.text()).toContain("tool_5");
  });

  it("renders HTTP headers as a collapsed row in LogHeadersRow and expands on click", async () => {
    const wrapper = mountWithTooltip(LogHeadersRow, {
      title: "Request Headers",
      headers: {
        "x-request-id": "req_123",
        "content-type": "application/json",
      },
      resetKey: "req_123",
    });

    expect(wrapper.text()).toContain("Request Headers");
    expect(wrapper.text()).toContain("(2)");
    expect(wrapper.text()).not.toContain("application/json");

    await wrapper.find("button").trigger("click");
    expect(wrapper.text()).toContain("content-type");
    expect(wrapper.text()).toContain("application/json");
    expect(wrapper.text()).toContain("x-request-id");
    expect(wrapper.text()).toContain("req_123");
  });

  it("uses uniform message collapsing, exposes headers, and filters messages in LogRequestView", async () => {
    const log = {
      request_id: "req-uniform-1",
      request_headers: { "x-trace-key": "trace-abc" },
      request_body: {
        model: "gpt-5",
        messages: [
          { role: "user", content: "First short message" },
          { role: "assistant", content: "Second short reply" },
          { role: "user", content: "Third turn about billing" },
          { role: "assistant", content: "Latest final turn" },
        ],
      },
    } as unknown as LogRead;

    const wrapper = mountWithTooltip(LogRequestView, { log });

    // Formatted mode exposes collapsible Request Headers
    expect(wrapper.text()).toContain("(1)");

    // Uniform rule: only the last message is expanded by default, regardless of short length
    expect(wrapper.text()).toContain("Latest final turn");
    const msgButtons = wrapper.findAll("button[aria-expanded]");
    const expandedCount = msgButtons.filter((b) => b.attributes("aria-expanded") === "true").length;
    expect(expandedCount).toBe(1);

    // Filter input appears for >3 messages and narrows visible turns
    const filterInput = wrapper.find("input[type='text']");
    expect(filterInput.exists()).toBe(true);
    await filterInput.setValue("billing");
    expect(wrapper.text()).toContain("1 / 4");
    expect(wrapper.text()).toContain("Third turn about billing");
  });

  it("collapses multi-item responses uniformly and toggles tool calls with Expand All in LogResponseView", async () => {
    const log = {
      request_id: "resp-uniform-1",
      response_headers: { "x-ratelimit-remaining": "42" },
      response_body: {
        id: "msg_1",
        type: "message",
        role: "assistant",
        model: "claude-sonnet-4-5",
        content: [
          { type: "thinking", thinking: "Short thought" },
          { type: "tool_use", id: "toolu_1", name: "get_weather", input: { city: "Tokyo" } },
          { type: "text", text: "Short final text" },
        ],
        stop_reason: "tool_use",
      },
    } as unknown as LogRead;

    const wrapper = mountWithTooltip(LogResponseView, { log });

    // Formatted mode exposes collapsible Response Headers
    expect(wrapper.text()).toContain("(1)");

    // Multi-item response starts uniformly collapsed (thinking, tool_call, text all closed)
    const itemButtons = () =>
      wrapper
        .findAll("button[aria-expanded]")
        .filter((b) => !b.text().includes("Headers") && !b.text().includes("响应头"));
    expect(itemButtons().length).toBe(3);
    expect(itemButtons().every((b) => b.attributes("aria-expanded") === "false")).toBe(true);

    // Expand all opens EVERY item, including the tool call card
    const expandBtn = wrapper
      .findAll("button")
      .find((b) => b.text().trim() === i18n.global.t("logs.expandAll"));
    expect(expandBtn).toBeDefined();
    await expandBtn!.trigger("click");
    expect(itemButtons().every((b) => b.attributes("aria-expanded") === "true")).toBe(true);

    // Collapse all closes EVERY item again
    const collapseBtn = wrapper
      .findAll("button")
      .find((b) => b.text().trim() === i18n.global.t("logs.collapseAll"));
    expect(collapseBtn).toBeDefined();
    await collapseBtn!.trigger("click");
    expect(itemButtons().every((b) => b.attributes("aria-expanded") === "false")).toBe(true);
  });

  it("renders a structured error envelope in Formatted mode instead of an unparseable notice", async () => {
    const body = JSON.stringify({
      error: { type: "upstream_error", message: "Upstream rate limit exceeded for OpenAI" },
    });
    const log = {
      request_id: "err-429",
      status_code: 429,
      response_headers: { "content-type": "application/json" },
      response_body: body,
    } as unknown as LogRead;

    const wrapper = mount(
      {
        components: { TooltipProvider, Target: LogResponseView },
        template: `<TooltipProvider><Target v-bind="targetProps" /></TooltipProvider>`,
        data: () => ({ targetProps: { log } }),
      },
      {
        global: {
          plugins: [i18n],
          stubs: {
            JsonViewer: {
              props: ["data"],
              template: `<pre class="json-stub">{{ JSON.stringify(data) }}</pre>`,
            },
          },
        },
      }
    );

    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(wrapper.text()).toContain("Upstream rate limit exceeded for OpenAI");
    expect(wrapper.text()).toContain("upstream_error");
    expect(wrapper.text()).not.toContain(i18n.global.t("logs.noResponseBody"));
  });
});
