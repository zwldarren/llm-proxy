import { mount } from "@vue/test-utils";
import { nextTick, ref } from "vue";
import type * as VueI18n from "vue-i18n";
import { afterEach, describe, expect, it, vi } from "vitest";
import { TooltipProvider } from "@/components/ui/tooltip";
import ChatMessage from "./ChatMessage.vue";

function mountMessage(message: { role: string; content: string }) {
  return mount({
    components: { ChatMessage, TooltipProvider },
    setup: () => ({ message }),
    template: `<TooltipProvider><ChatMessage :message="message" /></TooltipProvider>`,
  });
}

vi.mock("vue-i18n", async (importOriginal) => {
  const actual = await importOriginal<typeof VueI18n>();
  return {
    ...actual,
    useI18n: () => ({
      t: (key: string) => key,
      locale: ref("en"),
    }),
  };
});

vi.mock("@/stores/chat", () => ({
  useChatStore: () => ({
    isLoading: false,
    messages: [],
    currentlyPlayingId: null,
  }),
}));

vi.mock("@/stores/models", () => ({
  useModelStore: () => ({ models: [] }),
}));

afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("ChatMessage", () => {
  it("rejects unsafe fence info and escapes fenced code", () => {
    const wrapper = mountMessage({
      role: "assistant",
      content: '```js" onmouseover="alert(1)\n<img src=x onerror="alert(1)">\n```',
    });

    expect(wrapper.get("code").classes()).toContain("language-code");
    expect(wrapper.get("code").html()).toContain('&lt;img src=x onerror="alert(1)"&gt;');
    expect(wrapper.html()).not.toContain('<img src="x"');
    wrapper.unmount();
  });

  it("shows code-copy feedback until the copied window elapses", async () => {
    Object.defineProperty(document, "execCommand", {
      value: vi.fn(() => true),
      configurable: true,
    });
    vi.useFakeTimers();
    const wrapper = mountMessage({
      role: "assistant",
      content: "```ts\nconst value = 1;\n```",
    });

    const messageWrapper = wrapper.findComponent(ChatMessage);
    const setupState: unknown = Reflect.get(messageWrapper.vm.$, "setupState");
    if (
      typeof setupState !== "object" ||
      setupState === null ||
      !("handleCodeCopy" in setupState) ||
      typeof setupState.handleCodeCopy !== "function"
    ) {
      throw new Error("ChatMessage setup does not expose handleCodeCopy");
    }

    const button = messageWrapper.get(".code-copy-btn");
    const codeBlock = document.createElement("div");
    codeBlock.className = "code-block-wrapper";
    const code = document.createElement("code");
    code.textContent = "const value = 1;";
    codeBlock.append(button.element, code);
    await setupState.handleCodeCopy(button.element);

    expect(button.get(".copy-icon").classes()).toContain("hidden");
    expect(button.get(".check-icon").classes()).not.toContain("hidden");
    expect(button.get(".copy-text").text()).toBe("common.copied");

    await vi.advanceTimersByTimeAsync(2000);
    await nextTick();

    expect(button.get(".copy-icon").classes()).not.toContain("hidden");
    expect(button.get(".check-icon").classes()).toContain("hidden");
    expect(button.get(".copy-text").text()).toBe("common.copy");
    wrapper.unmount();
  });

  it("keeps search trace and tool call expansion state independent", async () => {
    const wrapper = mount({
      components: { ChatMessage, TooltipProvider },
      setup: () => ({
        msg: {
          role: "assistant",
          content: "# Heading inside reply",
          tool_calls: [{ id: "t1", type: "function", function: { name: "fn", arguments: "{}" } }],
          web_search_calls: [
            { id: "s1", type: "web_search_call", query: "proxy routes", status: "completed" },
          ],
        },
      }),
      template: `<TooltipProvider><ChatMessage :message="msg" /></TooltipProvider>`,
    });

    // Process timeline starts collapsed by default.
    const summaryBtn = wrapper.get('[data-test="process-summary-toggle"]');
    expect(summaryBtn.attributes("aria-expanded")).toBe("false");
    expect(wrapper.find('[data-test="process-timeline"]').exists()).toBe(false);
    await summaryBtn.trigger("click");

    const searchBtn = wrapper.findAll("button").find((b) => b.text().includes("chat.webSearch"))!;
    const toolBtn = wrapper.findAll("button").find((b) => b.text().startsWith("chat.toolCalls"))!;
    expect(searchBtn.attributes("aria-expanded")).toBe("false");
    expect(toolBtn.attributes("aria-expanded")).toBe("false");

    await searchBtn.trigger("click");
    expect(searchBtn.attributes("aria-expanded")).toBe("true");
    expect(toolBtn.attributes("aria-expanded")).toBe("false");
    wrapper.unmount();
  });

  it("renders legacy messages with reasoning_content and no parts without TDZ errors", async () => {
    const wrapper = mount({
      components: { ChatMessage, TooltipProvider },
      setup: () => ({
        msg: {
          role: "assistant",
          content: "Legacy final reply.",
          reasoning_content: "Legacy thinking trace",
          web_search_calls: [
            {
              id: "legacy-ws",
              query: "legacy query",
              status: "completed",
              sources: [{ url: "https://example.com/legacy", title: "Legacy Source" }],
            },
          ],
        },
      }),
      template: `<TooltipProvider><ChatMessage :message="msg" /></TooltipProvider>`,
    });

    const summaryBtn = wrapper.get('[data-test="process-summary-toggle"]');
    expect(summaryBtn.attributes("aria-expanded")).toBe("false");
    expect(wrapper.html()).toContain("Legacy final reply.");
    expect(wrapper.get('[data-test="web-search-sources-strip"] a').attributes("href")).toBe(
      "https://example.com/legacy"
    );

    await summaryBtn.trigger("click");
    expect(wrapper.get('[data-test="process-timeline"]').text()).toContain("chat.reasoningTrace");
    expect(wrapper.get('[data-test="process-timeline"]').text()).toContain("legacy query");
    wrapper.unmount();
  });

  it("renders no outer focus-within ring frame on the message container", () => {
    const wrapper = mountMessage({ role: "assistant", content: "Clean frameless reply" });
    const root = wrapper.find('[role="group"]');
    expect(root.classes()).not.toContain("focus-within:ring-1");
    expect(root.classes()).not.toContain("focus-within:ring-border/50");
    wrapper.unmount();
  });

  it("renders chronological interleaved parts with safe search sources, fetches, and errors", async () => {
    const wrapper = mount({
      components: { ChatMessage, TooltipProvider },
      setup: () => ({
        msg: {
          role: "assistant",
          content: "Checking latest updates.\n\nFinal summary.",
          reasoning_content: "Plan the search",
          web_search_calls: [
            {
              id: "ws-1",
              query: "latest proxy release",
              status: "completed",
              kind: "search",
              sources: [
                { url: "https://example.com/release", title: "Release Notes" },
                { url: "javascript:alert(1)", title: "Unsafe" },
              ],
            },
            {
              id: "wf-1",
              query: "https://example.com/release",
              status: "completed",
              kind: "fetch",
              sources: [{ url: "https://example.com/release", title: "Release Notes" }],
            },
            {
              id: "ws-2",
              query: "broken query",
              status: "failed",
              result: { error_code: "timeout", error_message: "Search backend timed out" },
            },
          ],
          parts: [
            { type: "reasoning", text: "Plan the search" },
            { type: "text", text: "Checking latest updates." },
            { type: "web_search", callId: "ws-1" },
            { type: "web_search", callId: "wf-1" },
            { type: "web_search", callId: "ws-2" },
            { type: "text", text: "Final summary." },
          ],
        },
      }),
      template: `<TooltipProvider><ChatMessage :message="msg" /></TooltipProvider>`,
    });

    // Summary toggle stays collapsed by default and surfaces failed count.
    const summaryBtn = wrapper.get('[data-test="process-summary-toggle"]');
    expect(summaryBtn.attributes("aria-expanded")).toBe("false");
    expect(summaryBtn.text()).toContain("chat.processFailedCount");
    expect(summaryBtn.text()).toContain("chat.processFetchCount");

    await summaryBtn.trigger("click");
    const timelineText = wrapper.get('[data-test="process-timeline"]').text();
    expect(timelineText.indexOf("chat.reasoningTrace")).toBeLessThan(
      timelineText.indexOf("Checking latest updates.")
    );
    expect(timelineText.indexOf("Checking latest updates.")).toBeLessThan(
      timelineText.indexOf("latest proxy release")
    );
    expect(timelineText.indexOf("latest proxy release")).toBeLessThan(
      timelineText.indexOf("chat.webFetch")
    );
    expect(timelineText.indexOf("chat.webFetch")).toBeLessThan(
      timelineText.indexOf("broken query")
    );

    // Failed search auto-expands with its error detail inside the timeline.
    const errorBox = wrapper.get('[data-test="web-search-error"]');
    expect(errorBox.text()).toContain("timeout");
    expect(errorBox.text()).toContain("Search backend timed out");

    // Expand completed search and confirm safe link renders while javascript: is dropped.
    const searchSteps = wrapper.findAll('[data-test="web-search-step"]');
    await searchSteps[0]!.get("button").trigger("click");
    const links = searchSteps[0]!.findAll('[data-test="web-search-results"] a');
    expect(links).toHaveLength(1);
    expect(links[0]!.attributes("href")).toBe("https://example.com/release");
    expect(links[0]!.text()).toContain("Release Notes");

    // Summary strip deduplicates sources across search and fetch below the final answer.
    const stripLinks = wrapper.findAll('[data-test="web-search-sources-strip"] a');
    expect(stripLinks).toHaveLength(1);
    expect(stripLinks[0]!.attributes("href")).toBe("https://example.com/release");
    expect(wrapper.html()).toContain("Final summary.");
    wrapper.unmount();
  });
});
