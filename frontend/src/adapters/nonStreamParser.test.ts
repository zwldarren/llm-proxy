import { describe, expect, it } from "vitest";
import { parseNonStreamResponse } from "./nonStreamParser";

describe("parseNonStreamResponse", () => {
  it("parses OpenAI chat completion content, reasoning, tool_calls and usage", () => {
    const out = parseNonStreamResponse("/v1/chat/completions", {
      choices: [
        {
          message: {
            role: "assistant",
            content: "Hello world",
            reasoning_content: "thinking steps",
            tool_calls: [
              { id: "c1", type: "function", function: { name: "f", arguments: '{"a":1}' } },
            ],
          },
        },
      ],
      usage: {
        prompt_tokens: 10,
        completion_tokens: 5,
        prompt_tokens_details: { cached_tokens: 4 },
      },
    });
    expect(out.text).toBe("Hello world");
    expect(out.reasoning).toBe("thinking steps");
    expect(out.toolCalls).toHaveLength(1);
    expect(out.toolCalls[0]).toEqual({
      id: "c1",
      type: "function",
      function: { name: "f", arguments: '{"a":1}' },
    });
    expect(out.usage).toEqual({ promptTokens: 10, completionTokens: 5, cachedTokens: 4 });
  });

  it("parses Anthropic blocks and pairs web search results with server_tool_use", () => {
    const out = parseNonStreamResponse("/v1/messages", {
      content: [
        { type: "thinking", thinking: "ponder" },
        { type: "text", text: "Answer text" },
        { type: "tool_use", id: "toolu_1", name: "get_current_weather", input: { location: "SF" } },
        {
          type: "server_tool_use",
          id: "srv_1",
          name: "web_search",
          input: { query: "proxy news" },
        },
        { type: "web_search_tool_result", tool_use_id: "srv_1", content: [{ title: "result" }] },
      ],
      usage: { input_tokens: 8, output_tokens: 14 },
    });
    expect(out.text).toBe("Answer text");
    expect(out.reasoning).toBe("ponder");
    expect(out.toolCalls[0]?.function).toEqual({
      name: "get_current_weather",
      arguments: '{"location":"SF"}',
    });
    expect(out.webSearchCalls).toHaveLength(1);
    expect(out.webSearchCalls[0]?.status).toBe("completed");
    expect(out.webSearchCalls[0]?.result).toEqual([{ title: "result" }]);
    expect(out.usage).toEqual({ promptTokens: 8, completionTokens: 14 });
  });

  it("parses Responses API message, reasoning summary and function_call items", () => {
    const out = parseNonStreamResponse("/v1/responses", {
      output: [
        { type: "reasoning", summary: [{ type: "summary_text", text: "short summary" }] },
        {
          type: "message",
          content: [
            { type: "output_text", text: "Part A" },
            { type: "output_text", text: "Part B" },
          ],
        },
        { type: "function_call", call_id: "call_9", name: "lookup", arguments: '{"q":"x"}' },
      ],
      usage: { input_tokens: 20, output_tokens: 7, input_tokens_details: { cached_tokens: 3 } },
    });
    expect(out.text).toBe("Part A\nPart B");
    expect(out.reasoning).toBe("short summary");
    expect(out.toolCalls).toEqual([
      { id: "call_9", type: "function", function: { name: "lookup", arguments: '{"q":"x"}' } },
    ]);
    expect(out.usage).toEqual({ promptTokens: 20, completionTokens: 7, cachedTokens: 3 });
  });
});
