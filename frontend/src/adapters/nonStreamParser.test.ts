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
    expect(out.webSearchCalls[0]?.sources).toEqual([{ url: "", title: "result" }]);
    expect(out.parts.map((p) => p.type)).toEqual(["reasoning", "text", "tool_call", "web_search"]);
    expect(out.usage).toEqual({ promptTokens: 8, completionTokens: 14 });
  });

  it("extracts Responses API web_search_call sources and preserves item order", () => {
    const out = parseNonStreamResponse("/v1/responses", {
      output: [
        { type: "reasoning", summary: [{ type: "summary_text", text: "think" }] },
        { type: "message", content: [{ type: "output_text", text: "Searching." }] },
        {
          type: "web_search_call",
          id: "ws_1",
          status: "completed",
          action: {
            query: "llm proxy",
            sources: [{ url: "https://example.com/a", title: "Doc A" }],
          },
        },
        { type: "message", content: [{ type: "output_text", text: "Done." }] },
      ],
    });
    expect(out.webSearchCalls[0]?.sources).toEqual([
      { url: "https://example.com/a", title: "Doc A" },
    ]);
    expect(out.parts).toEqual([
      { type: "reasoning", text: "think" },
      { type: "text", text: "Searching." },
      { type: "web_search", callId: "ws_1" },
      { type: "text", text: "Done." },
    ]);
  });

  it("marks Anthropic web_search_tool_result_error as failed", () => {
    const out = parseNonStreamResponse("/v1/messages", {
      content: [
        { type: "server_tool_use", id: "srv_err", name: "web_search", input: { query: "q" } },
        {
          type: "web_search_tool_result",
          tool_use_id: "srv_err",
          content: '{"type":"web_search_tool_result_error","error_code":"unavailable"}',
        },
      ],
    });
    expect(out.webSearchCalls[0]?.status).toBe("failed");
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
