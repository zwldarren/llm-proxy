import type { TokenUsageSummary } from "./types";
import type { ToolCall, WebSearchCall } from "@/types/schemas";

export interface NonStreamParsedResponse {
  text: string;
  reasoning: string;
  toolCalls: ToolCall[];
  webSearchCalls: WebSearchCall[];
  usage: TokenUsageSummary;
}

const asRecord = (value: unknown): Record<string, unknown> | null =>
  typeof value === "object" && value !== null ? (value as Record<string, unknown>) : null;

const asArray = (value: unknown): unknown[] => (Array.isArray(value) ? value : []);

const str = (value: unknown): string => (typeof value === "string" ? value : "");

const num = (value: unknown): number | undefined =>
  typeof value === "number" && Number.isFinite(value) ? value : undefined;

/**
 * Convert a non-streaming `/v1/*` JSON response into the same transcript shape
 * produced by the streaming adapters so downstream UI (markdown, tool forms,
 * run telemetry) needs no special non-stream branch.
 */
export function parseNonStreamResponse(
  endpoint: string,
  body: Record<string, unknown>
): NonStreamParsedResponse {
  if (endpoint === "/v1/messages") return parseAnthropic(body);
  if (endpoint === "/v1/responses") return parseResponses(body);
  return parseOpenAIChat(body);
}

function parseAnthropic(body: Record<string, unknown>): NonStreamParsedResponse {
  const texts: string[] = [];
  const reasoning: string[] = [];
  const toolCalls: ToolCall[] = [];
  const webSearchCalls: WebSearchCall[] = [];

  for (const raw of asArray(body.content)) {
    const block = asRecord(raw);
    if (!block) continue;
    if (block.type === "text") {
      texts.push(str(block.text));
    } else if (block.type === "thinking") {
      reasoning.push(str(block.thinking));
    } else if (block.type === "tool_use") {
      toolCalls.push({
        id: str(block.id) || `tool_${toolCalls.length}`,
        type: "function",
        function: {
          name: str(block.name),
          arguments: JSON.stringify(block.input ?? {}),
        },
      });
    } else if (block.type === "server_tool_use" && block.name === "web_search") {
      const input = asRecord(block.input);
      webSearchCalls.push({
        id: str(block.id),
        query: str(input?.query),
        status: "in_progress",
      });
    } else if (block.type === "web_search_tool_result") {
      const call = webSearchCalls.find((c) => c.id === block.tool_use_id);
      if (call) {
        call.result = block.content;
        call.status = "completed";
      }
    }
  }

  for (const call of webSearchCalls) {
    if (call.status === "in_progress") call.status = "completed";
  }

  const usageRaw = asRecord(body.usage);
  const promptTokens = num(usageRaw?.input_tokens);
  const completionTokens = num(usageRaw?.output_tokens);
  const cacheRead = num(usageRaw?.cache_read_input_tokens);
  return {
    text: texts.filter(Boolean).join("\n"),
    reasoning: reasoning.filter(Boolean).join("\n"),
    toolCalls,
    webSearchCalls,
    usage: {
      ...(promptTokens !== undefined ? { promptTokens } : {}),
      ...(completionTokens !== undefined ? { completionTokens } : {}),
      ...(cacheRead !== undefined ? { cachedTokens: cacheRead } : {}),
    },
  };
}

function parseResponses(body: Record<string, unknown>): NonStreamParsedResponse {
  const texts: string[] = [];
  const reasoning: string[] = [];
  const toolCalls: ToolCall[] = [];
  const webSearchCalls: WebSearchCall[] = [];

  for (const raw of asArray(body.output)) {
    const item = asRecord(raw);
    if (!item) continue;
    if (item.type === "message") {
      const content = item.content;
      if (typeof content === "string") texts.push(content);
      for (const partRaw of asArray(content)) {
        const part = asRecord(partRaw);
        if (!part) continue;
        if (part.type === "output_text" || part.type === "text") texts.push(str(part.text));
      }
    } else if (item.type === "reasoning") {
      const summaryTexts: string[] = [];
      for (const sRaw of asArray(item.summary)) {
        const s = asRecord(sRaw);
        const t = str(s?.text);
        if (t) summaryTexts.push(t);
      }
      if (summaryTexts.length) reasoning.push(summaryTexts.join("\n"));
    } else if (item.type === "function_call") {
      toolCalls.push({
        id: str(item.call_id) || str(item.id) || `tool_${toolCalls.length}`,
        type: "function",
        function: {
          name: str(item.name),
          arguments: str(item.arguments) || "{}",
        },
      });
    } else if (item.type === "web_search_call") {
      const action = asRecord(item.action);
      webSearchCalls.push({
        id: str(item.id) || `ws_${webSearchCalls.length}`,
        query: str(action?.query),
        status: item.status === "failed" ? "failed" : "completed",
        ...(item.action !== undefined ? { result: item.action } : {}),
      });
    }
  }

  const usageRaw = asRecord(body.usage);
  const inputDetails = asRecord(usageRaw?.input_tokens_details);
  const promptTokens = num(usageRaw?.input_tokens);
  const completionTokens = num(usageRaw?.output_tokens);
  const cachedTokens = num(inputDetails?.cached_tokens);
  return {
    text: texts.filter(Boolean).join("\n"),
    reasoning: reasoning.filter(Boolean).join("\n"),
    toolCalls,
    webSearchCalls,
    usage: {
      ...(promptTokens !== undefined ? { promptTokens } : {}),
      ...(completionTokens !== undefined ? { completionTokens } : {}),
      ...(cachedTokens !== undefined ? { cachedTokens } : {}),
    },
  };
}

function parseOpenAIChat(body: Record<string, unknown>): NonStreamParsedResponse {
  const first = asRecord(asArray(body.choices)[0]);
  const message = asRecord(first?.message);
  const texts: string[] = [];
  const rawContent = message?.content;
  if (typeof rawContent === "string") texts.push(rawContent);
  else {
    for (const partRaw of asArray(rawContent)) {
      const part = asRecord(partRaw);
      if (part) texts.push(str(part.text));
    }
  }

  const reasoning = str(message?.reasoning_content) || str(message?.reasoning);
  const toolCalls: ToolCall[] = [];
  for (const tcRaw of asArray(message?.tool_calls)) {
    const tc = asRecord(tcRaw);
    const fn = asRecord(tc?.function);
    if (!tc || !fn) continue;
    toolCalls.push({
      id: str(tc.id) || `tool_${toolCalls.length}`,
      type: "function",
      function: {
        name: str(fn.name),
        arguments: str(fn.arguments) || "{}",
      },
    });
  }

  const usageRaw = asRecord(body.usage);
  const promptDetails = asRecord(usageRaw?.prompt_tokens_details);
  const promptTokens = num(usageRaw?.prompt_tokens);
  const completionTokens = num(usageRaw?.completion_tokens);
  const cachedTokens = num(promptDetails?.cached_tokens);
  return {
    text: texts.filter(Boolean).join("\n"),
    reasoning,
    toolCalls,
    webSearchCalls: [],
    usage: {
      ...(promptTokens !== undefined ? { promptTokens } : {}),
      ...(completionTokens !== undefined ? { completionTokens } : {}),
      ...(cachedTokens !== undefined ? { cachedTokens } : {}),
    },
  };
}
