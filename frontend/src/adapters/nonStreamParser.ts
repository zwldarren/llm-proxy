import type { TokenUsageSummary } from "./types";
import type { ChatMessagePart, ToolCall, WebSearchCall } from "@/types/schemas";
import { toWebSearchSources } from "./utils";

export interface NonStreamParsedResponse {
  text: string;
  reasoning: string;
  toolCalls: ToolCall[];
  webSearchCalls: WebSearchCall[];
  parts: ChatMessagePart[];
  usage: TokenUsageSummary;
}

const asRecord = (value: unknown): Record<string, unknown> | null =>
  typeof value === "object" && value !== null ? (value as Record<string, unknown>) : null;

const asArray = (value: unknown): unknown[] => (Array.isArray(value) ? value : []);

const str = (value: unknown): string => (typeof value === "string" ? value : "");

const num = (value: unknown): number | undefined =>
  typeof value === "number" && Number.isFinite(value) ? value : undefined;

function appendPartText(parts: ChatMessagePart[], type: "text" | "reasoning", text: string): void {
  if (!text) return;
  const last = parts[parts.length - 1];
  if (last && last.type === type) {
    last.text += text;
    return;
  }
  parts.push({ type, text });
}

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
  const parts: ChatMessagePart[] = [];

  for (const raw of asArray(body.content)) {
    const block = asRecord(raw);
    if (!block) continue;
    if (block.type === "text") {
      const text = str(block.text);
      texts.push(text);
      appendPartText(parts, "text", text);
    } else if (block.type === "thinking") {
      const thinking = str(block.thinking);
      reasoning.push(thinking);
      appendPartText(parts, "reasoning", thinking);
    } else if (block.type === "tool_use") {
      const index = toolCalls.length;
      const callId = str(block.id) || `tool_${index}`;
      toolCalls.push({
        id: callId,
        type: "function",
        function: {
          name: str(block.name),
          arguments: JSON.stringify(block.input ?? {}),
        },
      });
      parts.push({ type: "tool_call", index, callId });
    } else if (block.type === "server_tool_use" && block.name === "web_search") {
      const input = asRecord(block.input);
      const id = str(block.id);
      webSearchCalls.push({
        id,
        query: str(input?.query),
        status: "in_progress",
        kind: "search",
      });
      if (id) parts.push({ type: "web_search", callId: id });
    } else if (block.type === "server_tool_use" && block.name === "web_fetch") {
      const input = asRecord(block.input);
      const id = str(block.id);
      webSearchCalls.push({
        id,
        query: str(input?.url),
        status: "in_progress",
        kind: "fetch",
      });
      if (id) parts.push({ type: "web_search", callId: id });
    } else if (block.type === "web_fetch_tool_result") {
      const call = webSearchCalls.find((c) => c.id === block.tool_use_id);
      if (call) {
        call.result = block.content;
        const contentRec = asRecord(block.content);
        const failed =
          (typeof block.content === "string" &&
            block.content.includes("web_fetch_tool_result_error")) ||
          contentRec?.type === "web_fetch_tool_result_error";
        call.status = failed ? "failed" : "completed";
        const url = str(contentRec?.url) || call.query;
        const doc = asRecord(contentRec?.content);
        const title = str(doc?.title) || url;
        if (!failed && url) call.sources = [{ url, title }];
      }
    } else if (block.type === "web_search_tool_result") {
      const call = webSearchCalls.find((c) => c.id === block.tool_use_id);
      if (call) {
        call.result = block.content;
        const failed =
          typeof block.content === "string" &&
          block.content.includes("web_search_tool_result_error");
        call.status = failed ? "failed" : "completed";
        const sources = toWebSearchSources(block.content);
        if (sources.length > 0) call.sources = sources;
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
    parts,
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
  const parts: ChatMessagePart[] = [];

  for (const raw of asArray(body.output)) {
    const item = asRecord(raw);
    if (!item) continue;
    if (item.type === "message") {
      const content = item.content;
      if (typeof content === "string") {
        texts.push(content);
        appendPartText(parts, "text", content);
      }
      for (const partRaw of asArray(content)) {
        const part = asRecord(partRaw);
        if (!part) continue;
        if (part.type === "output_text" || part.type === "text") {
          const text = str(part.text);
          texts.push(text);
          appendPartText(parts, "text", text);
        }
      }
    } else if (item.type === "reasoning") {
      const summaryTexts: string[] = [];
      for (const sRaw of asArray(item.summary)) {
        const s = asRecord(sRaw);
        const t = str(s?.text);
        if (t) summaryTexts.push(t);
      }
      if (summaryTexts.length) {
        const combined = summaryTexts.join("\n");
        reasoning.push(combined);
        appendPartText(parts, "reasoning", combined);
      }
    } else if (item.type === "function_call") {
      const index = toolCalls.length;
      const callId = str(item.call_id) || str(item.id) || `tool_${index}`;
      toolCalls.push({
        id: callId,
        type: "function",
        function: {
          name: str(item.name),
          arguments: str(item.arguments) || "{}",
        },
      });
      parts.push({ type: "tool_call", index, callId });
    } else if (item.type === "web_search_call") {
      const action = asRecord(item.action);
      const id = str(item.id) || `ws_${webSearchCalls.length}`;
      const isFetch = action?.type === "open_page";
      const url = str(action?.url);
      const title = str(action?.title) || url;
      const sources = toWebSearchSources(action?.sources);
      webSearchCalls.push({
        id,
        query: isFetch ? url || str(action?.query) : str(action?.query),
        status: item.status === "failed" ? "failed" : "completed",
        kind: isFetch ? "fetch" : "search",
        ...(sources.length > 0 ? { sources } : isFetch && url ? { sources: [{ url, title }] } : {}),
        ...(item.action !== undefined ? { result: item.action } : {}),
      });
      parts.push({ type: "web_search", callId: id });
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
    parts,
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
  const parts: ChatMessagePart[] = [];
  const reasoning = str(message?.reasoning_content) || str(message?.reasoning);
  if (reasoning) appendPartText(parts, "reasoning", reasoning);

  const rawContent = message?.content;
  if (typeof rawContent === "string") {
    texts.push(rawContent);
    appendPartText(parts, "text", rawContent);
  } else {
    for (const partRaw of asArray(rawContent)) {
      const part = asRecord(partRaw);
      if (part) {
        const text = str(part.text);
        texts.push(text);
        appendPartText(parts, "text", text);
      }
    }
  }

  const toolCalls: ToolCall[] = [];
  for (const tcRaw of asArray(message?.tool_calls)) {
    const tc = asRecord(tcRaw);
    const fn = asRecord(tc?.function);
    if (!tc || !fn) continue;
    const index = toolCalls.length;
    const callId = str(tc.id) || `tool_${index}`;
    toolCalls.push({
      id: callId,
      type: "function",
      function: {
        name: str(fn.name),
        arguments: str(fn.arguments) || "{}",
      },
    });
    parts.push({ type: "tool_call", index, callId });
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
    parts,
    usage: {
      ...(promptTokens !== undefined ? { promptTokens } : {}),
      ...(completionTokens !== undefined ? { completionTokens } : {}),
      ...(cachedTokens !== undefined ? { cachedTokens } : {}),
    },
  };
}
