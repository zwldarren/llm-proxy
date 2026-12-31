import { reactive } from "vue";
import { useI18n } from "vue-i18n";
import { storeToRefs } from "pinia";
import { chatApi, ChatRequestError } from "@/services/api/chat";
import { logsApi } from "@/services/api/logs";
import { clearChatRunPayloads, setChatRunPayload } from "@/utils/chatRunPayloads";
import type { TokenUsageSummary } from "@/adapters/types";
import { csrfHeaders } from "@/services/csrf";
import { useChatStore } from "@/stores/chat";
import { STORAGE_KEYS } from "@/constants/storageKeys";
import type { ChatMessage, ContentPart } from "@/types/schemas";
import type { ToolDefinition } from "@/adapters/types";
import type { GenerationSettings } from "@/adapters/endpointProfiles";
import { planChatRequest } from "@/adapters/endpointProfiles";
import { parseNonStreamResponse } from "@/adapters/nonStreamParser";

/**
 * Coalesce streamed deltas into one reactive write per animation frame.
 *
 * At token rate, each delta re-renders the whole message and re-runs the chat
 * store's deep watchers; batching bounds that work by frame instead of by
 * chunk. The buffer is flushed whenever the stream settles, so the finished
 * message is never missing text, and a backgrounded tab simply defers the
 * (invisible) render until it is visible again.
 */
function createDeltaBuffer(apply: (delta: string) => void) {
  let pending = "";
  let frame: number | null = null;

  const flush = () => {
    if (frame !== null) {
      cancelAnimationFrame(frame);
      frame = null;
    }
    if (!pending) return;
    const delta = pending;
    pending = "";
    apply(delta);
  };

  const push = (delta: string) => {
    if (!delta) return;
    pending += delta;
    if (frame !== null) return;
    if (typeof requestAnimationFrame !== "function") {
      flush();
      return;
    }
    frame = requestAnimationFrame(() => {
      frame = null;
      flush();
    });
  };

  return { push, flush };
}

export type WebSearchContextSize = "low" | "medium" | "high";

export interface WebSearchConfig {
  enabled: boolean;
  maxUses: number | null;
  searchContextSize: WebSearchContextSize;
  includeSources: boolean;
}

export function getDefaultWebSearchConfig(): WebSearchConfig {
  return {
    enabled: false,
    maxUses: null,
    searchContextSize: "medium",
    includeSources: false,
  };
}

export function loadWebSearchConfig(): WebSearchConfig {
  const defaults = getDefaultWebSearchConfig();
  try {
    const raw = localStorage.getItem(STORAGE_KEYS.CHAT_WEB_SEARCH);
    if (raw) {
      const parsed = JSON.parse(raw) as Partial<WebSearchConfig>;
      return {
        enabled: typeof parsed.enabled === "boolean" ? parsed.enabled : defaults.enabled,
        maxUses:
          parsed.maxUses === null || typeof parsed.maxUses === "number"
            ? parsed.maxUses
            : defaults.maxUses,
        searchContextSize: ["low", "medium", "high"].includes(parsed.searchContextSize as string)
          ? (parsed.searchContextSize as WebSearchContextSize)
          : defaults.searchContextSize,
        includeSources:
          typeof parsed.includeSources === "boolean"
            ? parsed.includeSources
            : defaults.includeSources,
      };
    }
  } catch {
    // ignore parse errors and fall back to defaults
  }
  return defaults;
}

/**
 * Advanced chat options for a single request.
 *
 * `settings` carries protocol-neutral panel values; `adapters/endpointProfiles`
 * maps them onto the wire format of the selected endpoint.
 */
export interface ChatOptions {
  settings?: GenerationSettings;
  tools?: ToolDefinition[];
  /** Free-form parameters from the panel; merged last, reserved keys rejected. */
  customParams?: Record<string, unknown>;
  isToolResponse?: boolean;
  webSearch?: WebSearchConfig;
  // Speech-only options for /v1/audio/speech
  voice?: string;
  speed?: number;
  response_format?: string;
  /** Business API key used to authenticate this test against /v1/* policies. */
  apiKey?: string;
  /** false uses non-streaming JSON; defaults to SSE streaming. */
  stream?: boolean;
}

// Owned at module scope, not inside useChat(), so leaving /chat or a KeepAlive
// cache eviction cannot strand or abort an in-flight generation.
let activeAbortController: AbortController | null = null;

export function useChat() {
  const { t } = useI18n();
  const store = useChatStore();
  const { messages, isLoading, error } = storeToRefs(store);

  /**
   * Stop the active generation from any mounted `useChat()` instance.
   */
  const stopGeneration = () => {
    if (activeAbortController) {
      activeAbortController.abort();
      activeAbortController = null;
      store.setLoading(false);
    }
  };

  /**
   * Returns `true` when the turn settled normally or was stopped by the user,
   * and `false` when it failed (so callers can restore the composer draft).
   */
  const sendMessage = async (
    content: string | ContentPart[],
    model: string,
    endpoint: string,
    onChunk?: (chunk: string) => void,
    options?: ChatOptions
  ): Promise<boolean> => {
    const isToolResponse = options?.isToolResponse === true;
    const useStream = options?.stream !== false;
    const hasContent =
      typeof content === "string"
        ? content.trim() !== ""
        : Array.isArray(content) && content.length > 0;

    if (!isToolResponse && (!hasContent || !model)) return false;

    // Push User message if not tool call resume
    if (!isToolResponse) {
      const userMessage: ChatMessage = {
        role: "user",
        content: typeof content === "string" ? content.trim() : content,
      };
      store.pushMessage(userMessage);
    }

    // Build the endpoint request body. Every protocol-specific mapping (max
    // tokens, system prompt placement, reasoning, web search) lives in
    // `adapters/endpointProfiles` so the payload, the settings indicator, and
    // the panel hints can never disagree.
    const { payload: requestPayload } = planChatRequest({
      endpoint,
      model,
      messages: store.messages,
      settings: options?.settings ?? {},
      tools: options?.tools,
      webSearch: options?.webSearch,
      customParams: options?.customParams,
      stream: useStream,
    });

    // Only one active chat generation per tab; superseding it aborts the prior one.
    activeAbortController?.abort();
    const controller = new AbortController();
    activeAbortController = controller;
    const { signal } = controller;

    store.setLoading(true);
    store.setError(null);

    const startedAt = Date.now();
    const startPerf = performance.now();
    let runFailed = false;
    let runStopped = false;

    // Every in-place mutation of the transcript must be paired with a dirty
    // mark so the debounced writer persists it (see stores/chat.ts). This
    // helper keeps the pairing atomic at each call site instead of relying on
    // every mutation remembering to call touchChat() itself.
    const mutateChat = (mutate: () => void) => {
      mutate();
      store.touchChat();
    };

    /** Record a failed generation as structured metadata, never as chat text. */
    const failGeneration = (
      message: ChatMessage,
      errorMsg: string,
      httpStatus?: number,
      requestId?: string
    ) => {
      runFailed = true;
      store.setError(errorMsg);
      mutateChat(() => {
        message.failed = true;
        message.errorInfo = {
          message: errorMsg,
          ...(httpStatus !== undefined ? { httpStatus } : {}),
          ...(requestId ? { requestId } : {}),
        };
        if (message.run) {
          message.run.status = "error";
          message.run.latencyMs = Math.round(performance.now() - startPerf);
        }
      });
    };

    const handleAudioSpeech = async () => {
      const assistantMessage = reactive<ChatMessage>({
        role: "assistant",
        content: t("chat.generatingAudio") + "...",
      });
      store.pushMessage(assistantMessage);

      const voice = String(options?.voice ?? "alloy");
      const speed = Number(options?.speed ?? 1.0);
      const response_format = String(options?.response_format ?? "mp3");

      let rawText = "";
      if (typeof content === "string") {
        rawText = content;
      } else if (Array.isArray(content)) {
        rawText = content
          .filter((p): p is { type: "text"; text: string } => p.type === "text")
          .map((p) => p.text)
          .join("\n");
      }

      const audioPayload = { model, input: rawText.trim(), voice, speed, response_format };

      try {
        const response = await fetch(endpoint, {
          method: "POST",
          credentials: "same-origin",
          headers: {
            "Content-Type": "application/json",
            ...csrfHeaders("POST"),
          },
          body: JSON.stringify(audioPayload),
        });

        if (!response.ok) {
          let errData;
          try {
            errData = await response.json();
          } catch {
            errData = await response.text();
          }
          const errMsg = errData?.error?.message || errData?.message || `HTTP ${response.status}`;
          throw new Error(errMsg);
        }

        const blob = await response.blob();

        // Revoke previous blob URL to prevent memory leak
        const prevAudioUrl = assistantMessage.audioUrl;
        if (prevAudioUrl && prevAudioUrl.startsWith("blob:")) {
          URL.revokeObjectURL(prevAudioUrl);
        }

        const audioUrl = URL.createObjectURL(blob);
        mutateChat(() => {
          assistantMessage.content = `${t("chat.audioGeneratedSuccess")}\n\n*Voice: ${voice}, Speed: ${speed}x*`;
          assistantMessage.audioUrl = audioUrl;
          assistantMessage.explicitAudio = true;
        });
      } catch (e: unknown) {
        console.error(e);
        const errorObj = e as Error;
        const errMsg = errorObj.message || t("dialogs.errorGenerating");
        store.setError(errMsg);
        mutateChat(() => {
          assistantMessage.content = `**Error:** ${errMsg}`;
          assistantMessage.failed = true;
        });
      } finally {
        store.setLoading(false);
      }
    };

    if (endpoint === "/v1/audio/speech") {
      await handleAudioSpeech();
      return true;
    }

    // Add placeholder assistant message
    const assistantMessage = reactive<ChatMessage>({
      role: "assistant",
      content: "",
      reasoning_content: "",
      tool_calls: [],
      parts: [],
      run: {
        model,
        endpoint,
        startedAt,
        status: "streaming",
        ...(useStream ? {} : { stream: false }),
      },
    });
    store.pushMessage(assistantMessage);
    // Store the exact wire body (stream flag included) for RunInspector/export.
    if (assistantMessage.id) {
      setChatRunPayload(assistantMessage.id, { ...requestPayload, stream: useStream });
    }

    let ttftMs: number | undefined;
    const markFirstByte = () => {
      if (ttftMs !== undefined) return;
      ttftMs = Math.max(1, Math.round(performance.now() - startPerf));
      mutateChat(() => {
        if (assistantMessage.run) assistantMessage.run.ttftMs = ttftMs;
      });
    };

    const mergeUsage = (usage: TokenUsageSummary) => {
      mutateChat(() => {
        if (!assistantMessage.run) return;
        if (usage.promptTokens !== undefined)
          assistantMessage.run.promptTokens = usage.promptTokens;
        if (usage.completionTokens !== undefined) {
          assistantMessage.run.completionTokens = usage.completionTokens;
        }
        if (usage.cachedTokens !== undefined)
          assistantMessage.run.cachedTokens = usage.cachedTokens;
      });
    };

    const appendTextPart = (type: "text" | "reasoning", delta: string) => {
      if (!delta) return;
      const parts = (assistantMessage.parts ??= []);
      const last = parts[parts.length - 1];
      if (last && last.type === type) {
        last.text += delta;
      } else {
        parts.push({ type, text: delta });
      }
    };

    const ensureToolCallPart = (index: number, callId?: string) => {
      const parts = (assistantMessage.parts ??= []);
      const existing = parts.find((p) => p.type === "tool_call" && p.index === index);
      if (existing && existing.type === "tool_call") {
        if (callId) existing.callId = callId;
      } else {
        parts.push({ type: "tool_call", index, ...(callId ? { callId } : {}) });
      }
    };

    const ensureWebSearchPart = (callId: string) => {
      if (!callId) return;
      const parts = (assistantMessage.parts ??= []);
      if (!parts.some((p) => p.type === "web_search" && p.callId === callId)) {
        parts.push({ type: "web_search", callId });
      }
    };

    const contentBuffer = createDeltaBuffer((delta) => {
      mutateChat(() => {
        assistantMessage.content += delta;
        appendTextPart("text", delta);
      });
    });
    const reasoningBuffer = createDeltaBuffer((delta) => {
      mutateChat(() => {
        assistantMessage.reasoning_content = (assistantMessage.reasoning_content || "") + delta;
        appendTextPart("reasoning", delta);
      });
    });

    try {
      if (useStream) {
        await chatApi.streamChatCompletion(
          endpoint,
          requestPayload,
          (chunk) => {
            if (chunk) {
              markFirstByte();
              // Preserve arrival order when reasoning and text interleave.
              reasoningBuffer.flush();
            }
            contentBuffer.push(chunk);
            if (onChunk) onChunk(chunk);
          },
          (streamError) => {
            const cleanMessage = streamError.replace(/^(?:Stream error:\s*)?(?:Error:\s*)+/i, "");
            failGeneration(
              assistantMessage,
              cleanMessage || t("chat.unknownError"),
              assistantMessage.run?.httpStatus,
              assistantMessage.run?.requestId
            );
          },
          (reasoningChunk) => {
            if (reasoningChunk) {
              markFirstByte();
              // Preserve arrival order when text and reasoning interleave.
              contentBuffer.flush();
            }
            reasoningBuffer.push(reasoningChunk);
            if (onChunk) onChunk("");
          },
          (index, id, name, args) => {
            markFirstByte();
            contentBuffer.flush();
            reasoningBuffer.flush();
            mutateChat(() => {
              if (!assistantMessage.tool_calls) {
                assistantMessage.tool_calls = [];
              }
              if (!assistantMessage.tool_calls[index]) {
                assistantMessage.tool_calls[index] = {
                  id: "",
                  type: "function",
                  function: { name: "", arguments: "" },
                };
              }
              const tc = assistantMessage.tool_calls[index];
              if (id) tc.id = id;
              if (name) tc.function.name = name;
              if (args) tc.function.arguments += args;
              ensureToolCallPart(index, tc.id || undefined);
            });
            if (onChunk) onChunk("");
          },
          (_index, id, query, status, payload) => {
            contentBuffer.flush();
            reasoningBuffer.flush();
            mutateChat(() => {
              const calls = (assistantMessage.web_search_calls ??= []);
              // Use id as the key to avoid duplicates from mismatched output_index values
              const existingIdx = calls.findIndex((c) => c && c.id === id);
              const previous = existingIdx >= 0 ? calls[existingIdx] : undefined;
              // The completion event settles the trace and carries the native
              // result payload that later turns replay to the model; keep the
              // query the in-progress event may not have had yet.
              const call = {
                id,
                query: query || previous?.query || "",
                status,
                kind: payload?.kind ?? previous?.kind,
                sources: payload?.sources?.length ? payload.sources : previous?.sources,
                result: payload?.result ?? previous?.result,
              };
              if (existingIdx >= 0) {
                calls[existingIdx] = call;
              } else {
                calls.push(call);
              }
              ensureWebSearchPart(id);
            });
            if (onChunk) onChunk("");
          },
          signal,
          {
            onHeaders: (meta) => {
              mutateChat(() => {
                if (!assistantMessage.run) return;
                if (meta.requestId) assistantMessage.run.requestId = meta.requestId;
                assistantMessage.run.httpStatus = meta.httpStatus;
              });
            },
            onUsage: mergeUsage,
          },
          ...(options?.apiKey ? [options.apiKey] : [])
        );
      } else {
        const body = await chatApi.sendChatCompletion(
          endpoint,
          requestPayload,
          signal,
          options?.apiKey ?? null,
          {
            onHeaders: (meta) => {
              mutateChat(() => {
                if (!assistantMessage.run) return;
                if (meta.requestId) assistantMessage.run.requestId = meta.requestId;
                assistantMessage.run.httpStatus = meta.httpStatus;
              });
            },
          }
        );
        const parsed = parseNonStreamResponse(endpoint, body);
        markFirstByte();
        mutateChat(() => {
          assistantMessage.content = parsed.text;
          if (parsed.reasoning) assistantMessage.reasoning_content = parsed.reasoning;
          if (parsed.toolCalls.length > 0) assistantMessage.tool_calls = parsed.toolCalls;
          if (parsed.webSearchCalls.length > 0) {
            assistantMessage.web_search_calls = parsed.webSearchCalls;
          }
          assistantMessage.parts = parsed.parts;
        });
        mergeUsage(parsed.usage);
        if (onChunk) onChunk("");
      }
    } catch (e) {
      // User abort (or client cancellation) is never reported as an error and
      // never injects synthetic prose into the transcript.
      if (signal.aborted || (e instanceof Error && e.name === "AbortError")) {
        runStopped = true;
        mutateChat(() => {
          assistantMessage.stopped = true;
          if (assistantMessage.run) {
            assistantMessage.run.status = "stopped";
            assistantMessage.run.latencyMs = Math.round(performance.now() - startPerf);
          }
        });
      } else if (e instanceof ChatRequestError) {
        console.error(e);
        failGeneration(
          assistantMessage,
          e.upstreamMessage || t("chat.unknownError"),
          e.httpStatus,
          e.requestId ?? assistantMessage.run?.requestId
        );
      } else if (e instanceof Error && e.name === "TimeoutError") {
        console.error(e);
        failGeneration(
          assistantMessage,
          e.message || t("chat.unknownError"),
          assistantMessage.run?.httpStatus,
          assistantMessage.run?.requestId
        );
      } else {
        console.error(e);
        const detail = e instanceof Error && e.message ? e.message : t("chat.unknownError");
        failGeneration(
          assistantMessage,
          detail,
          assistantMessage.run?.httpStatus,
          assistantMessage.run?.requestId
        );
      }
    } finally {
      contentBuffer.flush();
      reasoningBuffer.flush();
      if (activeAbortController === controller) {
        activeAbortController = null;
        store.setLoading(false);
      }

      // Dead-end guard: the stream settled without an error but the message
      // has no text and no client-executable tool calls. This happens when a
      // hosted-tool request ends after the tool call without a final answer
      // (e.g. web search enabled while the proxy has no server-side search
      // configured). Surface it as a failure so the user gets an error and a
      // retry instead of a silently empty bubble.
      const hasExecutableToolCalls = (assistantMessage.tool_calls ?? []).some((tc) => tc && tc.id);
      if (
        !runStopped &&
        !runFailed &&
        !hasExecutableToolCalls &&
        typeof assistantMessage.content === "string" &&
        assistantMessage.content.trim() === ""
      ) {
        failGeneration(
          assistantMessage,
          t("chat.emptyResponse"),
          assistantMessage.run?.httpStatus,
          assistantMessage.run?.requestId
        );
      }
      if (!runStopped && !runFailed && assistantMessage.run) {
        mutateChat(() => {
          if (assistantMessage.run) {
            assistantMessage.run.status = "ok";
            assistantMessage.run.latencyMs = Math.round(performance.now() - startPerf);
          }
        });
      }

      const logRequestId = assistantMessage.run?.requestId;
      if (logRequestId) void enrichRunFromLog(assistantMessage, logRequestId);
    }

    return !runFailed;
  };

  /**
   * The SSE stream already gives client timing and token counts; the request
   * log adds which provider served it, fallback switches and dollar cost.
   * Request logs flush slightly after the last SSE byte, so retry briefly.
   */
  const enrichRunFromLog = async (message: ChatMessage, requestId: string) => {
    const delays = [600, 1200, 2000];
    for (const delay of delays) {
      // Log rows flush asynchronously shortly after the response stream closes.
      await new Promise((resolve) => setTimeout(resolve, delay));
      try {
        const log = await logsApi.getLog(requestId);
        if (message.run) {
          const run = message.run;
          if (log.provider) run.provider = log.provider;
          if (log.fallback_count !== null && log.fallback_count !== undefined) {
            run.fallbackCount = log.fallback_count;
          }
          if (log.cost_usd !== null && log.cost_usd !== undefined) run.costUsd = log.cost_usd;
          if (log.ttft_ms !== null && log.ttft_ms !== undefined && run.ttftMs === undefined) {
            run.ttftMs = log.ttft_ms;
          }
          if (run.promptTokens === undefined && log.prompt_tokens != null) {
            run.promptTokens = log.prompt_tokens;
          }
          if (run.completionTokens === undefined && log.completion_tokens != null) {
            run.completionTokens = log.completion_tokens;
          }
        }
        // The HTTP response masks internal/proxy errors as "Internal server
        // error", while request_logs.error_message keeps the real cause.
        if (
          message.failed &&
          message.errorInfo &&
          log.error_message &&
          /internal server error|生成响应时出错|error generating response|上游未返回具体错误信息/i.test(
            message.errorInfo.message
          )
        ) {
          message.errorInfo.message = log.error_message;
        }
        store.touchChat();
        return;
      } catch {
        // Try again after the next delay; give up quietly once retries run out.
      }
    }
  };

  const clearChat = () => {
    // Stop any in-flight reply before dropping its transcript so late chunks
    // never land in a fresh conversation.
    stopGeneration();
    store.clearMessages();
    clearChatRunPayloads();
  };

  return {
    messages,
    isLoading,
    error,
    sendMessage,
    clearChat,
    stopGeneration,
  };
}
