import { createPinia, setActivePinia } from "pinia";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { ChatRequestError } from "@/services/api/chat";
import { planChatRequest } from "@/adapters/endpointProfiles";
import { getChatRunPayload } from "@/utils/chatRunPayloads";
import { useChatStore } from "@/stores/chat";
import { useChat } from "./useChat";

const streamMock = vi.hoisted(() => vi.fn());
const nonStreamMock = vi.hoisted(() => vi.fn());
const getLogMock = vi.hoisted(() => vi.fn());

vi.mock("@/services/api/chat", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/services/api/chat")>();
  return {
    ...actual,
    chatApi: {
      streamChatCompletion: streamMock,
      sendChatCompletion: nonStreamMock,
      getModels: vi.fn(),
    },
  };
});

vi.mock("@/services/api/logs", () => ({
  logsApi: { getLog: getLogMock },
}));

vi.mock("vue-i18n", () => ({
  useI18n: () => ({ t: (key: string) => key }),
}));

describe("useChat turn lifecycle", () => {
  beforeEach(() => {
    setActivePinia(createPinia());
    // Module-level controller may belong to the previous test; clear it.
    useChat().stopGeneration();
    localStorage.clear();
    streamMock.mockReset();
    nonStreamMock.mockReset();
    getLogMock.mockReset();
    getLogMock.mockResolvedValue({ provider: null, fallback_count: 0 });
  });

  it("records structured error detail on failure without writing Error markdown into content", async () => {
    streamMock.mockRejectedValueOnce(new ChatRequestError(429, "Rate limit exceeded", "req_err"));

    const { sendMessage, messages } = useChat();
    const ok = await sendMessage("hello", "gpt-test", "/v1/chat/completions");

    expect(ok).toBe(false);
    const assistant = messages.value[messages.value.length - 1]!;
    expect(assistant.failed).toBe(true);
    expect(assistant.errorInfo).toEqual({
      message: "Rate limit exceeded",
      httpStatus: 429,
      requestId: "req_err",
    });
    expect(assistant.content).toBe("");
    expect(JSON.stringify(assistant.content)).not.toContain("Error:");
  });

  it("marks user abort as stopped without appending a synthetic text marker", async () => {
    streamMock.mockImplementation(
      (
        _ep: string,
        _p: unknown,
        _c: unknown,
        _e: unknown,
        _r: unknown,
        _t: unknown,
        _w: unknown,
        signal?: AbortSignal
      ) =>
        new Promise<void>((_resolve, reject) => {
          signal?.addEventListener("abort", () =>
            reject(new DOMException("Request aborted", "AbortError"))
          );
        })
    );

    const { sendMessage, stopGeneration, messages } = useChat();
    const pending = sendMessage("slow hello", "gpt-test", "/v1/chat/completions");
    stopGeneration();
    const ok = await pending;

    expect(ok).toBe(true);
    const assistant = messages.value[messages.value.length - 1]!;
    expect(assistant.stopped).toBe(true);
    expect(assistant.failed).toBeUndefined();
    expect(assistant.content).toBe("");
    expect(assistant.run?.status).toBe("stopped");
  });

  it("tracks run telemetry and keeps metadata out of outbound provider messages", async () => {
    streamMock.mockImplementation(
      async (
        _ep: string,
        _p: Record<string, unknown>,
        onChunk: (chunk: string) => void,
        _e: unknown,
        _r: unknown,
        _t: unknown,
        _w: unknown,
        _signal: AbortSignal | undefined,
        telemetry?: {
          onHeaders?: (m: { requestId: string | null; httpStatus: number }) => void;
          onUsage?: (u: { promptTokens?: number; completionTokens?: number }) => void;
        }
      ) => {
        telemetry?.onHeaders?.({ requestId: "req_ok", httpStatus: 200 });
        onChunk("Hello world");
        telemetry?.onUsage?.({ promptTokens: 12, completionTokens: 4 });
      }
    );
    getLogMock.mockResolvedValue({
      provider: "OpenAI",
      fallback_count: 1,
      cost_usd: 0.00042,
    });

    const { sendMessage } = useChat();
    const ok = await sendMessage("hi", "gpt-test", "/v1/chat/completions");
    await vi.waitFor(() => expect(useChatStore().messages.at(-1)?.run?.provider).toBe("OpenAI"), {
      timeout: 2000,
    });

    expect(ok).toBe(true);
    const store = useChatStore();
    const assistant = store.messages[store.messages.length - 1]!;
    expect(assistant.content).toBe("Hello world");
    expect(assistant.run?.status).toBe("ok");
    expect(assistant.run?.promptTokens).toBe(12);
    expect(assistant.run?.ttftMs).toBeTypeOf("number");
    expect(assistant.run?.provider).toBe("OpenAI");
    expect(assistant.run?.fallbackCount).toBe(1);
    expect(assistant.run?.costUsd).toBeCloseTo(0.00042);
    expect(getChatRunPayload(assistant.id)).toMatchObject({ model: "gpt-test" });

    const { payload } = planChatRequest({
      endpoint: "/v1/chat/completions",
      model: "gpt-test",
      messages: store.messages,
      settings: {},
    });
    expect(JSON.stringify(payload)).not.toContain("fallbackCount");
    expect(JSON.stringify(payload)).not.toContain("errorInfo");
  });
  it("passes a business API key through to streamChatCompletion when testing with a key", async () => {
    streamMock.mockResolvedValueOnce(undefined);
    const { sendMessage } = useChat();
    await sendMessage("hi", "verify-chat", "/v1/chat/completions", undefined, {
      apiKey: "sk-business-key",
    });
    const args = streamMock.mock.calls[0]!;
    expect(args[args.length - 1]).toBe("sk-business-key");
  });
  it("runs non-stream requests through sendChatCompletion and records non-stream run metadata", async () => {
    nonStreamMock.mockResolvedValueOnce({
      choices: [{ message: { role: "assistant", content: "完整 JSON 回复" } }],
      usage: { prompt_tokens: 7, completion_tokens: 3 },
    });
    streamMock.mockClear();

    const { sendMessage, messages } = useChat();
    const ok = await sendMessage("hello non-stream", "p2-chat", "/v1/chat/completions", undefined, {
      stream: false,
    });

    expect(ok).toBe(true);
    expect(streamMock).not.toHaveBeenCalled();
    expect(nonStreamMock).toHaveBeenCalledTimes(1);
    const [endpoint, body] = nonStreamMock.mock.calls[0]!;
    expect(endpoint).toBe("/v1/chat/completions");
    expect(body.stream).toBe(false);

    const assistant = messages.value[messages.value.length - 1]!;
    expect(assistant.content).toBe("完整 JSON 回复");
    expect(assistant.run?.stream).toBe(false);
    expect(assistant.run?.status).toBe("ok");
    expect(assistant.run?.promptTokens).toBe(7);
    expect(assistant.run?.completionTokens).toBe(3);
    expect(assistant.run?.httpStatus).toBeUndefined();
    if (assistant.id) expect(getChatRunPayload(assistant.id)?.stream).toBe(false);
  });

  it("shares the active controller across useChat instances and aborts it on clearChat", async () => {
    streamMock.mockImplementation(
      (
        _ep: string,
        _p: unknown,
        _c: unknown,
        _e: unknown,
        _r: unknown,
        _t: unknown,
        _w: unknown,
        signal?: AbortSignal
      ) =>
        new Promise<void>((_resolve, reject) => {
          signal?.addEventListener("abort", () =>
            reject(new DOMException("Request aborted", "AbortError"))
          );
        })
    );

    // Instance 1 starts a turn; instance 2 (e.g. a remounted view) stops or clears it.
    const first = useChat();
    const pending = first.sendMessage("long stream", "gpt-test", "/v1/chat/completions");
    expect(first.isLoading.value).toBe(true);

    const second = useChat();
    second.clearChat();
    const ok = await pending;
    expect(ok).toBe(true);
    expect(first.isLoading.value).toBe(false);
    expect(first.messages.value).toHaveLength(0);
  });

  it("preserves chronological order across interleaved reasoning, text, and web search deltas", async () => {
    streamMock.mockImplementation(
      async (
        _ep: string,
        _p: Record<string, unknown>,
        onChunk: (chunk: string) => void,
        _onError: ((err: string) => void) | undefined,
        onReasoning: ((chunk: string) => void) | undefined,
        _onTool: unknown,
        onWebSearch: (
          index: number,
          id: string,
          query: string,
          status: "in_progress" | "completed" | "failed",
          payload?: { sources?: { url: string; title: string }[]; result?: unknown }
        ) => void
      ) => {
        onReasoning?.("First think. ");
        onChunk("Let me search. ");
        onWebSearch(0, "ws_1", "latest news", "in_progress");
        onWebSearch(0, "ws_1", "latest news", "completed", {
          sources: [{ url: "https://example.com/1", title: "Example 1" }],
        });
        onReasoning?.("Review results. ");
        onChunk("Final answer.");
      }
    );

    const { sendMessage, messages } = useChat();
    const ok = await sendMessage("search news", "gpt-test", "/v1/responses");
    expect(ok).toBe(true);

    const assistant = messages.value[messages.value.length - 1]!;
    expect(assistant.parts).toEqual([
      { type: "reasoning", text: "First think. " },
      { type: "text", text: "Let me search. " },
      { type: "web_search", callId: "ws_1" },
      { type: "reasoning", text: "Review results. " },
      { type: "text", text: "Final answer." },
    ]);
    expect(assistant.web_search_calls?.[0]?.sources).toEqual([
      { url: "https://example.com/1", title: "Example 1" },
    ]);
  });
});
