import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { chatApi, ChatRequestError } from "./chat";

const handleUnauthorizedMock = vi.hoisted(() => vi.fn());
const getSessionMock = vi.hoisted(() => vi.fn());

vi.mock("@/services/http", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/services/http")>();
  return { ...actual, handleUnauthorized: handleUnauthorizedMock };
});

vi.mock("@/services/api/auth", () => ({
  authApi: { getSession: getSessionMock },
}));

describe("chatApi upstream error handling and stream telemetry", () => {
  beforeEach(() => {
    handleUnauthorizedMock.mockReset();
    getSessionMock.mockReset();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("surfaces upstream 429 detail and request id instead of a generic message", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({ error: { message: "Rate limit exceeded, retry after 30s" } }),
          {
            status: 429,
            headers: { "Content-Type": "application/json", "x-request-id": "req_429" },
          }
        )
      )
    );

    const promise = chatApi.streamChatCompletion("/v1/chat/completions", { model: "m" }, () => {});
    await expect(promise).rejects.toBeInstanceOf(ChatRequestError);
    await expect(promise).rejects.toMatchObject({
      httpStatus: 429,
      upstreamMessage: "Rate limit exceeded, retry after 30s",
      requestId: "req_429",
    });
    expect(handleUnauthorizedMock).not.toHaveBeenCalled();
  });

  it("does not log out the console when an upstream provider returns 401 but session is alive", async () => {
    getSessionMock.mockResolvedValue({ authenticated: true, username: "admin", role: "admin" });
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValueOnce(
        new Response(JSON.stringify({ error: { message: "Invalid upstream API key" } }), {
          status: 401,
          headers: { "Content-Type": "application/json" },
        })
      )
    );

    const promise = chatApi.streamChatCompletion("/v1/chat/completions", { model: "m" }, () => {});
    await expect(promise).rejects.toMatchObject({
      httpStatus: 401,
      upstreamMessage: "Invalid upstream API key",
    });
    expect(getSessionMock).toHaveBeenCalledTimes(1);
    expect(handleUnauthorizedMock).not.toHaveBeenCalled();
  });

  it("still signs out when the console session itself is no longer valid", async () => {
    getSessionMock.mockResolvedValue({ authenticated: false });
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValueOnce(
        new Response(JSON.stringify({ error: { message: "Session expired" } }), {
          status: 401,
          headers: { "Content-Type": "application/json" },
        })
      )
    );

    await expect(
      chatApi.streamChatCompletion("/v1/chat/completions", { model: "m" }, () => {})
    ).rejects.toBeInstanceOf(ChatRequestError);
    expect(handleUnauthorizedMock).toHaveBeenCalledTimes(1);
  });

  it("forwards x-request-id metadata and usage-only chunks to telemetry callbacks", async () => {
    const encoder = new TextEncoder();
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode('data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n'));
        controller.enqueue(
          encoder.encode(
            'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}\n\ndata: [DONE]\n\n'
          )
        );
        controller.close();
      },
    });
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(body, {
          status: 200,
          headers: { "Content-Type": "text/event-stream", "x-request-id": "req_meta" },
        })
      )
    );

    const onHeaders = vi.fn();
    const onUsage = vi.fn();
    const chunks: string[] = [];
    await chatApi.streamChatCompletion(
      "/v1/chat/completions",
      { model: "m" },
      (chunk) => chunks.push(chunk),
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      { onHeaders, onUsage }
    );

    expect(chunks.join("")).toBe("Hi");
    expect(onHeaders).toHaveBeenCalledWith({ requestId: "req_meta", httpStatus: 200 });
    expect(onUsage).toHaveBeenCalledWith(
      expect.objectContaining({ promptTokens: 10, completionTokens: 5, totalTokens: 15 })
    );
  });
});
