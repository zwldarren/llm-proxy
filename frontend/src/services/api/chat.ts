import { createParser } from "eventsource-parser";
import { http, handleUnauthorized, TimeoutError } from "@/services/http";
import { authApi } from "@/services/api/auth";
import { csrfHeaders } from "@/services/csrf";
import { getAdapterForEndpoint } from "@/adapters";
import type { TokenUsageSummary, WebSearchResultPayload } from "@/adapters/types";

const BASE_URL = "/v1";

export interface StreamResponseMeta {
  requestId: string | null;
  httpStatus: number;
}

export interface StreamTelemetryCallbacks {
  onHeaders?: (meta: StreamResponseMeta) => void;
  onUsage?: (usage: TokenUsageSummary) => void;
}

/** Error from `/v1/*` carrying the upstream HTTP status and readable detail. */
export class ChatRequestError extends Error {
  readonly httpStatus: number;
  readonly upstreamMessage: string;
  readonly requestId: string | null;

  constructor(httpStatus: number, upstreamMessage: string, requestId: string | null) {
    super(upstreamMessage || `HTTP ${httpStatus}`);
    this.name = "ChatRequestError";
    this.httpStatus = httpStatus;
    this.upstreamMessage = upstreamMessage || `HTTP ${httpStatus}`;
    this.requestId = requestId;
  }
}

function readErrorBody(raw: string): { message: string; requestId: string | null } {
  try {
    const parsed = JSON.parse(raw) as Record<string, unknown>;
    const err = parsed.error as Record<string, unknown> | undefined;
    const detail = parsed.detail;
    const message =
      (typeof err?.message === "string" && err.message) ||
      (typeof parsed.message === "string" && parsed.message) ||
      (typeof detail === "string" && detail) ||
      "";
    const rawId = err?.request_id ?? parsed.request_id;
    const requestId = typeof rawId === "string" && rawId ? rawId : null;
    if (message) return { message: message.slice(0, 1200), requestId };
  } catch {
    // Non-JSON body: fall back to truncated plain text below.
  }
  const trimmed = raw.trim();
  return { message: trimmed.slice(0, 600), requestId: null };
}

/**
 * `/v1/*` answers 401 both when the console session expired and when the upstream
 * provider rejected its own API key. Only sign out the operator when the console
 * session itself no longer validates; otherwise an upstream key test would wipe
 * the transcript via `handleUnauthorized` → `chatStore.reset()`.
 */
async function handleChatUnauthorized(): Promise<void> {
  try {
    const session = await authApi.getSession();
    if (!session?.authenticated) {
      handleUnauthorized();
    }
  } catch {
    // A failed probe proves nothing about the session; never log out on it.
  }
}
/**
 * How long the server may take to START responding (time to first byte).
 *
 * Only the connection is bounded, never the stream: a web-search turn performs
 * several upstream calls before it produces text, so an overall deadline would
 * cut long (but healthy) generations. See `streamChatCompletion`.
 */
const FIRST_BYTE_TIMEOUT_MS = 30_000;
/** Non-streaming requests return nothing until generation finishes: allow 3 min. */
const NON_STREAM_TIMEOUT_MS = 180_000;

export const chatApi = {
  /**
   * Streams chat completion from the API.
   * Uses protocol adapters to handle different response formats
   * (OpenAI, Anthropic, OpenResponses, etc.).
   * @param signal - Optional AbortSignal to cancel the request
   */
  streamChatCompletion: async (
    endpoint: string,
    data: Record<string, unknown>,
    onChunk: (chunk: string) => void,
    onError?: (error: string) => void,
    onReasoningChunk?: (chunk: string) => void,
    onToolCall?: (index: number, id: string, name: string, args: string) => void,
    onWebSearchCall?: (
      index: number,
      id: string,
      query: string,
      status: "in_progress" | "completed" | "failed",
      payload?: WebSearchResultPayload
    ) => void,
    signal?: AbortSignal,
    telemetry?: StreamTelemetryCallbacks,
    /** Optional business API key; overrides the ambient console session cookie. */
    apiKey?: string | null
  ) => {
    // Strip leading /v1 if present in endpoint
    const relativePath = endpoint.startsWith("/v1") ? endpoint.slice(3) : endpoint;

    // Bound only the wait for the first byte. `AbortSignal.timeout` must NOT
    // be used here: it stays attached to the response body for the lifetime of
    // the request, so it aborts the stream itself once the deadline passes
    // (verified: a reader throws `TimeoutError` mid-stream). Long web-search
    // turns routinely outlive a fixed deadline while streaming perfectly well.
    const firstByteController = new AbortController();
    const firstByteTimer = setTimeout(() => {
      firstByteController.abort(
        new DOMException("Timed out waiting for the response to start", "TimeoutError")
      );
    }, FIRST_BYTE_TIMEOUT_MS);

    // Combine the first-byte deadline with any caller-provided signal.
    const combinedSignal = signal
      ? AbortSignal.any([signal, firstByteController.signal])
      : firstByteController.signal;

    let response: Response;
    try {
      response = await fetch(`${BASE_URL}${relativePath}`, {
        method: "POST",
        credentials: "same-origin",
        headers: {
          "Content-Type": "application/json",
          ...csrfHeaders("POST"),
          ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}),
        },
        body: JSON.stringify({ ...data, stream: true }),
        signal: combinedSignal,
      });
    } catch (e) {
      if (e instanceof DOMException && e.name === "TimeoutError") {
        throw new TimeoutError(
          "Chat request timed out. The server took too long to respond. Please try again."
        );
      }
      throw e;
    } finally {
      // The response headers arrived (or the attempt failed): disarm the
      // first-byte deadline so it can never interrupt the streaming body.
      clearTimeout(firstByteTimer);
    }

    // Prefer the proxy's own request id when an upstream provider returned x-request-id.
    const headerRequestId =
      response.headers.get("x-proxy-request-id") ?? response.headers.get("x-request-id");
    telemetry?.onHeaders?.({
      requestId: headerRequestId,
      httpStatus: response.status,
    });

    if (!response.ok) {
      if (response.status === 401) {
        await handleChatUnauthorized();
      }
      let errorText = "";
      try {
        errorText = await response.text();
      } catch {
        // ignore
      }
      const parsedBody = readErrorBody(errorText);
      throw new ChatRequestError(
        response.status,
        parsedBody.message,
        parsedBody.requestId ?? headerRequestId
      );
    }

    const reader = response.body?.getReader();
    const decoder = new TextDecoder();

    if (!reader) return;

    // Get the protocol adapter for this endpoint
    const adapter = getAdapterForEndpoint(endpoint);
    const callbacks = {
      onChunk,
      onReasoningChunk,
      onToolCall,
      onError,
      onWebSearchCall,
      onUsage: telemetry?.onUsage,
    };

    // eventsource-parser owns the wire format: chunk boundaries, CRLF, comments
    // and multi-line `data:` fields are handled by the spec rather than by a
    // local line splitter. We only get complete events.
    const parser = createParser({
      onEvent(event) {
        const dataStr = event.data.trim();
        if (!dataStr || dataStr === "[DONE]") return;

        try {
          const parsedData = JSON.parse(dataStr) as Record<string, unknown>;
          adapter.parseStreamChunk(parsedData, event.event ?? "", callbacks);
        } catch (e) {
          console.warn("Failed to parse SSE event:", dataStr, e);
        }
      },
    });

    // Read the stream
    while (true) {
      // Check if the request has been aborted
      if (signal?.aborted) {
        await reader.cancel().catch(() => undefined);
        throw new DOMException("Request aborted", "AbortError");
      }

      const { done, value } = await reader.read();
      if (done) break;

      parser.feed(decoder.decode(value, { stream: true }));
    }
  },

  /**
   * Non-streaming counterpart of `streamChatCompletion`: one JSON body instead
   * of SSE. `stream` is forced false on the wire regardless of caller body.
   */
  sendChatCompletion: async (
    endpoint: string,
    data: Record<string, unknown>,
    signal?: AbortSignal,
    apiKey?: string | null,
    telemetry?: StreamTelemetryCallbacks
  ): Promise<Record<string, unknown>> => {
    const relativePath = endpoint.startsWith("/v1") ? endpoint.slice(3) : endpoint;
    // Non-stream has no chunks: bound the whole response (long generations take
    // minutes) rather than reusing the 30s first-byte deadline.
    const timeoutController = new AbortController();
    const timeoutTimer = setTimeout(() => {
      timeoutController.abort(new DOMException("Non-streaming response timed out", "TimeoutError"));
    }, NON_STREAM_TIMEOUT_MS);
    const combinedSignal = signal
      ? AbortSignal.any([signal, timeoutController.signal])
      : timeoutController.signal;

    try {
      const response = await fetch(`${BASE_URL}${relativePath}`, {
        method: "POST",
        credentials: "same-origin",
        headers: {
          "Content-Type": "application/json",
          ...csrfHeaders("POST"),
          ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}),
        },
        body: JSON.stringify({ ...data, stream: false }),
        signal: combinedSignal,
      });

      // Prefer the proxy's own request id when an upstream provider returned x-request-id.
      const headerRequestId =
        response.headers.get("x-proxy-request-id") ?? response.headers.get("x-request-id");
      telemetry?.onHeaders?.({ requestId: headerRequestId, httpStatus: response.status });

      if (!response.ok) {
        if (response.status === 401) await handleChatUnauthorized();
        const raw = await response.text().catch(() => "");
        const parsed = readErrorBody(raw);
        throw new ChatRequestError(
          response.status,
          parsed.message,
          parsed.requestId ?? headerRequestId
        );
      }

      return (await response.json()) as Record<string, unknown>;
    } catch (e) {
      if (
        e instanceof DOMException &&
        e.name === "TimeoutError" &&
        timeoutController.signal.aborted
      ) {
        throw new TimeoutError(
          "Chat request timed out. The server took too long to respond. Please try again."
        );
      }
      throw e;
    } finally {
      clearTimeout(timeoutTimer);
    }
  },

  getModels: () => http.get<{ data: { id: string; provider: string }[] }>(`${BASE_URL}/models`),
};
