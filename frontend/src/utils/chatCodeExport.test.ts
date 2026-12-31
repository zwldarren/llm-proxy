import { describe, expect, it } from "vitest";
import {
  buildCurlSnippet,
  buildPythonSnippet,
  normalizeV1Path,
  toPythonLiteral,
} from "./chatCodeExport";

describe("chatCodeExport", () => {
  it("normalizes endpoint paths to /v1/*", () => {
    expect(normalizeV1Path("/v1/chat/completions")).toBe("/v1/chat/completions");
    expect(normalizeV1Path("/chat/completions")).toBe("/v1/chat/completions");
    expect(normalizeV1Path("v1/responses")).toBe("/v1/responses");
  });

  it("builds cURL with env key placeholder, stream -N flag and safe single-quote escaping", () => {
    const curl = buildCurlSnippet({
      baseUrl: "http://localhost:5173/",
      endpoint: "/v1/chat/completions",
      payload: {
        model: "p2",
        stream: true,
        messages: [{ role: "user", content: "it's a 'quoted' prompt" }],
      },
    });
    expect(curl).toContain('curl -N -sS -X POST "http://localhost:5173/v1/chat/completions"');
    expect(curl).toContain("Authorization: Bearer $LLM_PROXY_API_KEY");
    expect(curl).toContain("'\\''quoted'\\''");
    expect(curl).not.toContain("Bearer sk-");
  });

  it("renders Python booleans/None as literals and picks streaming vs non-stream code", () => {
    expect(toPythonLiteral({ a: true, b: false, c: null, s: "真" })).toBe(
      '{\n  "a": True,\n  "b": False,\n  "c": None,\n  "s": "真"\n}'
    );

    const streamPy = buildPythonSnippet({
      baseUrl: "http://localhost:5173",
      endpoint: "/v1/responses",
      payload: { model: "m", stream: true, input: "hi" },
    });
    expect(streamPy).toContain("stream=True");
    expect(streamPy).toContain("/v1/responses");
    expect(streamPy).toContain('os.environ["LLM_PROXY_API_KEY"]');

    const nonStreamPy = buildPythonSnippet({
      baseUrl: "http://localhost:5173",
      endpoint: "/v1/messages",
      payload: { model: "m", stream: false, max_tokens: 16 },
    });
    expect(nonStreamPy).not.toContain("stream=True");
    expect(nonStreamPy).toContain("response.raise_for_status()");
  });
});
