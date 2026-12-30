import { describe, expect, it } from "vitest";
import type { LogListItem } from "@/types/schemas";
import { durationTitleOrFailed, formatDurationOrFailed } from "./format";

const makeLog = (status: number, ms: number | null): LogListItem =>
  ({
    id: 1,
    request_id: "req-1",
    timestamp: 1_700_000_000,
    endpoint: "/mcp/filesystem-local/server_start",
    method: "POST",
    status_code: status,
    response_time_ms: ms,
  }) as LogListItem;

describe("duration formatting for failed requests", () => {
  it("labels every 5xx row as failed regardless of sub-millisecond or 2ms timings", () => {
    for (const ms of [0, 1, 2, null]) {
      const log = makeLog(500, ms);
      expect(formatDurationOrFailed(log, ms, "failed")).toBe("failed");
      expect(durationTitleOrFailed(log, ms, "failed")).toContain("failed");
    }
  });

  it("keeps real timings on 4xx rows and includes 5xx latency in the tooltip", () => {
    const rateLimited = makeLog(429, 1300);
    expect(formatDurationOrFailed(rateLimited, 1300, "failed")).not.toBe("failed");

    const failed2ms = makeLog(500, 2);
    expect(durationTitleOrFailed(failed2ms, 2, "failed")).toBe("failed · 2ms");
  });
});
