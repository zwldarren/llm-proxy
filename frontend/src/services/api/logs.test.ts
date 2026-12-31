import { describe, expect, it, type Mock, vi } from "vitest";

vi.mock("../http", () => {
  return {
    http: {
      get: vi.fn(() => Promise.resolve({ items: [], total: 0, page: 1, page_size: 50 })),
      delete: vi.fn(() => Promise.resolve({ deleted: 0, usage_deleted: 0 })),
    },
  };
});

import { http } from "../http";
import { logsApi } from "./logs";

function parseUrl(value: string) {
  return new URL(value, "http://test");
}

function getLastCallUrl(mockFn: Mock): string {
  const calls = mockFn.mock.calls;
  const call = calls[calls.length - 1];
  if (!call || call.length === 0) {
    throw new Error("No calls recorded");
  }
  return call[0] as string;
}

function getCallUrl(mockFn: Mock, callIndex: number): string {
  const calls = mockFn.mock.calls;
  const call = calls[callIndex];
  if (!call || call.length === 0) {
    throw new Error(`No call at index ${callIndex}`);
  }
  return call[0] as string;
}

describe("logsApi", () => {
  it("getLogs builds the list endpoint URL", async () => {
    await logsApi.getLogs({
      page: 2,
      page_size: 20,
      status_code: 500,
      model: "gpt-4",
      provider: "openai",
      user: "admin",
    });

    expect(http.get).toHaveBeenCalledTimes(1);
    const url = getCallUrl(http.get as Mock, 0);
    const parsed = parseUrl(url);
    expect(parsed.pathname).toBe("/api/logs");
    expect(parsed.searchParams.get("page")).toBe("2");
    expect(parsed.searchParams.get("page_size")).toBe("20");
    expect(parsed.searchParams.get("status_code")).toBe("500");
    expect(parsed.searchParams.get("model")).toBe("gpt-4");
    expect(parsed.searchParams.get("provider")).toBe("openai");
    expect(parsed.searchParams.get("user")).toBe("admin");
  });

  it("getLogs sends status_code_from/status_code_to for range filters", async () => {
    await logsApi.getLogs({
      status_code_from: 400,
      status_code_to: 499,
    });

    const url = getCallUrl(http.get as Mock, 0);
    const parsed = parseUrl(url);
    expect(parsed.searchParams.get("status_code_from")).toBe("400");
    expect(parsed.searchParams.get("status_code_to")).toBe("499");
    expect(parsed.searchParams.has("status_code")).toBe(false);
  });

  it("getLogs sends had_fallback only when the operator picked a side", async () => {
    await logsApi.getLogs({ had_fallback: true });
    const filtered = parseUrl(getCallUrl(http.get as Mock, 0));
    expect(filtered.searchParams.get("had_fallback")).toBe("true");

    await logsApi.getLogs({ had_fallback: false });
    const none = parseUrl(getCallUrl(http.get as Mock, 1));
    expect(none.searchParams.get("had_fallback")).toBe("false");

    await logsApi.getLogs({});
    const unfiltered = parseUrl(getCallUrl(http.get as Mock, 2));
    expect(unfiltered.searchParams.has("had_fallback")).toBe(false);
  });

  it("getLogs sends the trace id, and omits it when unset", async () => {
    await logsApi.getLogs({ trace_id: "4bf92f3577b34da6a3ce929d0e0e4736" });
    const filtered = parseUrl(getCallUrl(http.get as Mock, 0));
    expect(filtered.searchParams.get("trace_id")).toBe("4bf92f3577b34da6a3ce929d0e0e4736");

    await logsApi.getLogs({});
    const unfiltered = parseUrl(getCallUrl(http.get as Mock, 1));
    expect(unfiltered.searchParams.has("trace_id")).toBe(false);
  });

  it("getLogs sends include_count=false only when explicitly disabled", async () => {
    await logsApi.getLogs({ include_count: false });
    expect(parseUrl(getLastCallUrl(http.get as Mock)).searchParams.get("include_count")).toBe(
      "false"
    );

    await logsApi.getLogs({});
    expect(parseUrl(getLastCallUrl(http.get as Mock)).searchParams.has("include_count")).toBe(
      false
    );
  });

  it("getLogStats forwards exists_only and include_count flags", async () => {
    await logsApi.getLogStats({ log_type: "endpoint", exists_only: true });
    const existsUrl = parseUrl(getLastCallUrl(http.get as Mock));
    expect(existsUrl.pathname).toBe("/api/logs/stats");
    expect(existsUrl.searchParams.get("log_type")).toBe("endpoint");
    expect(existsUrl.searchParams.get("exists_only")).toBe("true");

    await logsApi.getLogStats({ log_type: "endpoint", include_count: false });
    const pollUrl = parseUrl(getLastCallUrl(http.get as Mock));
    expect(pollUrl.searchParams.get("include_count")).toBe("false");
    expect(pollUrl.searchParams.has("exists_only")).toBe(false);
  });

  it("getUsageStats spans every billable row kind by default", async () => {
    await logsApi.getUsageStats();

    const parsed = parseUrl(getLastCallUrl(http.get as Mock));
    expect(parsed.pathname).toBe("/api/logs/usage-stats");
    expect(parsed.searchParams.get("log_type")).toBe("endpoint,judge,batch");
  });

  it("getHourlyUsage spans the same row kinds by default", async () => {
    await logsApi.getHourlyUsage();

    const parsed = parseUrl(getLastCallUrl(http.get as Mock));
    expect(parsed.pathname).toBe("/api/logs/usage-stats/hourly");
    expect(parsed.searchParams.get("log_type")).toBe("endpoint,judge,batch");
  });

  it("getUsageStats keeps an explicit log type", async () => {
    await logsApi.getUsageStats({ log_type: "audit" });

    expect(parseUrl(getLastCallUrl(http.get as Mock)).searchParams.get("log_type")).toBe("audit");
  });

  it("getUsageStats treats a blank log type as unset", async () => {
    // An empty value would reach the API as `log_type=` and mean "no filter",
    // aggregating every log type instead of the spend ones.
    await logsApi.getUsageStats({ log_type: "   " });

    expect(parseUrl(getLastCallUrl(http.get as Mock)).searchParams.get("log_type")).toBe(
      "endpoint,judge,batch"
    );
  });

  it("deleteOldLogs calls the purge endpoint with older_than_days", async () => {
    await logsApi.deleteOldLogs(30);

    expect(http.delete).toHaveBeenCalledTimes(1);
    const url = getCallUrl(http.delete as Mock, 0);
    const parsed = parseUrl(url);
    expect(parsed.pathname).toBe("/api/logs/cleanup");
    expect(parsed.searchParams.get("older_than_days")).toBe("30");
  });

  it("deleteAllLogs asks for every row, including today's", async () => {
    await logsApi.deleteAllLogs();

    const parsed = parseUrl(getLastCallUrl(http.delete as Mock));
    expect(parsed.pathname).toBe("/api/logs/cleanup");
    expect(parsed.searchParams.get("delete_all")).toBe("true");
    expect(parsed.searchParams.has("older_than_days")).toBe(false);
  });
});
