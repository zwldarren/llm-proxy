import { mount } from "@vue/test-utils";
import { describe, expect, it, vi } from "vitest";
import LogListItem from "./LogListItem.vue";
import type { LogListItem as LogListItemType } from "@/types/schemas";

vi.mock("vue-i18n", () => ({
  useI18n: () => ({
    t: (key: string) => key,
    te: () => false,
  }),
}));

const auditLog = {
  id: 1,
  timestamp: 1_700_000_000,
  request_id: "req-1",
  endpoint: "/api/config/providers",
  log_type: "audit",
  method: "POST",
  status_code: 422,
  response_time_ms: 12,
  user_identity: "admin",
  action_category: "create",
  resource_type: "provider",
  outcome: "failure",
  client_ip: "10.0.0.7",
} as LogListItemType;

function mountCard(log: LogListItemType, tab: "audit" | "proxy" | "websearch" = "audit") {
  return mount(LogListItem, { props: { log, tab } });
}

describe("LogListItem audit card", () => {
  it("shows the outcome on the first line, not just the HTTP method", () => {
    const wrapper = mountCard(auditLog);
    expect(wrapper.text()).toContain("POST · 422");
    expect(wrapper.text()).toContain("Failure");
  });

  it("names the resource by its tail instead of the shared path prefix", () => {
    const wrapper = mountCard(auditLog);
    expect(wrapper.text()).toContain("config/providers");
    expect(wrapper.text()).not.toContain("/api/config/…");
  });

  it("moves the client IP out of the card", () => {
    const wrapper = mountCard(auditLog);
    expect(wrapper.text()).not.toContain("10.0.0.7");
  });

  it("derives the same action label as the detail panel", () => {
    const wrapper = mountCard(auditLog);
    // action_category + resource_type → "Create Provider" (title-case fallback
    // because the test i18n has no resourceType_provider entry).
    expect(wrapper.text()).toContain("Create Provider");
  });
});

describe("LogListItem proxy card", () => {
  it("falls back to the provider in aria labels when model is empty", () => {
    const wrapper = mountCard(
      {
        ...auditLog,
        log_type: "endpoint",
        model: "",
        provider: "OpenRouter",
        status_code: 500,
        response_time_ms: 2,
      } as LogListItemType,
      "proxy"
    );

    expect(wrapper.find("article").attributes("aria-label")).toBe("logs.viewDetails - OpenRouter");
    expect(wrapper.find("article button").attributes("aria-label")).toBe("logs.viewDetailsFor");
    expect(wrapper.text()).toContain("logs.failed");
  });
});

describe("LogListItem web search card", () => {
  const webSearchLog = {
    id: 1,
    timestamp: 1_700_000_000,
    request_id: "req-ws",
    endpoint: "/tools/web_search",
    log_type: "web_search",
    method: "POST",
    provider: "ollama",
    status_code: 200,
    response_time_ms: 497,
  } as LogListItemType;

  it("names the missing query when content logging is off", () => {
    const wrapper = mountCard(
      {
        ...webSearchLog,
        log_metadata: {
          web_search_query: { _bodies_disabled: true },
          web_search_result_count: 5,
          web_search_status: "success",
        },
      },
      "websearch"
    );

    expect(wrapper.text()).toContain("logs.webSearchQueryNotStored");
  });

  it("shows the query verbatim when it was recorded", () => {
    const wrapper = mountCard(
      {
        ...webSearchLog,
        log_metadata: { web_search_query: "searxng tuning", web_search_status: "success" },
      },
      "websearch"
    );

    expect(wrapper.text()).toContain("searxng tuning");
    expect(wrapper.text()).not.toContain("logs.webSearchQueryNotStored");
  });
});
