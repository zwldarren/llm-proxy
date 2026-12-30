import { mount } from "@vue/test-utils";
import { describe, expect, it, vi } from "vitest";
import type { LogListItem } from "@/types/schemas";
import LogsAuditTable from "./LogsAuditTable.vue";
import LogsProxyTable from "./LogsProxyTable.vue";

vi.mock("vue-i18n", () => ({
  useI18n: () => ({ t: (key: string) => key }),
}));

vi.mock("@/utils/icons", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/utils/icons")>()),
  providerIcon: vi.fn(() => null),
}));

const baseLog = {
  id: 1,
  timestamp: 1_700_000_000,
  request_id: "req-empty-model",
  endpoint: "/v1/messages",
  log_type: "endpoint",
  method: "POST",
  status_code: 200,
  response_time_ms: 1400,
  provider: "OpenRouter",
  api_key_name: "prod-backend",
} as LogListItem;

describe("LogsProxyTable", () => {
  it("renders a dash instead of an empty badge when model is blank", () => {
    const wrapper = mount(LogsProxyTable, {
      props: {
        logs: [{ ...baseLog, model: "" }],
        searchQuery: "",
        detailLoadingId: null,
        rowActionLabel: (log: LogListItem) =>
          `View details for ${log.provider} · ${log.status_code}`,
      },
    });

    const modelCell = wrapper.findAll("tbody td")[2]!;
    expect(modelCell.text()).toBe("—");
    expect(modelCell.find('[data-slot="badge"]').exists()).toBe(false);
    expect(wrapper.find("button[data-row-action]").attributes("aria-label")).toBe(
      "View details for OpenRouter · 200"
    );
  });

  it("lets the provider model subtitle use the full column width instead of 30%", () => {
    const wrapper = mount(LogsProxyTable, {
      props: {
        logs: [
          {
            ...baseLog,
            model: "claude-sonnet-4-5",
            log_metadata: { provider_model_name: "anthropic/claude-sonnet-4.5-20250514" },
          },
        ],
        searchQuery: "",
        detailLoadingId: null,
        rowActionLabel: () => "details",
      },
    });

    const subtitle = wrapper.find("span.truncate");
    expect(subtitle.exists()).toBe(true);
    const allSpans = wrapper.findAll("tbody span");
    const providerSpan = allSpans.find((s) => s.text() === "anthropic/claude-sonnet-4.5-20250514");
    expect(providerSpan).toBeDefined();
    expect(providerSpan!.classes()).not.toContain("max-w-[30%]");
    expect(providerSpan!.classes()).toContain("truncate");
  });
});

describe("LogsAuditTable", () => {
  const auditLog = {
    ...baseLog,
    log_type: "audit",
    action_category: "read",
    resource_type: "provider",
    event_type: "admin_operation",
    endpoint: "/api/config/providers/openrouter-key-id",
    client_ip: "127.0.0.1",
  } as LogListItem;

  it("keeps one clear action label, shows the path tail, and right-aligns latency", () => {
    const wrapper = mount(LogsAuditTable, {
      props: {
        logs: [auditLog],
        searchQuery: "",
        detailLoadingId: null,
        auditListAction: () => "Read Provider",
        rowActionLabel: () => "View details",
      },
    });

    const cells = wrapper.findAll("tbody td");
    // Action cell: method badge + action label, no repeated category badge
    expect(cells[1]!.text()).toBe("POSTRead Provider");
    expect(cells[1]!.text()).not.toContain("logs.audit");
    expect(cells[1]!.text()).not.toContain("Admin Operation");

    // Resource cell: last two segments visible, full endpoint in title
    const resourceSpan = cells[4]!.find("span");
    expect(resourceSpan.text()).toBe("providers/openrouter-key-id");
    expect(resourceSpan.attributes("title")).toBe(auditLog.endpoint);

    // Latency numeric cell carries text-right via TableCellNumeric
    expect(cells[6]!.classes()).toContain("text-right");
  });
});
