import { describe, expect, it } from "vitest";
import { auditActionLabel, resourceFromEndpoint } from "./auditAction";

const labels = {
  translate: (key: string) => key,
  formatActionCategory: (value: string | null | undefined) => `verb:${value}`,
  formatResourceType: (value: string | null | undefined) => `object:${value}`,
};

describe("auditActionLabel", () => {
  it("uses the backend classification when both fields are present", () => {
    expect(
      auditActionLabel(
        {
          method: "POST",
          endpoint: "/api/config/sync/pricing",
          action_category: "create",
          resource_type: "config",
        },
        labels
      )
    ).toBe("verb:create object:config");
  });

  it("does not invent an object when the backend has none", () => {
    expect(
      auditActionLabel(
        { method: "DELETE", endpoint: "/api/config/providers", action_category: "delete" },
        labels
      )
    ).toBe("verb:delete");
  });

  it("falls back to a localized method verb for legacy rows", () => {
    expect(auditActionLabel({ method: "POST", endpoint: "/api/config/providers" }, labels)).toBe(
      "logs.audit.verbCreate Providers"
    );
  });

  it("skips numeric tail segments when naming the resource", () => {
    expect(resourceFromEndpoint("/api/config/providers/42")).toBe("Providers");
  });

  it("ignores a query string", () => {
    expect(resourceFromEndpoint("/api/config/providers?page=2")).toBe("Providers");
  });
});
