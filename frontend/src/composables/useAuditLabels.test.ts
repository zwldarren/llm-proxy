import { describe, expect, it, vi } from "vitest";

vi.mock("vue-i18n", () => ({
  useI18n: () => ({ t: (key: string) => key, te: () => false }),
}));

import { useAuditLabels } from "./useAuditLabels";

describe("useAuditLabels cancelled outcome", () => {
  it("labels a 499 client disconnect as cancelled, not failed", () => {
    const { formatOutcome, outcomeStatus } = useAuditLabels();
    expect(formatOutcome("cancelled")).toBe("Cancelled");
    expect(outcomeStatus("cancelled")).toBe("unknown");
    expect(outcomeStatus("failure")).toBe("warning");
  });
});
