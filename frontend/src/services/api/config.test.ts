import { beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("../http", () => ({
  http: {
    get: vi.fn(() => Promise.resolve([])),
    post: vi.fn(() => Promise.resolve({})),
    put: vi.fn(() => Promise.resolve({})),
    delete: vi.fn(() => Promise.resolve({})),
  },
}));

import { http } from "../http";
import { configApi } from "./config";

describe("configApi provider key endpoints", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("reveals an individual provider key under its provider", async () => {
    await configApi.revealProviderKey("my provider", 7);
    expect(http.post).toHaveBeenCalledWith("/api/config/providers/my%20provider/keys/7/reveal", {});
  });

  it("resets an individual key cooldown under its provider", async () => {
    await configApi.resetProviderKeyCooldown("p", 12);
    expect(http.post).toHaveBeenCalledWith("/api/config/providers/p/keys/12/reset", {});
  });

  it("sends the full api_keys list from provider updates", async () => {
    const payload = {
      api_keys: [{ id: 7, label: "primary", weight: 2, enabled: true }],
    };
    await configApi.updateProvider("p", payload);
    expect(http.put).toHaveBeenCalledWith("/api/config/providers/p", payload);
  });
});
