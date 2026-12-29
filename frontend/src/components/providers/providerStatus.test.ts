import { describe, expect, it } from "vitest";
import { circuitStatusFor, providerKeyCount, providerRequiresKey } from "./providerStatus";
import type { ProviderRead } from "@/types/schemas";

function provider(overrides: Partial<ProviderRead> = {}): ProviderRead {
  return { name: "openai", api_keys: [], ...overrides } as ProviderRead;
}

describe("providerStatus", () => {
  it("counts configured keys and flags a missing key", () => {
    expect(providerKeyCount(provider())).toBe(0);
    expect(providerKeyCount(provider({ masked_api_key: "sk-...123" }))).toBe(1);
    expect(
      providerKeyCount(
        provider({
          api_keys: [
            { id: 1, masked_api_key: "a", enabled: true },
            { id: 2, masked_api_key: "b", enabled: true },
          ],
        })
      )
    ).toBe(2);
  });

  it("treats local provider types as keyless", () => {
    expect(providerRequiresKey(provider({ type: "ollama" }))).toBe(false);
    expect(providerRequiresKey(provider({ type: "openai" }))).toBe(true);
  });

  it("aggregates circuit states per provider", () => {
    const circuits = [
      { provider: "openai", state: "closed" },
      { provider: "openai", state: "open" },
      { provider: "anthropic", state: "open" },
    ];
    expect(circuitStatusFor("openai", circuits)).toBe("half_open");
    expect(circuitStatusFor("anthropic", circuits)).toBe("open");
    expect(circuitStatusFor("ollama", circuits)).toBe("idle");
  });
});
