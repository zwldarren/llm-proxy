import type { ProviderRead } from "@/types/schemas";

export interface CircuitStateLike {
  provider: string;
  state: "closed" | "open" | "half_open" | string;
}

export type ProviderCircuitStatus = "open" | "half_open" | "closed" | "idle";

/**
 * Aggregate circuit state for a provider. Breakers are keyed per provider +
 * model + key index, so a provider is only "open" when every tracked circuit
 * for it is open; otherwise any open circuit surfaces as half_open attention.
 */
export function circuitStatusFor(
  providerName: string,
  circuits: CircuitStateLike[]
): ProviderCircuitStatus {
  const states = circuits.filter((circuit) => circuit.provider === providerName);
  if (states.length === 0) return "idle";
  if (states.every((c) => c.state === "open")) return "open";
  if (states.some((c) => c.state === "open" || c.state === "half_open")) return "half_open";
  return "closed";
}

/**
 * Local provider types that legitimately run without credentials, so a zero
 * key count is informational rather than a warning.
 */
const KEYLESS_PROVIDER_TYPES = new Set(["ollama"]);

export function providerRequiresKey(provider: ProviderRead): boolean {
  return !KEYLESS_PROVIDER_TYPES.has(provider.type.toLowerCase());
}

/**
 * Count configured keys. `api_keys` is authoritative when present; fall back
 * to `masked_api_key` for rows serialized without the key list.
 */
export function providerKeyCount(provider: ProviderRead): number {
  if (Array.isArray(provider.api_keys) && provider.api_keys.length > 0) {
    return provider.api_keys.length;
  }
  return provider.masked_api_key ? 1 : 0;
}
