import type { CustomVariable } from "@/adapters/types";
import { RESERVED_BODY_KEYS } from "@/adapters/endpointProfiles";

export type CustomVarIssueCode = "reserved" | "duplicate" | "invalidNumber";

/**
 * Validate panel custom variables and build the wire `customParams` object.
 *
 * Invalid entries are reported by row index and omitted from `params` so a
 * half-typed number or reserved body key never silently reaches `/v1/*`.
 */
export function evaluateCustomVariables(variables: CustomVariable[]): {
  params: Record<string, unknown>;
  issues: Record<number, CustomVarIssueCode>;
} {
  const params: Record<string, unknown> = {};
  const issues: Record<number, CustomVarIssueCode> = {};
  const seenKeys = new Set<string>();

  variables.forEach((variable, index) => {
    const key = variable.key.trim();
    if (!variable.enabled || !key) return;

    if (RESERVED_BODY_KEYS.has(key)) {
      issues[index] = "reserved";
      return;
    }
    if (seenKeys.has(key)) {
      issues[index] = "duplicate";
      return;
    }
    seenKeys.add(key);

    let value: string | number | boolean = variable.value;
    if (variable.type === "number") {
      const trimmed = variable.value.trim();
      const num = Number(trimmed);
      if (!trimmed || !Number.isFinite(num)) {
        issues[index] = "invalidNumber";
        return;
      }
      value = num;
    } else if (variable.type === "boolean") {
      value = variable.value.toLowerCase() === "true" || variable.value === "1";
    }
    params[key] = value;
  });

  return { params, issues };
}

/** Tool `parameters` must be a JSON object (JSON Schema root). */
export function isJsonObjectText(text: string): boolean {
  try {
    const parsed: unknown = JSON.parse(text);
    return typeof parsed === "object" && parsed !== null && !Array.isArray(parsed);
  } catch {
    return false;
  }
}
