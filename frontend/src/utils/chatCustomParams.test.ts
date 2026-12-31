import { describe, expect, it } from "vitest";
import { evaluateCustomVariables, isJsonObjectText } from "./chatCustomParams";
import type { CustomVariable } from "@/adapters/types";

const v = (partial: Partial<CustomVariable>): CustomVariable => ({
  key: "top_k",
  value: "40",
  type: "string",
  enabled: true,
  ...partial,
});

describe("evaluateCustomVariables", () => {
  it("rejects reserved body keys and omits them from the wire params", () => {
    const { params, issues } = evaluateCustomVariables([
      v({ key: "model", value: "override-me" }),
      v({ key: "stream", value: "false" }),
      v({ key: "top_k", value: "40", type: "number" }),
    ]);
    expect(issues[0]).toBe("reserved");
    expect(issues[1]).toBe("reserved");
    expect(params).toEqual({ top_k: 40 });
  });

  it("flags duplicate keys and keeps only the first enabled occurrence", () => {
    const { params, issues } = evaluateCustomVariables([
      v({ key: "seed", value: "1", type: "number" }),
      v({ key: "seed", value: "2", type: "number" }),
      v({ key: "seed", value: "3", type: "number", enabled: false }),
    ]);
    expect(issues[1]).toBe("duplicate");
    expect(issues[0]).toBeUndefined();
    expect(params).toEqual({ seed: 1 });
  });

  it("flags non-numeric or blank numbers instead of silently sending strings", () => {
    const { params, issues } = evaluateCustomVariables([
      v({ key: "n_bad", value: "abc", type: "number" }),
      v({ key: "n_blank", value: "   ", type: "number" }),
      v({ key: "flag", value: "true", type: "boolean" }),
      v({ key: "disabled", value: "10", type: "number", enabled: false }),
    ]);
    expect(issues[0]).toBe("invalidNumber");
    expect(issues[1]).toBe("invalidNumber");
    expect(params).toEqual({ flag: true });
  });
});

describe("isJsonObjectText", () => {
  it("accepts JSON schema objects and rejects arrays, strings and broken JSON", () => {
    expect(isJsonObjectText('{"type":"object"}')).toBe(true);
    expect(isJsonObjectText("[1,2]")).toBe(false);
    expect(isJsonObjectText('"text"')).toBe(false);
    expect(isJsonObjectText("{ broken")).toBe(false);
  });
});
