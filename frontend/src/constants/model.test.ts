import { describe, expect, it } from "vitest";
import { DEFAULT_SMART_ROUTING } from "@/constants/defaults";
import { ROUTING_CAPABILITY_KEYS, ROUTING_EFFORT_KEYS, ROUTING_TIER_KEYS } from "@/constants/model";

describe("model routing constants", () => {
  it("mirror the backend routing-profile whitelists", () => {
    expect([...ROUTING_CAPABILITY_KEYS]).toEqual([
      "coding",
      "frontend_ui",
      "graphics_3d",
      "math_reasoning",
      "factual_qa",
      "creative_writing",
      "translation",
      "extraction_format",
      "analysis_strategy",
      "general",
    ]);
    expect([...ROUTING_TIER_KEYS]).toEqual(["simple", "medium", "complex"]);
    expect([...ROUTING_EFFORT_KEYS]).toEqual([
      "none",
      "minimal",
      "low",
      "medium",
      "high",
      "xhigh",
      "max",
    ]);
  });

  it("keep effort default tables keyed by the shared effort list", () => {
    const capabilities = DEFAULT_SMART_ROUTING.capabilities;
    expect(Object.keys(capabilities?.effort_cost_multipliers ?? {})).toEqual([
      ...ROUTING_EFFORT_KEYS,
    ]);
    expect(Object.keys(capabilities?.effort_quality_lifts ?? {})).toEqual([...ROUTING_EFFORT_KEYS]);
  });
});
