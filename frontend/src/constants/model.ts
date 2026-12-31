// Constants shared between frontend and backend model definitions.
// Keep in sync with backend routing mode enum.

export const ROUTING_MODES = ["fast", "auto", "best"] as const;

// Mirrors ModelConfig routing-profile whitelists in config/types/model.py.
export const ROUTING_CAPABILITY_KEYS = [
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
] as const;

export const ROUTING_TIER_KEYS = ["simple", "medium", "complex"] as const;

export const ROUTING_EFFORT_KEYS = [
  "none",
  "minimal",
  "low",
  "medium",
  "high",
  "xhigh",
  "max",
] as const;
