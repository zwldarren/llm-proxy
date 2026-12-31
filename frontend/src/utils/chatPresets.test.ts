import { beforeEach, describe, expect, it } from "vitest";
import {
  BUILTIN_PRESETS,
  deleteCustomPreset,
  loadCustomPresets,
  saveCustomPreset,
  type ChatPresetSnapshot,
} from "./chatPresets";
import { STORAGE_KEYS } from "@/constants/storageKeys";

const snapshot = (overrides: Partial<ChatPresetSnapshot> = {}): ChatPresetSnapshot => ({
  temperature: 0.2,
  temperatureEnabled: true,
  maxTokens: 1024,
  maxTokensEnabled: true,
  topP: 1,
  topPEnabled: false,
  frequencyPenalty: 0,
  frequencyPenaltyEnabled: false,
  presencePenalty: 0,
  presencePenaltyEnabled: false,
  systemPrompt: "be concise",
  systemPromptEnabled: true,
  reasoningEffort: "",
  reasoningEffortEnabled: false,
  streamEnabled: false,
  customVariables: [],
  tools: [],
  ...overrides,
});

describe("chatPresets storage", () => {
  beforeEach(() => localStorage.clear());

  it("saves, reloads, dedupes by name and deletes custom presets", () => {
    expect(loadCustomPresets()).toEqual([]);
    saveCustomPreset("  My baseline  ", snapshot({ temperature: 0.5 }));
    const afterSecond = saveCustomPreset("Other", snapshot({ temperature: 0.9 }));
    expect(afterSecond.map((p) => p.name)).toEqual(["Other", "My baseline"]);

    // Same name updates in place instead of duplicating.
    saveCustomPreset("My baseline", snapshot({ temperature: 0.1 }));
    const loaded = loadCustomPresets();
    expect(loaded).toHaveLength(2);
    expect(loaded[0]?.name).toBe("My baseline");
    expect(loaded[0]?.snapshot.temperature).toBe(0.1);

    deleteCustomPreset(loaded[0]!.id);
    expect(loadCustomPresets().map((p) => p.name)).toEqual(["Other"]);
  });

  it("returns empty on corrupt storage and keeps built-in patches tool-neutral", () => {
    localStorage.setItem(STORAGE_KEYS.CHAT_PRESETS, "{ broken");
    expect(loadCustomPresets()).toEqual([]);
    for (const b of BUILTIN_PRESETS) {
      expect(b.patch.tools).toBeUndefined();
      expect(b.patch.systemPrompt).toBeUndefined();
    }
  });
});
