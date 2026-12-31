import { STORAGE_KEYS } from "@/constants/storageKeys";
import type { CustomVariable, ToolDefinition } from "@/adapters/types";
import type { ReasoningEffort } from "@/adapters/endpointProfiles";

export interface ChatPresetSnapshot {
  temperature: number;
  temperatureEnabled: boolean;
  maxTokens: number | null;
  maxTokensEnabled: boolean;
  topP: number;
  topPEnabled: boolean;
  frequencyPenalty: number;
  frequencyPenaltyEnabled: boolean;
  presencePenalty: number;
  presencePenaltyEnabled: boolean;
  systemPrompt: string;
  systemPromptEnabled: boolean;
  reasoningEffort: ReasoningEffort | "";
  reasoningEffortEnabled: boolean;
  streamEnabled: boolean;
  customVariables: CustomVariable[];
  tools: ToolDefinition[];
}

/** Built-ins only patch the sampling fields they describe; tools stay intact. */
export type ChatPresetPatch = Partial<ChatPresetSnapshot>;

export interface BuiltinPreset {
  id: string;
  labelKey: string;
  patch: ChatPresetPatch;
}

export interface CustomChatPreset {
  id: string;
  name: string;
  createdAt: number;
  snapshot: ChatPresetSnapshot;
}

export const BUILTIN_PRESETS: readonly BuiltinPreset[] = [
  {
    id: "builtin-balanced",
    labelKey: "chat.presetBuiltinBalanced",
    patch: {
      temperature: 0.7,
      temperatureEnabled: true,
      topP: 1,
      topPEnabled: false,
      frequencyPenalty: 0,
      frequencyPenaltyEnabled: false,
      presencePenalty: 0,
      presencePenaltyEnabled: false,
      streamEnabled: true,
    },
  },
  {
    id: "builtin-precise",
    labelKey: "chat.presetBuiltinPrecise",
    patch: {
      temperature: 0,
      temperatureEnabled: true,
      topP: 1,
      topPEnabled: false,
    },
  },
  {
    id: "builtin-creative",
    labelKey: "chat.presetBuiltinCreative",
    patch: {
      temperature: 1.2,
      temperatureEnabled: true,
      topP: 0.95,
      topPEnabled: true,
    },
  },
];

const MAX_CUSTOM_PRESETS = 20;

const clone = <T>(value: T): T => JSON.parse(JSON.stringify(value)) as T;

export function loadCustomPresets(): CustomChatPreset[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEYS.CHAT_PRESETS);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (item): item is CustomChatPreset =>
        typeof item === "object" &&
        item !== null &&
        typeof (item as CustomChatPreset).id === "string" &&
        typeof (item as CustomChatPreset).name === "string" &&
        typeof (item as CustomChatPreset).snapshot === "object" &&
        (item as CustomChatPreset).snapshot !== null
    );
  } catch {
    return [];
  }
}

const persist = (list: CustomChatPreset[]): CustomChatPreset[] => {
  localStorage.setItem(STORAGE_KEYS.CHAT_PRESETS, JSON.stringify(list));
  return list;
};

/** Saving under an existing name updates that preset in place (most recent first). */
export function saveCustomPreset(name: string, snapshot: ChatPresetSnapshot): CustomChatPreset[] {
  const trimmed = name.trim();
  const rest = loadCustomPresets().filter((p) => p.name !== trimmed);
  const entry: CustomChatPreset = {
    id: `preset_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    name: trimmed,
    createdAt: Date.now(),
    snapshot: clone(snapshot),
  };
  return persist([entry, ...rest].slice(0, MAX_CUSTOM_PRESETS));
}

export function deleteCustomPreset(id: string): CustomChatPreset[] {
  return persist(loadCustomPresets().filter((p) => p.id !== id));
}
