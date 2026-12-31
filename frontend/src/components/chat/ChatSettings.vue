<script setup lang="ts">
import {
  AlertTriangle,
  Brain,
  ChevronDown,
  Bookmark,
  BookmarkPlus,
  ChevronUp,
  Globe,
  Paintbrush,
  Plus,
  Sliders,
  Sparkles,
  Thermometer,
  Trash2,
  Type,
  Wand2,
  Wrench,
  X,
} from "@lucide/vue";
import { computed, nextTick, ref } from "vue";
import { useI18n } from "vue-i18n";
import { toast } from "vue-sonner";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { NumberInput } from "@/components/ui/number-input";
import { Separator } from "@/components/ui/separator";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Sheet, SheetContent, SheetHeader } from "@/components/ui/sheet";
import type { WebSearchConfig, WebSearchContextSize } from "@/composables/useChat";
import type { CustomVariable, ToolDefinition } from "@/adapters/types";
import {
  SETTING_LABEL_KEYS,
  getEndpointProfile,
  type AdvancedSettingId,
  type ReasoningEffort,
  type SettingEffect,
} from "@/adapters/endpointProfiles";
import { evaluateCustomVariables, isJsonObjectText } from "@/utils/chatCustomParams";
import { SELECTED_CLASS } from "@/lib/controlMetric";
import {
  BUILTIN_PRESETS,
  deleteCustomPreset,
  loadCustomPresets,
  saveCustomPreset,
  type ChatPresetPatch,
  type ChatPresetSnapshot,
  type CustomChatPreset,
} from "@/utils/chatPresets";

const props = defineProps<{
  open: boolean;
  /** Selected protocol endpoint; drives every per-protocol hint in this panel. */
  endpoint: string;
  /** What the next request will do with the configured values. */
  effects: SettingEffect[];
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
  webSearch: WebSearchConfig;
  /** Tri-state: null = unknown (non-admin or not loaded), false = warn the user. */
  serverWebSearchEnabled?: boolean | null;
}>();

const emit = defineEmits<{
  (e: "update:open", value: boolean): void;
  (e: "update:temperature", value: number): void;
  (e: "update:temperatureEnabled", value: boolean): void;
  (e: "update:maxTokens", value: number | null): void;
  (e: "update:maxTokensEnabled", value: boolean): void;
  (e: "update:topP", value: number): void;
  (e: "update:topPEnabled", value: boolean): void;
  (e: "update:frequencyPenalty", value: number): void;
  (e: "update:frequencyPenaltyEnabled", value: boolean): void;
  (e: "update:presencePenalty", value: number): void;
  (e: "update:presencePenaltyEnabled", value: boolean): void;
  (e: "update:systemPrompt", value: string): void;
  (e: "update:systemPromptEnabled", value: boolean): void;
  (e: "update:reasoningEffort", value: ReasoningEffort | ""): void;
  (e: "update:reasoningEffortEnabled", value: boolean): void;
  (e: "update:streamEnabled", value: boolean): void;
  (e: "update:customVariables", value: CustomVariable[]): void;
  (e: "update:tools", value: ToolDefinition[]): void;
  (e: "update:webSearch", value: WebSearchConfig): void;
  (e: "apply-preset", value: { label: string; patch: ChatPresetPatch }): void;
  (e: "reset"): void;
}>();

const { t } = useI18n();

type ReasoningEffortValue = ReasoningEffort | "";

const isOpen = computed({
  get: () => props.open,
  set: (value: boolean) => emit("update:open", value),
});

const emitUpdate = (name: keyof typeof props, value: unknown) => {
  (emit as (e: string, v: unknown) => void)(`update:${name}`, value);
};

function syncProp<T>(name: keyof typeof props) {
  return computed<T>({
    get: () => props[name] as T,
    set: (value: T) => emitUpdate(name, value),
  });
}

const localTemperature = syncProp<number>("temperature");
const localTemperatureEnabled = syncProp<boolean>("temperatureEnabled");
const localMaxTokens = syncProp<number | null>("maxTokens");
const localMaxTokensEnabled = syncProp<boolean>("maxTokensEnabled");
const localTopP = syncProp<number>("topP");
const localTopPEnabled = syncProp<boolean>("topPEnabled");
const localFrequencyPenalty = syncProp<number>("frequencyPenalty");
const localFrequencyPenaltyEnabled = syncProp<boolean>("frequencyPenaltyEnabled");
const localPresencePenalty = syncProp<number>("presencePenalty");
const localPresencePenaltyEnabled = syncProp<boolean>("presencePenaltyEnabled");
const localSystemPrompt = syncProp<string>("systemPrompt");
const localSystemPromptEnabled = syncProp<boolean>("systemPromptEnabled");
const localReasoningEffort = syncProp<ReasoningEffortValue>("reasoningEffort");
const localReasoningEffortEnabled = syncProp<boolean>("reasoningEffortEnabled");
const localStreamEnabled = syncProp<boolean>("streamEnabled");
const localCustomVariables = syncProp<CustomVariable[]>("customVariables");
const localTools = syncProp<ToolDefinition[]>("tools");
const localWebSearch = syncProp<WebSearchConfig>("webSearch");

// ---- Presets ---------------------------------------------------------------
const selectedBuiltinId = ref("");
const customPresets = ref<CustomChatPreset[]>(loadCustomPresets());
const showPresetSave = ref(false);
const presetNameInput = ref("");

const buildCurrentSnapshot = (): ChatPresetSnapshot =>
  JSON.parse(
    JSON.stringify({
      temperature: props.temperature,
      temperatureEnabled: props.temperatureEnabled,
      maxTokens: props.maxTokens,
      maxTokensEnabled: props.maxTokensEnabled,
      topP: props.topP,
      topPEnabled: props.topPEnabled,
      frequencyPenalty: props.frequencyPenalty,
      frequencyPenaltyEnabled: props.frequencyPenaltyEnabled,
      presencePenalty: props.presencePenalty,
      presencePenaltyEnabled: props.presencePenaltyEnabled,
      systemPrompt: props.systemPrompt,
      systemPromptEnabled: props.systemPromptEnabled,
      reasoningEffort: props.reasoningEffort,
      reasoningEffortEnabled: props.reasoningEffortEnabled,
      streamEnabled: props.streamEnabled,
      customVariables: props.customVariables,
      tools: props.tools,
    })
  ) as ChatPresetSnapshot;

const applyBuiltin = (id: string) => {
  const preset = BUILTIN_PRESETS.find((b) => b.id === id);
  selectedBuiltinId.value = "";
  if (!preset) return;
  emit("apply-preset", { label: t(preset.labelKey), patch: preset.patch });
};

const applyCustom = (preset: CustomChatPreset) => {
  emit("apply-preset", { label: preset.name, patch: preset.snapshot });
};

const confirmSavePreset = () => {
  const name = presetNameInput.value.trim();
  if (!name) return;
  customPresets.value = saveCustomPreset(name, buildCurrentSnapshot());
  presetNameInput.value = "";
  showPresetSave.value = false;
  toast.success(t("chat.presetSaved", { name }));
};

const removeCustomPreset = (id: string) => {
  customPresets.value = deleteCustomPreset(id);
};

const PREDEFINED_TOOLS = [
  {
    label: "Weather Tool",
    name: "get_current_weather",
    description: "Get the current weather for a location",
    parameters: JSON.stringify(
      {
        type: "object",
        properties: {
          location: {
            type: "string",
            description: "The city and state, e.g. San Francisco, CA",
          },
          unit: {
            type: "string",
            enum: ["celsius", "fahrenheit"],
          },
        },
        required: ["location"],
      },
      null,
      2
    ),
  },
  {
    label: "Stock Tool",
    name: "get_stock_price",
    description: "Get the current stock price for a ticker symbol",
    parameters: JSON.stringify(
      {
        type: "object",
        properties: {
          ticker: {
            type: "string",
            description: "The stock ticker symbol, e.g. GOOG",
          },
        },
        required: ["ticker"],
      },
      null,
      2
    ),
  },
];

const addTool = () => {
  const newList = [
    ...localTools.value,
    {
      name: "new_tool",
      description: "Description of the tool",
      parameters: JSON.stringify(
        {
          type: "object",
          properties: {
            param1: { type: "string", description: "Parameter description" },
          },
          required: ["param1"],
        },
        null,
        2
      ),
      enabled: true,
    },
  ];
  emit("update:tools", newList);
};

const addPredefinedTool = (tmpl: (typeof PREDEFINED_TOOLS)[number]) => {
  const newList = [
    ...localTools.value,
    {
      name: tmpl.name,
      description: tmpl.description,
      parameters: tmpl.parameters,
      enabled: true,
    },
  ];
  emit("update:tools", newList);
};

const removeTool = (index: number) => {
  emit(
    "update:tools",
    localTools.value.filter((_, i) => i !== index)
  );
};

const updateTool = (
  index: number,
  field: keyof ToolDefinition,
  value: ToolDefinition[keyof ToolDefinition]
) => {
  emit(
    "update:tools",
    localTools.value.map((tool, i) => (i === index ? { ...tool, [field]: value } : tool))
  );
};

const addCustomVariable = () => {
  const newList = [
    ...localCustomVariables.value,
    { key: "", value: "", type: "string" as const, enabled: true },
  ];
  emit("update:customVariables", newList);
};

const removeCustomVariable = (index: number) => {
  emit(
    "update:customVariables",
    localCustomVariables.value.filter((_, i) => i !== index)
  );
};

const updateCustomVariable = (
  index: number,
  field: keyof CustomVariable,
  value: CustomVariable[keyof CustomVariable]
) => {
  emit(
    "update:customVariables",
    localCustomVariables.value.map((v, i) => (i === index ? { ...v, [field]: value } : v))
  );
};

const updateCustomVariableType = (index: number, type: CustomVariable["type"]) => {
  emit(
    "update:customVariables",
    localCustomVariables.value.map((v, i) =>
      i === index ? { ...v, type, value: type === "boolean" ? "true" : "" } : v
    )
  );
};

const updateWebSearch = (
  field: keyof WebSearchConfig,
  value: WebSearchConfig[keyof WebSearchConfig]
) => {
  emit("update:webSearch", { ...localWebSearch.value, [field]: value });
};

const profile = computed(() => getEndpointProfile(props.endpoint));

const supportsFrequencyPenalty = computed(() => profile.value.fields.frequencyPenalty !== null);
const supportsPresencePenalty = computed(() => profile.value.fields.presencePenalty !== null);

/** Web search knobs that only exist on one of the three protocols. */
const supportsWebSearchMaxUses = computed(() => profile.value.path === "/v1/messages");
const supportsWebSearchContextSize = computed(() => profile.value.path !== "/v1/messages");
const supportsWebSearchSources = computed(() => profile.value.path === "/v1/responses");

const REASONING_EFFORTS: ReasoningEffort[] = [
  "none",
  "minimal",
  "low",
  "medium",
  "high",
  "xhigh",
  "max",
];

const reasoningHelpKey = computed(() => {
  if (profile.value.path === "/v1/responses") return "chat.reasoningHelpResponses";
  if (profile.value.path === "/v1/messages") return "chat.reasoningHelpAnthropic";
  return "chat.reasoningEffortHelp";
});

/** Notes the panel renders in amber because the endpoint changed the value. */
const WARNING_NOTE_KEYS = new Set([
  "chat.settingsEffects.temperatureClamped",
  "chat.settingsEffects.notSentByEndpoint",
  "chat.settingsEffects.customParamRejected",
]);

/** Per-setting note for the configured values, keyed by panel control id. */
const panelNotes = computed(() => {
  const notes: Record<
    string,
    { key: string; params: Record<string, string | number>; warn: boolean }
  > = {};
  for (const effect of props.effects) {
    if (!effect.noteKey) continue;
    // Custom param warnings belong on their own row, not repeated above.
    if (effect.id === "customParams") continue;
    notes[effect.id] = {
      key: effect.noteKey,
      params: effect.noteParams ?? {},
      warn: WARNING_NOTE_KEYS.has(effect.noteKey) || effect.status !== "sent",
    };
  }
  return notes;
});

const customVarEvaluation = computed(() => evaluateCustomVariables(localCustomVariables.value));
const customVarIssues = computed(() => customVarEvaluation.value.issues);

const issueMessage = (index: number): string => {
  const issue = customVarIssues.value[index];
  if (issue === "reserved") {
    return t("chat.customParamReservedInline", {
      key: localCustomVariables.value[index]?.key.trim(),
    });
  }
  if (issue === "duplicate") return t("chat.customParamDuplicate");
  if (issue === "invalidNumber") return t("chat.customParamInvalidNumber");
  return "";
};

/** Wire fields the panel already sends when their toggle is on. */
const enabledPanelFields = computed(() => {
  const f = profile.value.fields;
  return new Set(
    [
      localSystemPromptEnabled.value && localSystemPrompt.value.trim() ? f.systemPrompt : null,
      localTemperatureEnabled.value ? "temperature" : null,
      localMaxTokensEnabled.value ? f.maxTokens : null,
      localTopPEnabled.value ? "top_p" : null,
      localFrequencyPenaltyEnabled.value && f.frequencyPenalty ? f.frequencyPenalty : null,
      localPresencePenaltyEnabled.value && f.presencePenalty ? f.presencePenalty : null,
      localReasoningEffortEnabled.value && localReasoningEffort.value
        ? profile.value.path === "/v1/responses"
          ? "reasoning"
          : "reasoning_effort"
        : null,
    ].filter(Boolean)
  );
});

const customParamConflict = (variable: CustomVariable): string | null => {
  const key = variable.key.trim();
  if (!key || !enabledPanelFields.value.has(key)) return null;
  // Non-chat endpoints reject some fields upstream too; the warning stays factual.
  return key;
};

const toolJsonErrors = computed(() =>
  localTools.value.map((tool) => !isJsonObjectText(tool.parameters))
);

const effectLabel = (effect: SettingEffect) =>
  effect.id === "customParams" && effect.key ? effect.key : t(SETTING_LABEL_KEYS[effect.id]);

const sentEffects = computed(() => props.effects.filter((effect) => effect.status === "sent"));
const ignoredEffects = computed(() => props.effects.filter((effect) => effect.status !== "sent"));

const settingsBody = ref<HTMLElement | null>(null);

/** Jump to (and focus) the control behind an ignored/rejected footer chip. */
const focusIgnored = async (effect: SettingEffect) => {
  await nextTick();
  const root = settingsBody.value;
  if (!root) return;
  const target =
    effect.id === "customParams" && effect.key
      ? root.querySelector<HTMLElement>(`[data-custom-key="${CSS.escape(effect.key)}"]`)
      : root.querySelector<HTMLElement>(`[data-setting-anchor="${effect.id}"]`);
  if (!target) return;
  target.scrollIntoView?.({ behavior: "smooth", block: "center" });
  const focusable = target.querySelector<HTMLElement>(
    "button:not([disabled]), input:not([disabled]), textarea:not([disabled])"
  );
  if (focusable) {
    focusable.focus({ preventScroll: true });
  } else {
    // The whole control may be endpoint-disabled; focus the group so screen
    // readers still land on it and give a brief visual highlight.
    target.setAttribute("tabindex", "-1");
    target.classList.add("rounded-lg", "ring-2", "ring-status-warning/60");
    target.focus({ preventScroll: true });
    setTimeout(() => {
      target.classList.remove("ring-2", "ring-status-warning/60");
      target.removeAttribute("tabindex");
    }, 1600);
  }
};
</script>

<template>
  <Sheet v-model:open="isOpen">
    <SheetContent side="right" size="sm" :show-close-button="false" class="chat-settings-sheet">
      <SheetHeader :icon="Sliders" :title="t('chat.advancedSettings')">
        <template #description>
          <span class="font-mono text-xs">{{ profile.path }}</span>
        </template>
        <template #actions>
          <Button
            variant="ghost"
            size="sm"
            class="px-2 text-xs text-muted-foreground hover:text-foreground"
            @click="emit('reset')"
          >
            <Paintbrush class="w-3 h-3 mr-1" />
            {{ t("chat.resetSettings") }}
          </Button>
        </template>
      </SheetHeader>

      <!-- Single scroll container: no nested inner scroll lists. -->
      <div ref="settingsBody" class="flex-1 overflow-y-auto p-4 sm:px-6 space-y-5">
        <!-- Presets: built-in sampling baselines plus user-saved scenarios -->
        <div
          class="rounded-lg border border-border/50 bg-background/45 p-3 space-y-2.5"
          data-test="preset-panel"
        >
          <div class="flex items-center justify-between gap-2">
            <span class="text-xs font-semibold text-foreground flex items-center gap-1.5">
              <Bookmark class="w-3.5 h-3.5 text-primary" />
              {{ t("chat.presets") }}
            </span>
            <Button
              variant="ghost"
              size="sm"
              class="h-7 px-2 text-xs text-muted-foreground hover:text-foreground"
              @click="showPresetSave = !showPresetSave"
            >
              <BookmarkPlus class="w-3 h-3 mr-1" />
              {{ t("chat.savePreset") }}
            </Button>
          </div>

          <Select
            :model-value="selectedBuiltinId"
            @update:model-value="(v) => applyBuiltin(String(v))"
          >
            <SelectTrigger class="h-8 text-xs" :aria-label="t('chat.presetPlaceholder')">
              <SelectValue :placeholder="t('chat.presetPlaceholder')" />
            </SelectTrigger>
            <SelectContent>
              <SelectItem v-for="b in BUILTIN_PRESETS" :key="b.id" :value="b.id">
                {{ t(b.labelKey) }}
              </SelectItem>
            </SelectContent>
          </Select>

          <div v-if="showPresetSave" class="flex items-center gap-1.5">
            <Input
              v-model="presetNameInput"
              :placeholder="t('chat.presetNamePlaceholder')"
              :aria-label="t('chat.presetNamePlaceholder')"
              class="h-8 text-xs"
              @keydown.enter="confirmSavePreset"
            />
            <Button
              size="sm"
              class="h-8 shrink-0 text-xs"
              :disabled="!presetNameInput.trim()"
              @click="confirmSavePreset"
            >
              {{ t("common.save") }}
            </Button>
          </div>

          <div v-if="customPresets.length > 0" class="flex flex-wrap gap-1.5">
            <div
              v-for="p in customPresets"
              :key="p.id"
              class="flex items-center overflow-hidden rounded-md border border-border/60 bg-muted/20 text-xs"
            >
              <button
                type="button"
                class="px-2 py-1 text-foreground hover:bg-muted/50 transition-colors"
                :title="t('chat.applyPresetTitle')"
                @click="applyCustom(p)"
              >
                {{ p.name }}
              </button>
              <button
                type="button"
                class="border-l border-border/40 px-1.5 py-1 text-muted-foreground hover:text-destructive transition-colors"
                :aria-label="t('chat.deletePreset', { name: p.name })"
                @click="removeCustomPreset(p.id)"
              >
                <X class="w-3 h-3" />
              </button>
            </div>
          </div>
        </div>

        <h2 class="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
          {{ t("chat.generationGroup") }}
        </h2>

        <!-- Stream / Non-stream transport mode -->
        <div class="space-y-2" data-setting-anchor="stream">
          <Label class="text-xs font-medium text-foreground">{{ t("chat.streamMode") }}</Label>
          <div
            class="grid grid-cols-2 gap-1.5 rounded-lg border border-border/50 bg-muted/20 p-1"
            role="radiogroup"
            :aria-label="t('chat.streamMode')"
          >
            <button
              type="button"
              role="radio"
              :aria-checked="localStreamEnabled"
              class="rounded-md border border-transparent px-2.5 py-1.5 text-xs font-medium text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50"
              :class="localStreamEnabled ? SELECTED_CLASS : ''"
              @click="localStreamEnabled = true"
            >
              {{ t("chat.streamModeStream") }}
            </button>
            <button
              type="button"
              role="radio"
              :aria-checked="!localStreamEnabled"
              class="rounded-md border border-transparent px-2.5 py-1.5 text-xs font-medium text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50"
              :class="!localStreamEnabled ? SELECTED_CLASS : ''"
              @click="localStreamEnabled = false"
            >
              {{ t("chat.streamModeNonStream") }}
            </button>
          </div>
          <p class="text-xs text-muted-foreground leading-relaxed">
            {{
              localStreamEnabled
                ? t("chat.streamModeStreamHelp")
                : t("chat.streamModeNonStreamHelp")
            }}
          </p>
        </div>

        <!-- System Prompt -->
        <div class="space-y-2" data-setting-anchor="systemPrompt">
          <div class="flex items-center justify-between">
            <Label class="text-xs font-medium flex items-center gap-2">
              <Wand2 class="w-3.5 h-3.5 text-action-violet" />
              {{ t("chat.systemPrompt") }}
              <span class="font-mono text-xs font-normal text-muted-foreground">
                → {{ profile.fields.systemPrompt }}
              </span>
            </Label>
            <Switch v-model="localSystemPromptEnabled" :aria-label="t('chat.systemPrompt')" />
          </div>
          <Textarea
            v-model="localSystemPrompt"
            :aria-label="t('chat.systemPrompt')"
            :placeholder="t('chat.systemPromptPlaceholder')"
            :disabled="!localSystemPromptEnabled"
            class="min-h-20 text-sm bg-background/60 border-border/50 resize-none"
            rows="3"
          />
          <p class="text-xs text-muted-foreground">{{ t("chat.systemPromptHelp") }}</p>
        </div>

        <!-- Temperature -->
        <div class="space-y-2" data-setting-anchor="temperature">
          <div class="flex items-center justify-between">
            <Label class="text-xs font-medium flex items-center gap-2">
              <Thermometer class="w-3.5 h-3.5 text-action-amber" />
              {{ t("chat.temperature") }}
              <span class="font-mono text-xs font-normal text-muted-foreground">→ temperature</span>
            </Label>
            <div class="flex items-center gap-2">
              <span
                class="rounded border border-border/60 px-1.5 py-0.5 font-mono text-xs"
                :class="localTemperatureEnabled ? 'text-foreground' : 'text-muted-foreground'"
              >
                {{ localTemperature.toFixed(2) }}
              </span>
              <Switch v-model="localTemperatureEnabled" :aria-label="t('chat.temperature')" />
            </div>
          </div>
          <Slider
            :aria-label="t('chat.temperature')"
            :model-value="[localTemperature]"
            @update:model-value="localTemperature = ($event as number[])[0] ?? 0"
            :min="0"
            :max="profile.temperatureMax"
            :step="0.01"
            :disabled="!localTemperatureEnabled"
            class="w-full"
          />
          <div class="flex justify-between text-xs text-muted-foreground">
            <span>{{ t("chat.precise") }}</span>
            <span>{{ t("chat.creative") }}</span>
          </div>
          <p
            v-if="panelNotes.temperature"
            class="text-xs"
            :class="panelNotes.temperature.warn ? 'text-status-warning' : 'text-muted-foreground'"
          >
            {{ t(panelNotes.temperature.key, panelNotes.temperature.params) }}
          </p>
        </div>

        <!-- Max Tokens -->
        <div class="space-y-2" data-setting-anchor="maxTokens">
          <div class="flex items-center justify-between">
            <Label class="text-xs font-medium flex items-center gap-2">
              <Type class="w-3.5 h-3.5 text-action-blue" />
              {{ t("chat.maxTokens") }}
              <span class="font-mono text-xs font-normal text-muted-foreground">
                → {{ profile.fields.maxTokens }}
              </span>
            </Label>
            <div class="flex items-center gap-2">
              <span class="font-mono text-xs text-muted-foreground">
                <template v-if="localMaxTokensEnabled && localMaxTokens">{{
                  localMaxTokens
                }}</template>
                <template v-else-if="localMaxTokensEnabled">{{ t("chat.unlimited") }}</template>
              </span>
              <Switch v-model="localMaxTokensEnabled" :aria-label="t('chat.maxTokens')" />
            </div>
          </div>
          <NumberInput
            v-model.number="localMaxTokens"
            :aria-label="t('chat.maxTokens')"
            :placeholder="t('chat.maxTokensPlaceholder')"
            :disabled="!localMaxTokensEnabled"
            class="h-9 text-sm bg-background/60 border-border/50 font-mono"
            min="1"
          />
          <p class="text-xs text-muted-foreground">{{ t("chat.maxTokensHelp") }}</p>
        </div>

        <!-- Top P -->
        <div class="space-y-2" data-setting-anchor="topP">
          <div class="flex items-center justify-between">
            <Label class="text-xs font-medium flex items-center gap-2">
              <Sparkles class="w-3.5 h-3.5 text-action-amber" />
              {{ t("chat.topP") }}
              <span class="font-mono text-xs font-normal text-muted-foreground">→ top_p</span>
            </Label>
            <div class="flex items-center gap-2">
              <span
                class="rounded border border-border/60 px-1.5 py-0.5 font-mono text-xs"
                :class="localTopPEnabled ? 'text-foreground' : 'text-muted-foreground'"
              >
                {{ localTopP.toFixed(2) }}
              </span>
              <Switch v-model="localTopPEnabled" :aria-label="t('chat.topP')" />
            </div>
          </div>
          <Slider
            :aria-label="t('chat.topP')"
            :model-value="[localTopP]"
            @update:model-value="localTopP = ($event as number[])[0] ?? 0"
            :min="0"
            :max="1"
            :step="0.01"
            :disabled="!localTopPEnabled"
            class="w-full"
          />
          <p class="text-xs text-muted-foreground">{{ t("chat.topPHelp") }}</p>
        </div>

        <!-- Frequency Penalty -->
        <div class="space-y-2" data-setting-anchor="frequencyPenalty">
          <div class="flex items-center justify-between">
            <Label class="text-xs font-medium flex items-center gap-2">
              <ChevronDown class="w-3.5 h-3.5 text-action-blue" />
              {{ t("chat.frequencyPenalty") }}
            </Label>
            <Switch
              v-model="localFrequencyPenaltyEnabled"
              :aria-label="t('chat.frequencyPenalty')"
              :disabled="!supportsFrequencyPenalty"
            />
          </div>
          <Slider
            :aria-label="t('chat.frequencyPenalty')"
            :model-value="[localFrequencyPenalty]"
            @update:model-value="localFrequencyPenalty = ($event as number[])[0] ?? 0"
            :min="-2"
            :max="2"
            :step="0.01"
            :disabled="!localFrequencyPenaltyEnabled || !supportsFrequencyPenalty"
            class="w-full"
          />
          <p v-if="supportsFrequencyPenalty" class="text-xs text-muted-foreground">
            {{ t("chat.frequencyPenaltyHelp") }}
          </p>
          <p v-else class="text-xs text-status-warning">
            {{ t("chat.notSentByEndpoint", { endpoint: profile.path }) }}
          </p>
        </div>

        <!-- Presence Penalty -->
        <div class="space-y-2" data-setting-anchor="presencePenalty">
          <div class="flex items-center justify-between">
            <Label class="text-xs font-medium flex items-center gap-2">
              <ChevronUp class="w-3.5 h-3.5 text-muted-foreground" />
              {{ t("chat.presencePenalty") }}
            </Label>
            <Switch
              v-model="localPresencePenaltyEnabled"
              :aria-label="t('chat.presencePenalty')"
              :disabled="!supportsPresencePenalty"
            />
          </div>
          <Slider
            :aria-label="t('chat.presencePenalty')"
            :model-value="[localPresencePenalty]"
            @update:model-value="localPresencePenalty = ($event as number[])[0] ?? 0"
            :min="-2"
            :max="2"
            :step="0.01"
            :disabled="!localPresencePenaltyEnabled || !supportsPresencePenalty"
            class="w-full"
          />
          <p v-if="supportsPresencePenalty" class="text-xs text-muted-foreground">
            {{ t("chat.presencePenaltyHelp") }}
          </p>
          <p v-else class="text-xs text-status-warning">
            {{ t("chat.notSentByEndpoint", { endpoint: profile.path }) }}
          </p>
        </div>

        <!-- Reasoning Effort -->
        <div class="space-y-2" data-setting-anchor="reasoningEffort">
          <div class="flex items-center justify-between">
            <Label class="text-xs font-medium flex items-center gap-2">
              <Brain class="w-3.5 h-3.5 text-action-violet" />
              {{ t("chat.reasoningEffort") }}
            </Label>
            <Switch v-model="localReasoningEffortEnabled" :aria-label="t('chat.reasoningEffort')" />
          </div>
          <Select
            :model-value="localReasoningEffort"
            @update:model-value="localReasoningEffort = $event as ReasoningEffortValue"
            :disabled="!localReasoningEffortEnabled"
          >
            <SelectTrigger class="h-9 text-sm" :aria-label="t('chat.reasoningEffort')">
              <SelectValue :placeholder="t('chat.reasoningEffortDefault')" />
            </SelectTrigger>
            <SelectContent>
              <SelectItem v-for="effort in REASONING_EFFORTS" :key="effort" :value="effort">
                {{ effort }}
              </SelectItem>
            </SelectContent>
          </Select>
          <p class="text-xs text-muted-foreground">{{ t(reasoningHelpKey) }}</p>
        </div>

        <Separator class="border-border/50" />

        <!-- Web Search Section -->
        <div class="space-y-3" data-setting-anchor="webSearch">
          <div class="flex items-center justify-between">
            <Label class="text-xs font-semibold flex items-center gap-2">
              <Globe class="w-3.5 h-3.5 text-action-blue" />
              {{ t("chat.webSearch") }}
            </Label>
            <Switch
              :model-value="localWebSearch.enabled"
              :aria-label="t('chat.webSearch')"
              @update:model-value="updateWebSearch('enabled', $event)"
            />
          </div>

          <p class="text-xs text-muted-foreground leading-relaxed">
            {{ t("chat.webSearchHelp") }}
          </p>

          <!-- Only warn about server interception when search is actually on. -->
          <p
            v-if="localWebSearch.enabled && serverWebSearchEnabled === false"
            class="text-xs text-status-warning leading-relaxed flex items-start gap-1.5"
            role="status"
          >
            <AlertTriangle class="w-3.5 h-3.5 shrink-0 mt-px" />
            <span>{{ t("chat.webSearchServerDisabledHelp") }}</span>
          </p>
          <p
            v-else-if="localWebSearch.enabled && serverWebSearchEnabled == null"
            class="text-xs text-muted-foreground leading-relaxed"
          >
            {{ t("chat.webSearchStatusUnknownHelp") }}
          </p>

          <div class="space-y-3">
            <!-- Anthropic: max_uses -->
            <div class="space-y-1">
              <div class="flex items-center justify-between">
                <Label class="text-xs text-muted-foreground">{{
                  t("chat.webSearchMaxUses")
                }}</Label>
                <Switch
                  :model-value="localWebSearch.maxUses !== null"
                  :aria-label="t('chat.webSearchMaxUses')"
                  @update:model-value="updateWebSearch('maxUses', $event ? 5 : null)"
                  :disabled="!localWebSearch.enabled || !supportsWebSearchMaxUses"
                />
              </div>
              <NumberInput
                v-if="localWebSearch.maxUses !== null"
                :model-value="localWebSearch.maxUses"
                @update:model-value="updateWebSearch('maxUses', $event)"
                :aria-label="t('chat.webSearchMaxUses')"
                min="1"
                max="100"
                step="1"
                :disabled="!localWebSearch.enabled || !supportsWebSearchMaxUses"
                class="h-8 text-xs bg-background"
              />
              <p v-if="!localWebSearch.enabled" class="text-xs text-muted-foreground">
                {{ t("chat.webSearchEnableForSubOptions") }}
              </p>
              <p v-else-if="supportsWebSearchMaxUses" class="text-xs text-muted-foreground">
                {{ t("chat.webSearchMaxUsesHelp") }}
              </p>
              <p v-else class="text-xs text-status-warning">
                {{ t("chat.notSentByEndpoint", { endpoint: profile.path }) }}
              </p>
            </div>

            <!-- OpenAI: search_context_size -->
            <div class="space-y-1">
              <Label class="text-xs text-muted-foreground">{{
                t("chat.webSearchContextSize")
              }}</Label>
              <Select
                :model-value="localWebSearch.searchContextSize"
                @update:model-value="
                  updateWebSearch('searchContextSize', $event as WebSearchContextSize)
                "
                :disabled="!localWebSearch.enabled || !supportsWebSearchContextSize"
              >
                <SelectTrigger class="h-8 text-xs" :aria-label="t('chat.webSearchContextSize')">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="low">{{ t("chat.webSearchContextLow") }}</SelectItem>
                  <SelectItem value="medium">{{ t("chat.webSearchContextMedium") }}</SelectItem>
                  <SelectItem value="high">{{ t("chat.webSearchContextHigh") }}</SelectItem>
                </SelectContent>
              </Select>
              <p
                v-if="localWebSearch.enabled && supportsWebSearchContextSize"
                class="text-xs text-muted-foreground"
              >
                {{ t("chat.webSearchContextSizeHelp") }}
              </p>
              <p
                v-else-if="localWebSearch.enabled && !supportsWebSearchContextSize"
                class="text-xs text-status-warning"
              >
                {{ t("chat.notSentByEndpoint", { endpoint: profile.path }) }}
              </p>
            </div>

            <!-- Responses: include sources -->
            <div class="space-y-1">
              <div class="flex items-center justify-between">
                <Label class="text-xs text-muted-foreground">{{
                  t("chat.webSearchIncludeSources")
                }}</Label>
                <Switch
                  :model-value="localWebSearch.includeSources"
                  :aria-label="t('chat.webSearchIncludeSources')"
                  @update:model-value="updateWebSearch('includeSources', $event)"
                  :disabled="!localWebSearch.enabled || !supportsWebSearchSources"
                />
              </div>
              <p
                v-if="localWebSearch.enabled && !supportsWebSearchSources"
                class="text-xs text-status-warning"
              >
                {{ t("chat.notSentByEndpoint", { endpoint: profile.path }) }}
              </p>
            </div>
          </div>
        </div>

        <Separator class="border-border/50" />

        <!-- Custom Variables Section -->
        <div class="space-y-3" data-setting-anchor="customParams">
          <div class="flex items-center justify-between">
            <Label class="text-xs font-semibold text-muted-foreground flex items-center gap-2">
              <Sparkles class="w-3.5 h-3.5 text-action-amber" />
              {{ t("chat.customVariables") }}
            </Label>
            <Button variant="outline" size="sm" class="h-7 px-2 text-xs" @click="addCustomVariable">
              <Plus class="w-3 h-3 mr-1" />
              {{ t("chat.add") }}
            </Button>
          </div>

          <div
            v-if="localCustomVariables.length === 0"
            class="text-center py-4 border border-dashed border-border/60 rounded-lg bg-muted/10"
          >
            <p class="text-xs text-muted-foreground">
              {{ t("chat.noCustomVariables") }}
            </p>
          </div>

          <div v-else class="space-y-3">
            <div
              v-for="(v, index) in localCustomVariables"
              :key="index"
              :data-custom-key="v.key.trim()"
              class="p-2.5 border rounded-lg bg-muted/10 space-y-2 animate-in fade-in slide-in-from-top-1 duration-200"
              :class="customVarIssues[index] ? 'border-status-error/50' : 'border-border/50'"
            >
              <div class="flex items-center justify-between gap-2">
                <div class="flex items-center gap-1.5">
                  <Switch
                    :model-value="v.enabled"
                    :aria-label="t('chat.enabled')"
                    @update:model-value="updateCustomVariable(index, 'enabled', $event)"
                  />
                  <span class="text-xs font-medium text-muted-foreground">
                    {{ v.enabled ? t("chat.enabled") : t("chat.disabled") }}
                  </span>
                </div>
                <Button
                  variant="ghost"
                  size="icon"
                  class="h-6 w-6 text-muted-foreground hover:text-destructive"
                  :aria-label="t('common.delete')"
                  @click="removeCustomVariable(index)"
                >
                  <Trash2 class="w-3.5 h-3.5" />
                </Button>
              </div>

              <div class="grid grid-cols-2 gap-2">
                <div class="space-y-1">
                  <Label class="text-xs text-muted-foreground">{{ t("chat.variableKey") }}</Label>
                  <Input
                    :model-value="v.key"
                    :aria-label="t('chat.variableKey')"
                    @update:model-value="updateCustomVariable(index, 'key', $event as string)"
                    :placeholder="t('chat.variableKeyPlaceholder')"
                    class="h-7 text-xs bg-background font-mono"
                  />
                </div>
                <div class="space-y-1">
                  <Label class="text-xs text-muted-foreground">{{ t("chat.variableType") }}</Label>
                  <Select
                    :model-value="v.type"
                    @update:model-value="
                      updateCustomVariableType(index, $event as CustomVariable['type'])
                    "
                  >
                    <SelectTrigger class="h-7 text-xs" :aria-label="t('chat.variableType')">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="string">{{ t("chat.variableTypeString") }}</SelectItem>
                      <SelectItem value="number">{{ t("chat.variableTypeNumber") }}</SelectItem>
                      <SelectItem value="boolean">{{ t("chat.variableTypeBoolean") }}</SelectItem>
                    </SelectContent>
                  </Select>
                </div>
              </div>

              <div class="space-y-1">
                <Label class="text-xs text-muted-foreground">{{ t("chat.variableValue") }}</Label>
                <Input
                  v-if="v.type !== 'boolean'"
                  :model-value="v.value"
                  :aria-label="t('chat.variableValue')"
                  @update:model-value="updateCustomVariable(index, 'value', $event as string)"
                  :placeholder="
                    v.type === 'number'
                      ? t('chat.variableNumberPlaceholder')
                      : t('chat.variableValuePlaceholder')
                  "
                  class="h-7 text-xs bg-background font-mono"
                />
                <Select
                  v-else
                  :model-value="v.value"
                  @update:model-value="updateCustomVariable(index, 'value', $event as string)"
                >
                  <SelectTrigger class="h-7 text-xs" :aria-label="t('chat.variableValue')">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="true">{{ t("chat.variableTrue") }}</SelectItem>
                    <SelectItem value="false">{{ t("chat.variableFalse") }}</SelectItem>
                  </SelectContent>
                </Select>
              </div>

              <p v-if="issueMessage(index)" role="alert" class="text-xs text-status-error">
                {{ issueMessage(index) }}
              </p>
              <p v-else-if="customParamConflict(v)" class="text-xs text-status-warning">
                {{ t("chat.customParamOverridesPanel", { field: customParamConflict(v) }) }}
              </p>
            </div>
          </div>
        </div>

        <Separator class="border-border/50" />

        <!-- Tools Section -->
        <div class="space-y-3" data-setting-anchor="tools">
          <div class="flex items-center justify-between">
            <Label class="text-xs font-semibold flex items-center gap-2">
              <Wrench class="w-3.5 h-3.5 text-action-amber" />
              {{ t("chat.toolsDefinition") }}
            </Label>
            <Button variant="outline" size="sm" class="h-7 px-2 text-xs" @click="addTool">
              <Plus class="w-3 h-3 mr-1" />
              {{ t("chat.addTool") }}
            </Button>
          </div>

          <!-- Quick Template Buttons -->
          <div class="flex flex-wrap items-center gap-1.5">
            <span class="text-xs text-muted-foreground mr-1">{{ t("chat.toolTemplates") }}</span>
            <Button
              v-for="tmpl in PREDEFINED_TOOLS"
              :key="tmpl.name"
              variant="secondary"
              size="sm"
              class="h-6 px-1.5 text-xs bg-action-amber/10 hover:bg-action-amber/20 text-action-amber border border-action-amber/20"
              @click="addPredefinedTool(tmpl)"
            >
              +
              {{ t("chat." + (tmpl.name === "get_current_weather" ? "weatherTool" : "stockTool")) }}
            </Button>
          </div>

          <div
            v-if="localTools.length === 0"
            class="text-center py-4 border border-dashed border-border/60 rounded-lg bg-muted/10"
          >
            <p class="text-xs text-muted-foreground">
              {{ t("chat.noTools") }}
            </p>
          </div>

          <div v-else class="space-y-3">
            <div
              v-for="(tool, index) in localTools"
              :key="index"
              class="p-2.5 border border-border/50 rounded-lg bg-muted/10 space-y-2 animate-in fade-in slide-in-from-top-1 duration-200"
            >
              <div class="flex items-center justify-between gap-2">
                <div class="flex items-center gap-1.5">
                  <Switch
                    :model-value="tool.enabled"
                    :aria-label="t('chat.enabled')"
                    @update:model-value="updateTool(index, 'enabled', $event)"
                  />
                  <span class="text-xs font-medium text-muted-foreground">
                    {{ tool.enabled ? t("chat.enabled") : t("chat.disabled") }}
                  </span>
                </div>
                <Button
                  variant="ghost"
                  size="icon"
                  class="h-6 w-6 text-muted-foreground hover:text-destructive"
                  :aria-label="t('common.delete')"
                  @click="removeTool(index)"
                >
                  <Trash2 class="w-3.5 h-3.5" />
                </Button>
              </div>

              <div class="space-y-1">
                <Label class="text-xs text-muted-foreground font-semibold">{{
                  t("chat.toolName")
                }}</Label>
                <Input
                  :model-value="tool.name"
                  :aria-label="t('chat.toolName')"
                  @update:model-value="updateTool(index, 'name', $event as string)"
                  :placeholder="t('chat.toolNamePlaceholder')"
                  class="h-7 text-xs bg-background font-mono"
                />
              </div>

              <div class="space-y-1">
                <Label class="text-xs text-muted-foreground font-semibold">{{
                  t("chat.toolDescription")
                }}</Label>
                <Input
                  :model-value="tool.description"
                  :aria-label="t('chat.toolDescription')"
                  @update:model-value="updateTool(index, 'description', $event as string)"
                  :placeholder="t('chat.toolDescriptionPlaceholder')"
                  class="h-7 text-xs bg-background"
                />
              </div>

              <div class="space-y-1">
                <Label class="text-xs text-muted-foreground font-semibold">{{
                  t("chat.toolParameters")
                }}</Label>
                <Textarea
                  :model-value="tool.parameters"
                  :aria-label="t('chat.toolParameters')"
                  @update:model-value="updateTool(index, 'parameters', $event as string)"
                  :placeholder="t('chat.toolParametersPlaceholder')"
                  rows="4"
                  :aria-invalid="toolJsonErrors[index]"
                  class="text-xs bg-background font-mono resize-y"
                />
                <p v-if="toolJsonErrors[index]" role="alert" class="text-xs text-status-error">
                  {{ t("chat.toolParamsInvalidJson") }}
                </p>
              </div>
            </div>
          </div>
        </div>
      </div>

      <!-- Panel Footer -->
      <div class="border-t border-border/50 bg-muted/20 p-4 space-y-2">
        <div class="flex items-center justify-between gap-2 text-xs text-muted-foreground">
          <span>{{ t("chat.settingsApplyNextMessage") }}</span>
          <span class="font-mono text-xs">
            {{ t("chat.settingsSentCount", { count: sentEffects.length }) }}
          </span>
        </div>

        <div v-if="sentEffects.length > 0" class="flex flex-wrap gap-x-3 gap-y-1 font-mono text-xs">
          <span
            v-for="effect in sentEffects"
            :key="effect.key ?? effect.id"
            class="inline-flex items-center gap-1"
          >
            <span class="text-muted-foreground">{{ effectLabel(effect) }}</span>
            <span class="text-muted-foreground" aria-hidden="true">→</span>
            <span class="text-foreground/80">{{ effect.fields.join(", ") }}</span>
          </span>
        </div>

        <div v-if="ignoredEffects.length > 0" class="space-y-1.5 pt-1">
          <p class="flex items-center gap-1.5 text-xs text-status-warning">
            <AlertTriangle class="w-3 h-3 shrink-0" aria-hidden="true" />
            <span>{{ t("chat.endpointSwitchIgnored", { count: ignoredEffects.length }) }}</span>
          </p>
          <div class="flex flex-wrap gap-1.5">
            <button
              v-for="effect in ignoredEffects"
              :key="effect.key ?? effect.id"
              type="button"
              class="rounded-md border border-status-warning/35 bg-status-warning/10 px-2 py-0.5 font-mono text-xs text-foreground hover:bg-status-warning/20 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50"
              :title="t('chat.ignoredChipJumpHint')"
              @click="focusIgnored(effect)"
            >
              {{ effectLabel(effect) }}
            </button>
          </div>
        </div>
      </div>
    </SheetContent>
  </Sheet>
</template>
