<script setup lang="ts">
import { KeyRound, Loader2, Settings2, SquarePen } from "@lucide/vue";
import { useRouter } from "vue-router";
import { useThrottleFn, useWindowSize } from "@vueuse/core";
import { computed, nextTick, onActivated, onMounted, onUnmounted, ref, watch } from "vue";

defineOptions({ name: "ChatView" });
import { useI18n } from "vue-i18n";
import { toast } from "vue-sonner";
import ChatComposer, { type AttachedFile } from "@/components/chat/ChatComposer.vue";
import ChatEmptyState from "@/components/chat/ChatEmptyState.vue";
import ChatMessage from "@/components/chat/ChatMessage.vue";
import ChatPendingToolCalls from "@/components/chat/ChatPendingToolCalls.vue";
import ChatSettings from "@/components/chat/ChatSettings.vue";
import ModelPickerPlaceholder from "@/components/common/ModelPickerPlaceholder.vue";
import PlaygroundModelPicker from "@/components/common/PlaygroundModelPicker.vue";
import type { ToolDefinition } from "@/adapters/types";
import type { CustomVariable } from "@/adapters/types";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import RunInspector from "@/components/playground/RunInspector.vue";
import type { RunStatus } from "@/types/runs";
import { getChatRunPayload } from "@/utils/chatRunPayloads";
import { getErrorMessage } from "@/utils/error";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import type { ChatMessage as ChatMessageType, ContentPart } from "@/types/schemas";
import { useChat, type ChatOptions } from "@/composables/useChat";
import type { WebSearchConfig } from "@/composables/useChat";
import { getDefaultWebSearchConfig, loadWebSearchConfig } from "@/composables/useChat";
import {
  CHAT_ENDPOINTS,
  DEFAULT_ANTHROPIC_MAX_TOKENS,
  DEFAULT_CHAT_ENDPOINT,
  DEFAULT_GENERATION_VALUES,
  collectSettingEffects,
  getEndpointProfile,
  isChatEndpoint,
  type GenerationSettings,
  type ReasoningEffort,
} from "@/adapters/endpointProfiles";
import { webSearchApi } from "@/services/api/config";
import { apiKeysApi } from "@/services/api/apiKeys";
import type { ChatPresetPatch } from "@/utils/chatPresets";
import { evaluateCustomVariables, isJsonObjectText } from "@/utils/chatCustomParams";
import { useChatStore } from "@/stores/chat";
import { useAuthStore } from "@/stores/auth";
import { STORAGE_KEYS } from "@/constants/storageKeys";

/** Tool names executed server-side by the proxy (never prompted for client output). */
const SERVER_WEB_TOOL_NAMES = new Set(["web_search"]);

import ConfirmDialog from "@/components/common/ConfirmDialog.vue";
import {
  HEADER_ACTIVE_CLASS,
  HEADER_CHIP_CLASS,
  HEADER_ICON_BUTTON_CLASS,
  SELECTED_CLASS,
} from "@/lib/controlMetric";
import { useModelStore } from "@/stores/models";
import { formatContextLength } from "@/utils/format";
import { modelIcon } from "@/utils/icons";
import { useModelCatalog } from "@/composables/useModelCatalog";

const loadSelectedEndpoint = (): string => {
  const stored = localStorage.getItem(STORAGE_KEYS.CHAT_ENDPOINT);
  return stored && isChatEndpoint(stored) ? stored : DEFAULT_CHAT_ENDPOINT;
};

const authStore = useAuthStore();

// Loading, retrying and persisting the /v1/models catalog lives in the
// composable shared with the Images picker; this view only renders its state.
const {
  models,
  selectedModel,
  isLoadingModels,
  modelsError,
  modelsPlaceholderLabel,
  loadModels,
  refreshModels,
} = useModelCatalog({
  storageKey: STORAGE_KEYS.CHAT_MODEL,
  namespace: "chat",
});

const input = ref("");

const modelIconFor = (modelId: string | null | undefined) => {
  if (!modelId) return null;
  const apiModel = models.value.find((m) => m.id === modelId);
  const configModel = modelStore.models.find((cm) => cm.name === modelId);
  return modelIcon({
    name: modelId,
    provider: apiModel?.provider || configModel?.providers?.[0]?.provider_name,
    iconUrl: configModel?.icon_url,
  });
};

const attachedFiles = ref<AttachedFile[]>([]);

const { t } = useI18n();
const router = useRouter();
const composerRef = ref<InstanceType<typeof ChatComposer> | null>(null);

const showAllModels = ref(false);

/** Embedding/TTS/STT/rerank models cannot hold a text conversation. */
const isNonChatModel = (m: { id: string }): boolean => {
  const cfg = modelStore.models.find((cm) => cm.name === m.id);
  if (
    cfg &&
    (cfg.supports_embedding || cfg.supports_rerank || cfg.supports_tts || cfg.supports_stt)
  ) {
    return true;
  }
  return /embed|rerank|transcribe|lyria|whisper|(?:^|[-_.])tts(?:$|[-_.])/i.test(m.id);
};

const selectableModels = computed(() =>
  models.value.filter((m) => m.id && (showAllModels.value || !isNonChatModel(m)))
);

/** Keep the selected model inside the chat-capable set after catalog loads. */
const ensureChatModelSelection = () => {
  const list = selectableModels.value;
  if (list.length === 0) return;
  if (!selectedModel.value || !list.some((m) => m.id === selectedModel.value)) {
    selectedModel.value = list[0].id;
  }
};

// Compact pricing/context readout for the selected model. The playground's
// `/v1/models` entries only carry id/provider, so the numbers come from the
// configured model store when it is loaded.
const selectedModelMeta = computed(() => {
  const model = modelStore.models.find((cm) => cm.name === selectedModel.value);
  if (!model) return "";
  const parts: string[] = [];
  if (model.context_length) parts.push(formatContextLength(model.context_length));
  if (typeof model.input_cost_per_1m === "number" && typeof model.output_cost_per_1m === "number") {
    parts.push(
      `$${model.input_cost_per_1m}/$${model.output_cost_per_1m}${t("chat.perMillionSuffix")}`
    );
  }
  return parts.join(" · ");
});

// UI state
const messagesContainer = ref<HTMLElement | null>(null);
const isAutoScroll = ref(true);
const showSettings = ref(false);

// Mobile keyboard handling - use visualViewport for reliable keyboard detection
const { width: windowWidth } = useWindowSize();
const isMobile = computed(() => windowWidth.value < 768);
const isKeyboardVisible = ref(false);
const viewportHeight = ref(typeof window !== "undefined" ? window.innerHeight : 0);

let visualViewportCleanup: (() => void) | null = null;

onMounted(() => {
  if (typeof visualViewport !== "undefined" && visualViewport) {
    const viewport = visualViewport;
    const updateViewport = () => {
      viewportHeight.value = viewport.height;
      isKeyboardVisible.value = viewport.height < window.innerHeight - 50;
    };
    viewport.addEventListener("resize", updateViewport);
    updateViewport();
    visualViewportCleanup = () => viewport.removeEventListener("resize", updateViewport);
  }
});

onUnmounted(() => {
  // Do not abort an in-flight stream here: navigating to Logs/Settings and
  // returning is a normal operator workflow and the reply continues in the store.
  visualViewportCleanup?.();
  // Clean up blob URLs from attached files to prevent memory leaks
  for (const file of attachedFiles.value) {
    if (file.url.startsWith("blob:")) {
      URL.revokeObjectURL(file.url);
    }
  }
});

// Settings
const defaultSettings = {
  temperature: DEFAULT_GENERATION_VALUES.temperature as number,
  temperatureEnabled: true,
  maxTokens: DEFAULT_ANTHROPIC_MAX_TOKENS as number | null,
  maxTokensEnabled: false,
  topP: DEFAULT_GENERATION_VALUES.topP as number,
  topPEnabled: false,
  frequencyPenalty: DEFAULT_GENERATION_VALUES.frequencyPenalty as number,
  frequencyPenaltyEnabled: false,
  presencePenalty: DEFAULT_GENERATION_VALUES.presencePenalty as number,
  presencePenaltyEnabled: false,
  systemPrompt: "",
  systemPromptEnabled: true,
  reasoningEffort: "" as ReasoningEffort | "",
  reasoningEffortEnabled: false,
  streamEnabled: true,
};

type PersistedGenerationState = typeof defaultSettings & {
  customVariables: CustomVariable[];
};

const loadPersistedSettings = (): PersistedGenerationState => {
  const fallback: PersistedGenerationState = {
    ...defaultSettings,
    customVariables: [],
  };
  try {
    const raw = localStorage.getItem(STORAGE_KEYS.CHAT_SETTINGS);
    if (!raw) return fallback;
    const parsed = JSON.parse(raw) as Partial<PersistedGenerationState> | null;
    if (!parsed || typeof parsed !== "object") return fallback;
    const merged: PersistedGenerationState = { ...fallback };
    for (const key of Object.keys(defaultSettings) as (keyof typeof defaultSettings)[]) {
      const value = parsed[key];
      if (value !== undefined && typeof value === typeof defaultSettings[key]) {
        (merged[key] as unknown) = value;
      }
    }
    if (Array.isArray(parsed.customVariables)) {
      merged.customVariables = parsed.customVariables;
    }
    return merged;
  } catch (e) {
    console.error("Failed to parse chat settings from localStorage:", e);
    return fallback;
  }
};

const persistedSettings = loadPersistedSettings();

const modelStore = useModelStore();

const selectedEndpoint = ref(loadSelectedEndpoint());

watch(selectedEndpoint, (val) => {
  localStorage.setItem(STORAGE_KEYS.CHAT_ENDPOINT, val);
});

const loadTools = (): ToolDefinition[] => {
  try {
    const raw = localStorage.getItem(STORAGE_KEYS.CHAT_TOOLS);
    if (raw) return JSON.parse(raw);
  } catch (e) {
    console.error("Failed to parse tools from localStorage:", e);
  }
  return [];
};
const tools = ref<ToolDefinition[]>(loadTools());
watch(
  tools,
  (val) => {
    try {
      localStorage.setItem(STORAGE_KEYS.CHAT_TOOLS, JSON.stringify(val));
    } catch (e) {
      console.error("Failed to save tools to localStorage:", e);
    }
  },
  { deep: true }
);

const webSearch = ref<WebSearchConfig>(loadWebSearchConfig());
watch(
  webSearch,
  (val) => {
    try {
      localStorage.setItem(STORAGE_KEYS.CHAT_WEB_SEARCH, JSON.stringify(val));
    } catch (e) {
      console.error("Failed to save web search config to localStorage:", e);
    }
  },
  { deep: true }
);

/**
 * Server-side web search interception status. Tri-state: null = unknown
 * (non-admin users cannot read the server config), false = the proxy has no
 * search backend configured, so a web search request can never return
 * results — warn instead of letting the turn dead-end quietly.
 */
const serverWebSearchEnabled = ref<boolean | null>(null);

const loadServerWebSearchStatus = async () => {
  if (!authStore.isAdmin) return;
  try {
    const config = await webSearchApi.getConfig();
    serverWebSearchEnabled.value = Boolean(config?.enabled);
  } catch (e) {
    console.error("Failed to load server web search status:", e);
  }
};

watch(
  () => webSearch.value.enabled,
  (enabled) => {
    if (enabled) {
      if (serverWebSearchEnabled.value === false) {
        toast.warning(t("chat.webSearch"), {
          description: t("chat.webSearchServerDisabledHelp"),
        });
      }
    }
  }
);

const temperature = ref(persistedSettings.temperature);
const temperatureEnabled = ref(persistedSettings.temperatureEnabled);
const maxTokens = ref<number | null>(persistedSettings.maxTokens);
const maxTokensEnabled = ref(
  persistedSettings.maxTokensEnabled || selectedEndpoint.value === "/v1/messages"
);
const topP = ref(persistedSettings.topP);
const topPEnabled = ref(persistedSettings.topPEnabled);
const frequencyPenalty = ref(persistedSettings.frequencyPenalty);
const frequencyPenaltyEnabled = ref(persistedSettings.frequencyPenaltyEnabled);
const presencePenalty = ref(persistedSettings.presencePenalty);
const presencePenaltyEnabled = ref(persistedSettings.presencePenaltyEnabled);
const systemPrompt = ref(persistedSettings.systemPrompt);
const systemPromptEnabled = ref(persistedSettings.systemPromptEnabled);
const reasoningEffort = ref(persistedSettings.reasoningEffort);
const reasoningEffortEnabled = ref(persistedSettings.reasoningEffortEnabled);
const streamEnabled = ref(persistedSettings.streamEnabled);
const customVariables = ref<CustomVariable[]>(persistedSettings.customVariables);

watch(
  [
    temperature,
    temperatureEnabled,
    maxTokens,
    maxTokensEnabled,
    topP,
    topPEnabled,
    frequencyPenalty,
    frequencyPenaltyEnabled,
    presencePenalty,
    presencePenaltyEnabled,
    systemPrompt,
    systemPromptEnabled,
    reasoningEffort,
    reasoningEffortEnabled,
    streamEnabled,
    customVariables,
  ],
  () => {
    try {
      const payload: PersistedGenerationState = {
        temperature: temperature.value,
        temperatureEnabled: temperatureEnabled.value,
        maxTokens: maxTokens.value,
        maxTokensEnabled: maxTokensEnabled.value,
        topP: topP.value,
        topPEnabled: topPEnabled.value,
        frequencyPenalty: frequencyPenalty.value,
        frequencyPenaltyEnabled: frequencyPenaltyEnabled.value,
        presencePenalty: presencePenalty.value,
        presencePenaltyEnabled: presencePenaltyEnabled.value,
        systemPrompt: systemPrompt.value,
        systemPromptEnabled: systemPromptEnabled.value,
        reasoningEffort: reasoningEffort.value,
        reasoningEffortEnabled: reasoningEffortEnabled.value,
        streamEnabled: streamEnabled.value,
        customVariables: customVariables.value,
      };
      localStorage.setItem(STORAGE_KEYS.CHAT_SETTINGS, JSON.stringify(payload));
    } catch (e) {
      console.error("Failed to save chat settings to localStorage:", e);
    }
  },
  { deep: true }
);

const handleApplyPreset = ({ label, patch }: { label: string; patch: ChatPresetPatch }) => {
  if (patch.temperature !== undefined) temperature.value = patch.temperature;
  if (patch.temperatureEnabled !== undefined) temperatureEnabled.value = patch.temperatureEnabled;
  if (patch.maxTokens !== undefined) maxTokens.value = patch.maxTokens;
  if (patch.maxTokensEnabled !== undefined) maxTokensEnabled.value = patch.maxTokensEnabled;
  if (patch.topP !== undefined) topP.value = patch.topP;
  if (patch.topPEnabled !== undefined) topPEnabled.value = patch.topPEnabled;
  if (patch.frequencyPenalty !== undefined) frequencyPenalty.value = patch.frequencyPenalty;
  if (patch.frequencyPenaltyEnabled !== undefined) {
    frequencyPenaltyEnabled.value = patch.frequencyPenaltyEnabled;
  }
  if (patch.presencePenalty !== undefined) presencePenalty.value = patch.presencePenalty;
  if (patch.presencePenaltyEnabled !== undefined) {
    presencePenaltyEnabled.value = patch.presencePenaltyEnabled;
  }
  if (patch.systemPrompt !== undefined) systemPrompt.value = patch.systemPrompt;
  if (patch.systemPromptEnabled !== undefined)
    systemPromptEnabled.value = patch.systemPromptEnabled;
  if (patch.reasoningEffort !== undefined) reasoningEffort.value = patch.reasoningEffort;
  if (patch.reasoningEffortEnabled !== undefined) {
    reasoningEffortEnabled.value = patch.reasoningEffortEnabled;
  }
  if (patch.streamEnabled !== undefined) streamEnabled.value = patch.streamEnabled;
  if (patch.customVariables !== undefined) customVariables.value = patch.customVariables;
  if (patch.tools !== undefined) tools.value = patch.tools;

  // Anthropic Messages still requires max_tokens even after a preset disables it.
  if (selectedEndpoint.value === "/v1/messages" && !maxTokensEnabled.value) {
    maxTokens.value =
      maxTokens.value && maxTokens.value > 0 ? maxTokens.value : DEFAULT_ANTHROPIC_MAX_TOKENS;
    maxTokensEnabled.value = true;
  }

  toast.success(t("chat.presetApplied", { name: label }));
};

const resetSettings = () => {
  temperature.value = defaultSettings.temperature;
  temperatureEnabled.value = defaultSettings.temperatureEnabled;
  maxTokens.value = defaultSettings.maxTokens;
  maxTokensEnabled.value =
    defaultSettings.maxTokensEnabled || selectedEndpoint.value === "/v1/messages";
  topP.value = defaultSettings.topP;
  topPEnabled.value = defaultSettings.topPEnabled;
  frequencyPenalty.value = defaultSettings.frequencyPenalty;
  frequencyPenaltyEnabled.value = defaultSettings.frequencyPenaltyEnabled;
  presencePenalty.value = defaultSettings.presencePenalty;
  presencePenaltyEnabled.value = defaultSettings.presencePenaltyEnabled;
  systemPrompt.value = defaultSettings.systemPrompt;
  systemPromptEnabled.value = defaultSettings.systemPromptEnabled;
  reasoningEffort.value = defaultSettings.reasoningEffort;
  reasoningEffortEnabled.value = defaultSettings.reasoningEffortEnabled;
  streamEnabled.value = defaultSettings.streamEnabled;
  customVariables.value = [];
  tools.value = [];
  webSearch.value = getDefaultWebSearchConfig();
};

const activeEndpoint = computed(() => getEndpointProfile(selectedEndpoint.value));

/** Panel values that are switched on and reach the request body. */
const collectSettings = (): GenerationSettings => {
  const settings: GenerationSettings = {};
  if (systemPromptEnabled.value && systemPrompt.value.trim()) {
    settings.systemPrompt = systemPrompt.value.trim();
  }
  if (temperatureEnabled.value) settings.temperature = temperature.value;
  if (maxTokensEnabled.value && maxTokens.value !== null) settings.maxTokens = maxTokens.value;
  if (topPEnabled.value) settings.topP = topP.value;
  if (frequencyPenaltyEnabled.value) settings.frequencyPenalty = frequencyPenalty.value;
  if (presencePenaltyEnabled.value) settings.presencePenalty = presencePenalty.value;
  if (reasoningEffortEnabled.value && reasoningEffort.value) {
    settings.reasoningEffort = reasoningEffort.value;
  }
  return settings;
};

const collectCustomParams = (): Record<string, unknown> =>
  evaluateCustomVariables(customVariables.value).params;

// Half-typed tool schemas never go on the wire; the settings row flags them inline.
const activeTools = computed(() =>
  tools.value.filter(
    (tool) => tool.enabled && tool.name.trim() && isJsonObjectText(tool.parameters)
  )
);

/**
 * What the selected endpoint will do with each configured value. Shared with
 * `useChat` (through the same `planChatRequest` implementation), so the header
 * indicator and the panel hints describe the request that actually goes out.
 */
const requestEffects = computed(() =>
  collectSettingEffects({
    endpoint: selectedEndpoint.value,
    settings: collectSettings(),
    tools: activeTools.value,
    webSearch: webSearch.value,
    customParams: collectCustomParams(),
  })
);

/**
 * The request a freshly opened panel produces. The indicator lights only for
 * values beyond this baseline, so a control that ships switched on (temperature
 * at 0.7, always sent) never keeps the dot lit on its own.
 */
const BASELINE_SETTINGS: Record<string, unknown> = {
  temperature: DEFAULT_GENERATION_VALUES.temperature,
};

const changedSettings = computed(() => {
  const current = collectSettings() as Record<string, unknown>;
  return requestEffects.value.filter(
    (effect) => effect.status !== "sent" || current[effect.id] !== BASELINE_SETTINGS[effect.id]
  );
});

const hasActiveSettings = computed(() => changedSettings.value.length > 0);

/** Configured values the current endpoint cannot carry — surfaced in amber. */
const ignoredSettings = computed(() =>
  requestEffects.value.filter((effect) => effect.status !== "sent")
);

// Switching protocols can strand configured values the new endpoint has no
// field for (e.g. repetition penalties on /v1/messages) — say so out loud
// instead of quietly dropping them.
watch(selectedEndpoint, (val, previous) => {
  // Anthropic Messages requires max_tokens; turn it on rather than letting the
  // default-off switch guarantee a 400 on the next send.
  if (val === "/v1/messages" && !maxTokensEnabled.value) {
    maxTokens.value =
      maxTokens.value && maxTokens.value > 0 ? maxTokens.value : DEFAULT_ANTHROPIC_MAX_TOKENS;
    maxTokensEnabled.value = true;
    toast.info(t("chat.maxTokensAutoEnabled", { value: maxTokens.value }));
  }
  if (!previous || previous === val || ignoredSettings.value.length === 0) return;
  toast.warning(t("chat.endpointSwitchIgnored", { count: ignoredSettings.value.length }), {
    description: t("chat.endpointSwitchIgnoredHelp", { endpoint: val }),
  });
});

const isProcessingAttachments = ref(false);

/** null = unknown (non-admin has no model config flags); false = explicitly no vision. */
const selectedModelSupportsVision = computed<boolean | null>(() => {
  const cfg = modelStore.models.find((cm) => cm.name === selectedModel.value);
  if (!cfg) return null;
  return Boolean(cfg.supports_images);
});

// F24: credentials pasted or minted for API-key policy testing live in memory
// only (never localStorage) and override the ambient session cookie per request.
interface TestAuthCredential {
  key: string;
  label: string;
  managedKeyName?: string;
}

const testCredential = ref<TestAuthCredential | null>(null);
const authPopoverOpen = ref(false);
const testKeyInput = ref("");
const testKeyLabelInput = ref("");
const newTestKeyName = ref(`chat-test-${Math.random().toString(36).slice(2, 7)}`);
const restrictTestKeyModel = ref(false);
const testKeyRpm = ref<number | null>(null);
const creatingTestKey = ref(false);
const deletingTestKey = ref(false);

const applyPastedKey = () => {
  const key = testKeyInput.value.trim();
  if (!key) return;
  testCredential.value = {
    key,
    label: testKeyLabelInput.value.trim() || key.slice(-6),
  };
  testKeyInput.value = "";
  testKeyLabelInput.value = "";
  toast.success(t("chat.authSwitchedToKey", { name: testCredential.value.label }));
};

const createManagedTestKey = async () => {
  if (creatingTestKey.value) return;
  creatingTestKey.value = true;
  try {
    const name = newTestKeyName.value.trim() || `chat-test-${Date.now().toString(36).slice(-5)}`;
    const res = await apiKeysApi.createApiKey({
      name,
      allowed_models:
        restrictTestKeyModel.value && selectedModel.value ? [selectedModel.value] : undefined,
      rate_limit_rpm: testKeyRpm.value && testKeyRpm.value > 0 ? testKeyRpm.value : undefined,
    });
    testCredential.value = { key: res.key, label: res.name, managedKeyName: res.name };
    newTestKeyName.value = `chat-test-${Math.random().toString(36).slice(2, 7)}`;
    toast.success(t("chat.testKeyCreated", { name: res.name }));
  } catch (err) {
    toast.error(t("chat.testKeyCreateFailed"), { description: getErrorMessage(err) });
  } finally {
    creatingTestKey.value = false;
  }
};

const revertToSessionAuth = () => {
  testCredential.value = null;
};

const stopAndDeleteManagedTestKey = async () => {
  const managedName = testCredential.value?.managedKeyName;
  if (!managedName) {
    revertToSessionAuth();
    return;
  }
  deletingTestKey.value = true;
  try {
    await apiKeysApi.deleteApiKey(managedName);
    testCredential.value = null;
    toast.success(t("chat.testKeyDeleted", { name: managedName }));
  } catch (err) {
    toast.error(t("chat.testKeyDeleteFailed"), { description: getErrorMessage(err) });
  } finally {
    deletingTestKey.value = false;
  }
};

const canSend = computed(
  () =>
    (input.value.trim().length > 0 || attachedFiles.value.length > 0) &&
    !isLoading.value &&
    !isSubmitting.value &&
    !!selectedModel.value &&
    pendingToolCalls.value.length === 0 &&
    !isProcessingAttachments.value
);

const isFirstLoad = ref(true);

onMounted(async () => {
  if (isFirstLoad.value) {
    if (authStore.isAdmin) {
      try {
        await modelStore.fetchModels();
      } catch (e) {
        console.error("Failed to fetch model configs:", e);
      }
      void loadServerWebSearchStatus();
    }
    await loadModels();
    ensureChatModelSelection();
    isFirstLoad.value = false;
  }
});

onActivated(async () => {
  // First activation is the mount itself; onMounted already owns that load.
  if (isFirstLoad.value) return;

  if (authStore.isAdmin) {
    try {
      // Force reload model configurations from the server config
      await modelStore.fetchModels(true);
    } catch (e) {
      console.error("Failed to fetch model configs on activation:", e);
    }
  }

  // Re-entry is the natural retry point. KeepAlive never re-runs onMounted, so
  // a load that failed while the page was hidden (backend restart, transient
  // network error, rate-limit window) would otherwise leave the selector empty
  // for the rest of the session.
  if (models.value.length === 0 && !isLoadingModels.value) {
    await loadModels();
    ensureChatModelSelection();
  }
});

const isNearBottom = (threshold = 100): boolean => {
  if (!messagesContainer.value) return true;
  const { scrollTop, scrollHeight, clientHeight } = messagesContainer.value;
  return scrollHeight - scrollTop - clientHeight < threshold;
};

const scrollToBottom = async (smooth = true) => {
  await nextTick();
  if (messagesContainer.value) {
    messagesContainer.value.scrollTo({
      top: messagesContainer.value.scrollHeight,
      behavior: smooth ? "smooth" : "auto",
    });
  }
};

const smartScrollToBottom = async (smooth = true) => {
  if (isNearBottom()) {
    await scrollToBottom(smooth);
  }
};

const handleScroll = useThrottleFn(() => {
  isAutoScroll.value = isNearBottom();
}, 100);

const { messages, isLoading, error, sendMessage, clearChat, stopGeneration } = useChat();

// The stop button aborts the stream, which drops `isLoading` to false without a
// completed answer; the announcement has to say so instead of "Response
// complete". Reset on the next run.
const stopRequested = ref(false);

const handleStopGeneration = () => {
  stopRequested.value = true;
  stopGeneration();
};

const lastAssistantMessage = computed<ChatMessageType | undefined>(() => {
  for (let index = messages.value.length - 1; index >= 0; index -= 1) {
    const message = messages.value[index];
    if (message?.role === "assistant") return message;
  }
  return undefined;
});

const messageText = (message: ChatMessageType): string => {
  const content = message.content;
  if (typeof content === "string") return content;
  return content
    .filter((part): part is { type: "text"; text: string } => part.type === "text")
    .map((part) => part.text)
    .join("\n");
};

/** What the live region says about the current turn. */
const liveStatus = computed(() => {
  if (isLoading.value) return t("chat.responseInProgress");
  const last = lastAssistantMessage.value;
  if (!last) return "";
  if (error.value || last.failed) return t("chat.responseFailed");
  if (stopRequested.value || last.stopped) return t("chat.responseStopped");
  return t("chat.responseComplete");
});

// The transcript is `aria-live="off"` while tokens stream (and content added
// during that window is never re-read when the region settles), so a finished
// answer is announced through its own region instead of relying on the log.
const announcedAnswer = ref("");

watch(isLoading, (loading, wasLoading) => {
  if (loading) {
    stopRequested.value = false;
    announcedAnswer.value = "";
    return;
  }
  if (!wasLoading) return;
  const last = lastAssistantMessage.value;
  if (!last || last.failed || last.stopped || stopRequested.value || error.value) return;
  announcedAnswer.value = messageText(last).trim();
});

const isSubmitting = ref(false);

const chatStore = useChatStore();

const toggleSettings = () => {
  showSettings.value = !showSettings.value;
  if (showSettings.value) inspectedMessageId.value = null;
};

const inspectedMessageId = ref<string | null>(null);
const inspectedMessage = computed(() =>
  messages.value.find((m) => m.id === inspectedMessageId.value)
);
const inspectedPayload = computed(() => getChatRunPayload(inspectedMessage.value?.id));

const openRunInspector = (msg: ChatMessageType) => {
  inspectedMessageId.value = msg.id ?? null;
  showSettings.value = false;
};

const inspectedRunStatus = computed<RunStatus>(() => {
  const msg = inspectedMessage.value;
  if (!msg) return "streaming";
  if (msg.failed) return "error";
  if (msg.stopped) return "stopped";
  return msg.run?.status ?? "ok";
});

const inspectedRunNumber = computed(() => {
  const index = messages.value
    .filter((m) => m.role === "assistant")
    .findIndex((m) => m.id === inspectedMessageId.value);
  return index >= 0 ? index + 1 : undefined;
});

const inspectedExtraRows = computed(() => {
  const run = inspectedMessage.value?.run;
  if (!run) return [];
  const rows: { label: string; value: string }[] = [];
  if (run.httpStatus !== undefined) {
    rows.push({ label: "HTTP", value: String(run.httpStatus) });
  }
  if (run.provider) rows.push({ label: t("chat.providerLabel"), value: run.provider });
  if (run.fallbackCount !== undefined) {
    rows.push({ label: t("chat.fallbackCountLabel"), value: String(run.fallbackCount) });
  }
  if (run.ttftMs !== undefined) {
    rows.push({ label: t("chat.ttftLabel"), value: `${Math.round(run.ttftMs)} ms` });
  }
  if (run.promptTokens !== undefined || run.completionTokens !== undefined) {
    rows.push({
      label: t("chat.tokensLabel"),
      value: `${run.promptTokens ?? "?"} / ${run.completionTokens ?? "?"}`,
    });
  }
  if (run.costUsd !== undefined) {
    rows.push({
      label: t("chat.costLabel"),
      value: `$${run.costUsd.toFixed(6).replace(/0+$/, "")}`,
    });
  }
  return rows;
});

const handleViewLog = (requestId: string) => {
  void router.push({ path: "/logs", query: { search: requestId } });
};

const handleEditMessage = (msg: ChatMessageType) => {
  input.value = messageText(msg);
  composerRef.value?.focus();
};

const getBaseChatOptions = (): ChatOptions => {
  const opts: ChatOptions = {
    settings: collectSettings(),
    tools: activeTools.value.length > 0 ? activeTools.value : undefined,
    customParams: collectCustomParams(),
    webSearch: webSearch.value,
  };
  opts.stream = streamEnabled.value;
  if (testCredential.value) opts.apiKey = testCredential.value.key;
  return opts;
};

const handleSendMessage = async () => {
  if (pendingToolCalls.value.length > 0 && !isToolCallFormCancelled.value) {
    toast.warning(t("chat.resolveToolsFirst"));
    return;
  }
  if (isProcessingAttachments.value) {
    toast.info(t("chat.attachmentsStillLoading"));
    return;
  }
  if (
    (!input.value.trim() && attachedFiles.value.length === 0) ||
    !selectedModel.value ||
    isLoading.value ||
    isSubmitting.value
  )
    return;

  const rawInput = input.value;
  const filesToSend = [...attachedFiles.value];
  input.value = "";
  attachedFiles.value = [];
  isAutoScroll.value = true;
  isSubmitting.value = true;

  try {
    await smartScrollToBottom();

    let finalContent: string | ContentPart[] = rawInput;

    if (filesToSend.length > 0) {
      const parts: ContentPart[] = [];
      let textFileContent = "";

      for (const file of filesToSend) {
        if (file.text !== undefined) {
          textFileContent += `\n\n---\n*Attached file: \`${file.name}\`*\n\`\`\`${file.name.split(".").pop() || ""}\n${file.text}\n\`\`\``;
        } else if (file.type.startsWith("image/")) {
          parts.push({
            type: "image_url",
            image_url: {
              url: file.base64 || file.url,
            },
          });
        } else {
          parts.push({
            type: "file",
            file: {
              file_data: file.base64 || file.url,
              filename: file.name,
            },
          } as unknown as ContentPart);
        }
      }

      const combinedText = (rawInput + textFileContent).trim();
      if (combinedText) {
        parts.unshift({
          type: "text",
          text: combinedText,
        });
      }

      finalContent = parts;
    } else {
      finalContent = rawInput.trim();
    }

    const ok = await sendMessage(
      finalContent,
      selectedModel.value,
      selectedEndpoint.value,
      () => {
        if (isNearBottom()) {
          scrollToBottom(false);
        }
      },
      getBaseChatOptions()
    );

    if (!ok) {
      if (!input.value) input.value = rawInput;
      if (attachedFiles.value.length === 0) attachedFiles.value = filesToSend;
      toast.error(t("chat.messageFailed"), {
        description: chatStore.error ?? undefined,
      });
    }
    await smartScrollToBottom();
  } catch (err) {
    input.value = rawInput;
    attachedFiles.value = filesToSend;
    toast.error(t("chat.messageFailed"), {
      description: getErrorMessage(err),
    });
  } finally {
    isSubmitting.value = false;
  }
};

const showRetryConfirmDialog = ref(false);
const pendingRetryMessage = ref<ChatMessageType | null>(null);

const snapshotMessages = (): ChatMessageType[] => JSON.parse(JSON.stringify(messages.value));

const restoreSnapshot = (snapshot: ChatMessageType[]) => {
  messages.value = snapshot;
  chatStore.touchChat();
};

const handleRetryMessage = async (msg: ChatMessageType) => {
  if (isLoading.value || isSubmitting.value) return;
  if (!selectedModel.value) {
    toast.warning(t("chat.selectModel"));
    return;
  }
  const idx = messages.value.findIndex((m) => m.id === msg.id);
  if (idx === -1) return;

  // Retrying an earlier turn replaces later turns: confirm first so a stray
  // click on an old message never wipes a test transcript silently.
  if (messages.value.length > idx + 1) {
    pendingRetryMessage.value = msg;
    showRetryConfirmDialog.value = true;
    return;
  }
  await executeRetry(msg);
};

const confirmRetryMessage = () => {
  const msg = pendingRetryMessage.value;
  pendingRetryMessage.value = null;
  showRetryConfirmDialog.value = false;
  if (msg) void executeRetry(msg);
};

const executeRetry = async (msg: ChatMessageType) => {
  const model = selectedModel.value;
  if (!model) return;
  const snapshot = snapshotMessages();
  const idx = messages.value.findIndex((m) => m.id === msg.id);
  if (idx === -1) return;

  let userMsgIdx = -1;
  for (let i = idx - 1; i >= 0; i--) {
    if (messages.value[i].role === "user") {
      userMsgIdx = i;
      break;
    }
  }
  if (userMsgIdx === -1) {
    toast.error(t("chat.retryFailedUserMsgNotFound"));
    return;
  }

  const userMessageContent = messages.value[userMsgIdx].content;
  messages.value.splice(idx);
  messages.value.splice(userMsgIdx, 1);
  chatStore.touchChat();

  isSubmitting.value = true;
  isAutoScroll.value = true;

  try {
    const ok = await sendMessage(
      userMessageContent,
      model,
      selectedEndpoint.value,
      () => {
        if (isNearBottom()) {
          scrollToBottom(false);
        }
      },
      getBaseChatOptions()
    );
    if (!ok) {
      restoreSnapshot(snapshot);
      toast.error(t("chat.messageFailed"), {
        description: chatStore.error ?? undefined,
      });
    }
    await smartScrollToBottom();
  } catch (err) {
    restoreSnapshot(snapshot);
    toast.error(t("chat.messageFailed"), {
      description: getErrorMessage(err),
    });
  } finally {
    isSubmitting.value = false;
  }
};

const toolOutputs = ref<Record<string, string>>({});

const pendingToolCalls = computed(() => {
  if (messages.value.length === 0) return [];
  const lastMsg = messages.value[messages.value.length - 1];
  if (lastMsg?.role !== "assistant" || !lastMsg.tool_calls || lastMsg.tool_calls.length === 0) {
    return [];
  }

  const responseIds = new Set(
    messages.value.filter((m) => m.role === "tool").map((m) => m.tool_call_id)
  );

  return lastMsg.tool_calls.filter(
    (tc) => tc && tc.id && !responseIds.has(tc.id) && !SERVER_WEB_TOOL_NAMES.has(tc.function?.name)
  );
});

const isToolCallFormCancelled = ref(false);

watch(
  pendingToolCalls,
  (newCalls) => {
    if (newCalls.length > 0) {
      isToolCallFormCancelled.value = false;
    }
    for (const tc of newCalls) {
      // Leave output empty rather than prefilling fake pending JSON.
      if (!(tc.id in toolOutputs.value)) {
        toolOutputs.value[tc.id] = "";
      }
    }
  },
  { immediate: true }
);

const cancelPendingToolCalls = () => {
  const snapshot = snapshotMessages();
  const savedOutputs = { ...toolOutputs.value };
  isToolCallFormCancelled.value = true;
  const calls = [...pendingToolCalls.value];
  for (const tc of calls) {
    const toolMsg: ChatMessageType = {
      role: "tool",
      content: JSON.stringify({ status: "cancelled" }),
      tool_call_id: tc.id,
      name: tc.function.name,
      cancelled: true,
    };
    useChatStore().pushMessage(toolMsg);
  }
  toolOutputs.value = {};
  toast.info(t("chat.toolCallsCancelled"), {
    duration: 10000,
    action: {
      label: t("common.undo"),
      onClick: () => {
        restoreSnapshot(snapshot);
        toolOutputs.value = savedOutputs;
        isToolCallFormCancelled.value = false;
      },
    },
  });
};

const isToolOutputJsonValid = (raw: string | undefined): boolean => {
  const trimmed = (raw ?? "").trim();
  if (!trimmed) return true;
  try {
    JSON.parse(trimmed);
    return true;
  } catch {
    return false;
  }
};

const submitToolOutputs = async () => {
  if (isLoading.value || isSubmitting.value || !selectedModel.value) return;
  if (pendingToolCalls.value.some((tc) => !isToolOutputJsonValid(toolOutputs.value[tc.id]))) {
    toast.warning(t("chat.toolOutputInvalidJson"));
    return;
  }

  isAutoScroll.value = true;
  isSubmitting.value = true;

  try {
    const calls = [...pendingToolCalls.value];
    for (const tc of calls) {
      const output = toolOutputs.value[tc.id] || "{}";
      const toolMsg: ChatMessageType = {
        role: "tool",
        content: output,
        tool_call_id: tc.id,
        name: tc.function.name,
      };
      useChatStore().pushMessage(toolMsg);
    }

    await smartScrollToBottom();

    const opts = getBaseChatOptions();
    opts.isToolResponse = true;
    await sendMessage(
      "",
      selectedModel.value,
      selectedEndpoint.value,
      () => {
        if (isNearBottom()) {
          scrollToBottom(false);
        }
      },
      opts
    );

    await smartScrollToBottom();
  } catch (error) {
    toast.error(t("chat.messageFailed"), {
      description: getErrorMessage(error),
    });
  } finally {
    isSubmitting.value = false;
  }
};

/** Starts a fresh context without pretending a destructive Delete dialog is creation. */
const handleNewConversation = () => {
  if (messages.value.length === 0) {
    composerRef.value?.focus();
    return;
  }
  const snapshot = snapshotMessages();
  clearChat();
  toast.success(t("chat.newConversationStarted"), {
    duration: 10000,
    action: { label: t("common.undo"), onClick: () => restoreSnapshot(snapshot) },
  });
  nextTick(() => composerRef.value?.focus());
};

const ensureWeatherTool = () => {
  const preset: ToolDefinition = {
    name: "get_current_weather",
    description: t("chat.weatherToolDescription"),
    enabled: true,
    parameters: JSON.stringify(
      {
        type: "object",
        properties: {
          location: { type: "string" },
          unit: { type: "string", enum: ["celsius", "fahrenheit"] },
        },
        required: ["location"],
      },
      null,
      2
    ),
  };
  const idx = tools.value.findIndex((tool) => tool.name === preset.name);
  if (idx === -1) tools.value = [...tools.value, preset];
  else tools.value = tools.value.map((tool, i) => (i === idx ? { ...tool, enabled: true } : tool));
};

const handleSelectTemplate = (templateKey: string) => {
  if (templateKey === "templateToolCall") {
    ensureWeatherTool();
    input.value = t("chat.templatePromptToolCall");
    toast.info(t("chat.templateToolReady"));
  } else if (templateKey === "templateVision") {
    input.value = t("chat.templatePromptVision");
    nextTick(() => composerRef.value?.openFilePicker());
    return;
  } else if (templateKey === "templateMultiTurn") {
    input.value = t("chat.templatePromptMultiTurn");
  } else {
    input.value = t("chat.templatePromptStreaming");
  }
  nextTick(() => composerRef.value?.focus());
};

watch(
  () => messages.value.length,
  () => {
    if (isAutoScroll.value && isNearBottom()) {
      // During active streaming, use auto scroll to avoid jank from
      // multiple overlapping smooth-scroll animations.
      scrollToBottom(!(isLoading.value || isSubmitting.value));
    }
  }
);
</script>

<template>
  <AppLayout layoutMode="full">
    <template #header>
      <header
        class="config-header-bar grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-2 gap-y-1.5 h-auto min-h-14 py-1.5 z-20 shrink-0 sm:flex sm:h-14 sm:flex-nowrap sm:justify-between sm:gap-2 sm:py-0"
      >
        <div class="contents sm:flex sm:min-w-0 sm:flex-1 sm:items-center sm:gap-2">
          <h1 class="sr-only">{{ t("chat.title") }}</h1>
          <PlaygroundModelPicker
            v-if="models.length > 0"
            v-model="selectedModel"
            v-model:reasoning-effort="reasoningEffort"
            v-model:reasoning-effort-enabled="reasoningEffortEnabled"
            :models="selectableModels"
            :icon-for="modelIconFor"
            :selected-meta="selectedModelMeta"
            :aria-label="t('chat.selectModel')"
            trigger-class="col-start-1 row-start-1 w-full min-w-0 max-w-none sm:col-auto sm:row-auto sm:w-auto sm:max-w-[240px] xl:max-w-[280px]"
          >
            <template #filters>
              <label
                class="flex cursor-pointer items-center gap-2 px-1 text-xs text-muted-foreground"
              >
                <input v-model="showAllModels" type="checkbox" class="size-3.5 accent-primary" />
                <span>{{ t("chat.showAllModels") }}</span>
              </label>
            </template>
          </PlaygroundModelPicker>

          <!-- Model Selector placeholder: stays interactive so a failed or
               empty load is retryable in place. -->
          <ModelPickerPlaceholder
            v-else
            class="col-start-1 row-start-1 min-w-0 max-w-full sm:col-auto sm:row-auto"
            :loading="isLoadingModels"
            :error="modelsError"
            :label="modelsPlaceholderLabel"
            :to="authStore.isAdmin ? '/models' : undefined"
            @retry="refreshModels"
          />

          <!-- Hairline divider between the primary model picker and the secondary endpoint -->
          <div class="hidden sm:block h-4 w-px bg-border/60 shrink-0" aria-hidden="true" />

          <!-- Endpoint Selector: protocol name first, wire path second -->
          <Select v-model="selectedEndpoint">
            <SelectTrigger
              size="default"
              :class="[
                HEADER_CHIP_CLASS,
                'col-start-1 row-start-2 flex w-full max-w-none min-w-0 items-center font-mono text-xs data-[size=default]:h-9 [&>svg]:size-3.5 sm:col-auto sm:row-auto sm:w-auto sm:max-w-[220px] xl:max-w-none',
              ]"
              :aria-label="t('chat.protocolEndpoint')"
            >
              <div class="flex items-center gap-2 min-w-0">
                <span class="hidden sm:inline font-medium text-foreground truncate">
                  {{ t(activeEndpoint.labelKey) }}
                </span>
                <span
                  class="inline text-foreground/85 font-mono text-xs truncate sm:hidden xl:inline"
                >
                  {{ activeEndpoint.path }}
                </span>
              </div>
            </SelectTrigger>
            <SelectContent class="min-w-60">
              <SelectItem
                v-for="endpointOption in CHAT_ENDPOINTS"
                :key="endpointOption.path"
                :value="endpointOption.path"
                class="rounded-sm"
              >
                <div class="flex items-center justify-between gap-3 w-full min-w-0">
                  <span class="text-[12px] font-medium text-foreground truncate">
                    {{ t(endpointOption.labelKey) }}
                  </span>
                  <span class="font-mono text-xs text-muted-foreground shrink-0">
                    {{ endpointOption.path }}
                  </span>
                </div>
              </SelectItem>
            </SelectContent>
          </Select>

          <!-- Test credential identity: console session vs business API key (F24) -->
          <Popover v-model:open="authPopoverOpen">
            <PopoverTrigger as-child>
              <button
                type="button"
                data-test="auth-identity-chip"
                :class="[
                  HEADER_CHIP_CLASS,
                  'col-start-2 row-start-2 justify-self-end flex shrink-0 items-center px-2 sm:col-auto sm:row-auto sm:justify-self-auto sm:px-2.5',
                  testCredential ? SELECTED_CLASS : '',
                ]"
                :aria-label="t('chat.testAuthTitle')"
                :title="
                  testCredential
                    ? t('chat.authChipKeyTitle', { name: testCredential.label })
                    : t('chat.authChipSessionTitle')
                "
              >
                <KeyRound class="size-3.5 shrink-0" aria-hidden="true" />
                <span class="hidden max-w-[120px] truncate text-xs xl:inline">
                  {{ testCredential ? testCredential.label : t("chat.authSessionShort") }}
                </span>
              </button>
            </PopoverTrigger>
            <PopoverContent align="end" class="w-84 max-w-[calc(100vw-1.5rem)] space-y-3.5 p-3.5">
              <div class="space-y-1">
                <p class="text-sm font-semibold text-foreground">{{ t("chat.testAuthTitle") }}</p>
                <p class="text-xs text-muted-foreground leading-relaxed">
                  {{ t("chat.testAuthDescription") }}
                </p>
              </div>

              <!-- Current identity -->
              <div class="rounded-lg border border-border/60 bg-muted/20 p-2.5 space-y-2">
                <div class="flex items-center justify-between gap-2">
                  <span class="text-xs text-muted-foreground">{{ t("chat.testAuthCurrent") }}</span>
                  <span class="text-xs font-medium text-foreground font-mono truncate max-w-36">
                    {{
                      testCredential
                        ? t("chat.testAuthKindKey", { name: testCredential.label })
                        : t("chat.testAuthKindSession")
                    }}
                  </span>
                </div>
                <p class="text-xs text-muted-foreground leading-relaxed">
                  {{
                    testCredential
                      ? t("chat.testAuthActiveKeyHelp")
                      : t("chat.testAuthActiveSessionHelp")
                  }}
                </p>
                <div v-if="testCredential" class="flex flex-wrap gap-2 pt-0.5">
                  <Button
                    variant="outline"
                    size="sm"
                    class="h-7 text-xs"
                    @click="revertToSessionAuth"
                  >
                    {{ t("chat.useSessionAuth") }}
                  </Button>
                  <Button
                    variant="ghost"
                    size="sm"
                    class="h-7 text-xs text-muted-foreground hover:text-foreground"
                    :disabled="deletingTestKey"
                    @click="stopAndDeleteManagedTestKey"
                  >
                    <Loader2 v-if="deletingTestKey" class="w-3 h-3 animate-spin mr-1" />
                    {{
                      testCredential.managedKeyName
                        ? t("chat.deleteManagedKeyAndStop")
                        : t("common.clear")
                    }}
                  </Button>
                </div>
              </div>

              <!-- Paste an existing key -->
              <div class="space-y-2">
                <p class="text-xs font-semibold text-foreground">
                  {{ t("chat.pasteExistingKey") }}
                </p>
                <Input
                  v-model="testKeyInput"
                  type="password"
                  autocomplete="off"
                  placeholder="sk-..."
                  :aria-label="t('chat.apiKeyPlaintextLabel')"
                  class="h-8 font-mono text-xs"
                  @keydown.enter="applyPastedKey"
                />
                <Input
                  v-model="testKeyLabelInput"
                  type="text"
                  :placeholder="t('chat.keyLabelOptional')"
                  :aria-label="t('chat.keyLabelOptional')"
                  class="h-8 text-xs"
                  @keydown.enter="applyPastedKey"
                />
                <Button
                  variant="secondary"
                  size="sm"
                  class="h-8 w-full text-xs"
                  :disabled="!testKeyInput.trim()"
                  @click="applyPastedKey"
                >
                  {{ t("chat.useThisKey") }}
                </Button>
              </div>

              <!-- Mint a temporary key (admin only) -->
              <template v-if="authStore.isAdmin">
                <div class="border-t border-border/50 pt-3 space-y-2">
                  <p class="text-xs font-semibold text-foreground">{{ t("chat.createTempKey") }}</p>
                  <Input
                    v-model="newTestKeyName"
                    type="text"
                    :aria-label="t('chat.keyNameLabel')"
                    class="h-8 font-mono text-xs"
                  />
                  <label
                    class="flex items-center gap-2 text-xs text-muted-foreground cursor-pointer"
                  >
                    <input
                      v-model="restrictTestKeyModel"
                      type="checkbox"
                      class="size-3.5 accent-primary"
                    />
                    <span>
                      {{ t("chat.restrictKeyToModel", { model: selectedModel || "-" }) }}
                    </span>
                  </label>
                  <div class="flex items-center gap-2">
                    <Input
                      v-model.number="testKeyRpm"
                      type="number"
                      min="1"
                      :placeholder="t('chat.optionalRpmCap')"
                      :aria-label="t('chat.optionalRpmCap')"
                      class="h-8 text-xs font-mono"
                    />
                  </div>
                  <Button
                    size="sm"
                    class="h-8 w-full text-xs"
                    :disabled="creatingTestKey"
                    @click="createManagedTestKey"
                  >
                    <Loader2 v-if="creatingTestKey" class="w-3 h-3 animate-spin mr-1" />
                    {{ t("chat.createAndTest") }}
                  </Button>
                </div>
              </template>

              <p class="text-xs text-muted-foreground leading-relaxed">
                {{ t("chat.testAuthMemoryNote") }}
              </p>
            </PopoverContent>
          </Popover>
        </div>

        <div
          class="col-start-2 row-start-1 justify-self-end flex shrink-0 items-center gap-1 sm:col-auto sm:row-auto sm:justify-self-auto"
        >
          <!-- New conversation clears the context with an undo toast; empty chat just focuses input. -->
          <Button
            variant="ghost"
            size="sm"
            :class="[HEADER_CHIP_CLASS, 'text-xs']"
            :aria-label="t('chat.newConversation')"
            @click="handleNewConversation"
          >
            <SquarePen class="w-3.5 h-3.5" />
            <span class="hidden sm:inline">{{ t("chat.newConversation") }}</span>
          </Button>

          <!-- Settings Toggle -->
          <Tooltip>
            <TooltipTrigger asChild>
              <Button
                variant="ghost"
                size="icon-sm"
                @click="toggleSettings"
                :aria-label="t('chat.advancedSettings')"
                class="relative"
                :class="[HEADER_ICON_BUTTON_CLASS, showSettings ? HEADER_ACTIVE_CLASS : '']"
              >
                <Settings2 class="w-4 h-4" />
                <span
                  v-if="hasActiveSettings && !showSettings"
                  class="absolute top-1.5 right-1.5 w-1.5 h-1.5 rounded-full ring-2 ring-background"
                  :class="ignoredSettings.length > 0 ? 'bg-status-warning' : 'bg-primary'"
                />
              </Button>
            </TooltipTrigger>
            <TooltipContent side="bottom">
              <p>{{ t("chat.advancedSettings") }}</p>
              <p v-if="ignoredSettings.length > 0" class="text-status-warning text-xs mt-0.5">
                {{ t("chat.endpointSwitchIgnored", { count: ignoredSettings.length }) }}
              </p>
            </TooltipContent>
          </Tooltip>
        </div>
      </header>
    </template>

    <!-- Main Content Area -->
    <div class="brand-main-shell flex-1 flex relative overflow-hidden">
      <!-- Chat Area -->
      <div class="flex-1 flex flex-col overflow-hidden">
        <!-- One live region owns the announcement. While tokens stream the log
             region stays `aria-live="off"`: otherwise every appended chunk is
             announced and a reader hears the answer one token at a time. This
             says what is happening, and the region below reads the finished
             answer once. The region is always mounted so it never appears with
             stale text from a restored transcript. -->
        <div class="sr-only" role="status" aria-live="polite" aria-atomic="true">
          {{ liveStatus }}
        </div>
        <div class="sr-only" role="status" aria-live="polite" aria-atomic="true">
          {{ announcedAnswer }}
        </div>

        <!-- Messages -->
        <div
          ref="messagesContainer"
          class="flex-1 overflow-y-auto px-4 scroll-smooth"
          @scroll="handleScroll"
          aria-live="off"
          aria-atomic="false"
          :aria-busy="isLoading"
          :aria-label="t('chat.messagesLabel')"
          role="log"
          tabindex="0"
        >
          <div class="max-w-3xl mx-auto flex flex-col gap-6 py-8 min-h-full">
            <ChatEmptyState
              v-if="messages.length === 0"
              :has-model="!!selectedModel"
              :endpoint="selectedEndpoint"
              :model="selectedModel"
              :model-icon="modelIconFor(selectedModel)"
              @select="handleSelectTemplate"
            />

            <!-- Message List -->
            <transition-group
              tag="div"
              class="flex flex-col gap-6"
              enter-active-class="transition-all duration-300 ease-out"
              leave-active-class="transition-all duration-300 ease-in"
              enter-from-class="opacity-0 translate-y-2"
              leave-to-class="opacity-0 translate-y-2"
            >
              <ChatMessage
                v-for="msg in messages"
                :key="msg.id"
                :message="msg"
                :is-streaming="isLoading && msg.id === lastAssistantMessage?.id"
                @retry="handleRetryMessage"
                @edit="handleEditMessage"
                @inspect="openRunInspector"
                @view-log="handleViewLog"
              />
            </transition-group>

            <ChatPendingToolCalls
              v-if="pendingToolCalls.length > 0 && !isLoading && !isToolCallFormCancelled"
              :pending-tool-calls="pendingToolCalls"
              v-model:tool-outputs="toolOutputs"
              @cancel="cancelPendingToolCalls"
              @submit="submitToolOutputs"
            />
          </div>
        </div>

        <ChatComposer
          ref="composerRef"
          v-model:input="input"
          v-model:attached-files="attachedFiles"
          v-model:web-search-enabled="webSearch.enabled"
          v-model:is-keyboard-visible="isKeyboardVisible"
          v-model:processing-files="isProcessingAttachments"
          :selected-endpoint="selectedEndpoint"
          :supports-vision="selectedModelSupportsVision"
          :web-search-server-enabled="serverWebSearchEnabled"
          :is-loading="isLoading"
          :is-submitting="isSubmitting"
          :can-send="canSend"
          :show-scroll-to-bottom="!isAutoScroll && messages.length > 0"
          :is-mobile="isMobile"
          :has-pending-tools="pendingToolCalls.length > 0"
          @send="handleSendMessage"
          @stop="handleStopGeneration"
          @scroll-to-bottom="scrollToBottom(true)"
        />
      </div>

      <ChatSettings
        v-model:open="showSettings"
        :endpoint="selectedEndpoint"
        :effects="requestEffects"
        v-model:temperature="temperature"
        v-model:temperatureEnabled="temperatureEnabled"
        v-model:maxTokens="maxTokens"
        v-model:maxTokensEnabled="maxTokensEnabled"
        v-model:topP="topP"
        v-model:topPEnabled="topPEnabled"
        v-model:frequencyPenalty="frequencyPenalty"
        v-model:frequencyPenaltyEnabled="frequencyPenaltyEnabled"
        v-model:presencePenalty="presencePenalty"
        v-model:presencePenaltyEnabled="presencePenaltyEnabled"
        v-model:systemPrompt="systemPrompt"
        v-model:systemPromptEnabled="systemPromptEnabled"
        :reasoning-effort="reasoningEffort"
        :reasoning-effort-enabled="reasoningEffortEnabled"
        v-model:streamEnabled="streamEnabled"
        v-model:customVariables="customVariables"
        v-model:tools="tools"
        v-model:webSearch="webSearch"
        :server-web-search-enabled="serverWebSearchEnabled"
        @reset="resetSettings"
        @apply-preset="handleApplyPreset"
      />

      <RunInspector
        :open="!!inspectedMessage"
        :run-number="inspectedRunNumber"
        :status="inspectedRunStatus"
        :endpoint="inspectedMessage?.run?.endpoint || selectedEndpoint"
        :model="inspectedMessage?.run?.model || selectedModel || ''"
        :started-at="inspectedMessage?.run?.startedAt || 0"
        :latency-ms="inspectedMessage?.run?.latencyMs"
        :response-chars="inspectedMessage ? messageText(inspectedMessage).length : undefined"
        :error-message="inspectedMessage?.errorInfo?.message"
        :request-id="
          inspectedMessage?.run?.requestId || inspectedMessage?.errorInfo?.requestId || null
        "
        :payload="inspectedPayload"
        :extra-rows="inspectedExtraRows"
        @close="inspectedMessageId = null"
      />
    </div>

    <ConfirmDialog
      v-model:open="showRetryConfirmDialog"
      :title="t('chat.retryConfirmTitle')"
      :description="t('chat.retryConfirmDescription')"
      :confirm-text="t('chat.retry')"
      :cancel-text="t('common.cancel')"
      @confirm="confirmRetryMessage"
    />
  </AppLayout>
</template>
