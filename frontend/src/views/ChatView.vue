<script setup lang="ts">
import { Eraser, Settings2, SquarePen } from "@lucide/vue";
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
import BrandMark from "@/components/common/BrandMark.vue";
import type { ToolDefinition } from "@/adapters/types";
import type { CustomVariable } from "@/adapters/types";
import { Button } from "@/components/ui/button";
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
  DEFAULT_CHAT_ENDPOINT,
  DEFAULT_GENERATION_VALUES,
  collectSettingEffects,
  getEndpointProfile,
  isChatEndpoint,
  type GenerationSettings,
  type ReasoningEffort,
} from "@/adapters/endpointProfiles";
import { webSearchApi } from "@/services/api/config";
import { useChatStore } from "@/stores/chat";
import { useAuthStore } from "@/stores/auth";
import { STORAGE_KEYS } from "@/constants/storageKeys";

/** Tool name used by the backend for server-side web search (Responses API). */
const WEB_SEARCH_TOOL_NAME = "web_search";

import ConfirmDialog from "@/components/common/ConfirmDialog.vue";
import {
  HEADER_ACTIVE_CLASS,
  HEADER_CHIP_CLASS,
  HEADER_ICON_BUTTON_CLASS,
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
const showClearConfirmDialog = ref(false);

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
  // Abort any in-flight streaming request
  stopGeneration();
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
  temperature: DEFAULT_GENERATION_VALUES.temperature,
  temperatureEnabled: true,
  maxTokens: null,
  maxTokensEnabled: false,
  topP: DEFAULT_GENERATION_VALUES.topP,
  topPEnabled: false,
  frequencyPenalty: DEFAULT_GENERATION_VALUES.frequencyPenalty,
  frequencyPenaltyEnabled: false,
  presencePenalty: DEFAULT_GENERATION_VALUES.presencePenalty,
  presencePenaltyEnabled: false,
  systemPrompt: "",
  systemPromptEnabled: true,
  reasoningEffort: "" as ReasoningEffort | "",
  reasoningEffortEnabled: false,
};

const modelStore = useModelStore();

const parseSpeed = (raw: string | null): number => {
  const v = parseFloat(raw || "1.0");
  if (isNaN(v)) return 1.0;
  return Math.min(4.0, Math.max(0.25, v));
};

const speechVoice = ref(localStorage.getItem(STORAGE_KEYS.SPEECH_VOICE) || "alloy");
const speechSpeed = ref(parseSpeed(localStorage.getItem(STORAGE_KEYS.SPEECH_SPEED)));
const speechModel = ref(localStorage.getItem(STORAGE_KEYS.SPEECH_MODEL) || "tts-1");

const speechVoices = ["alloy", "echo", "fable", "onyx", "nova", "shimmer"];

watch(speechVoice, (val) => {
  localStorage.setItem(STORAGE_KEYS.SPEECH_VOICE, val);
});

watch(speechModel, (val) => {
  localStorage.setItem(STORAGE_KEYS.SPEECH_MODEL, val);
});

watch(speechSpeed, (val) => {
  if (isNaN(val)) {
    speechSpeed.value = 1.0;
    return;
  }
  const clamped = Math.min(4.0, Math.max(0.25, val));
  if (clamped !== val) speechSpeed.value = clamped;
  localStorage.setItem(STORAGE_KEYS.SPEECH_SPEED, speechSpeed.value.toString());
});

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
    if (enabled && serverWebSearchEnabled.value === false) {
      toast.warning(t("chat.webSearch"), {
        description: t("chat.webSearchServerDisabledHelp"),
      });
    }
  }
);

const temperature = ref(defaultSettings.temperature);
const temperatureEnabled = ref(defaultSettings.temperatureEnabled);
const maxTokens = ref<number | null>(defaultSettings.maxTokens);
const maxTokensEnabled = ref(defaultSettings.maxTokensEnabled);
const topP = ref(defaultSettings.topP);
const topPEnabled = ref(defaultSettings.topPEnabled);
const frequencyPenalty = ref(defaultSettings.frequencyPenalty);
const frequencyPenaltyEnabled = ref(defaultSettings.frequencyPenaltyEnabled);
const presencePenalty = ref(defaultSettings.presencePenalty);
const presencePenaltyEnabled = ref(defaultSettings.presencePenaltyEnabled);
const systemPrompt = ref(defaultSettings.systemPrompt);
const systemPromptEnabled = ref(defaultSettings.systemPromptEnabled);
const reasoningEffort = ref(defaultSettings.reasoningEffort);
const reasoningEffortEnabled = ref(defaultSettings.reasoningEffortEnabled);
const customVariables = ref<CustomVariable[]>([]);

const resetSettings = () => {
  temperature.value = defaultSettings.temperature;
  temperatureEnabled.value = defaultSettings.temperatureEnabled;
  maxTokens.value = defaultSettings.maxTokens;
  maxTokensEnabled.value = defaultSettings.maxTokensEnabled;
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
  speechVoice.value = "alloy";
  speechSpeed.value = 1.0;
  speechModel.value = "tts-1";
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

const collectCustomParams = (): Record<string, unknown> => {
  const params: Record<string, unknown> = {};
  for (const variable of customVariables.value) {
    if (!variable.enabled || !variable.key.trim()) continue;
    let value: string | number | boolean = variable.value;
    if (variable.type === "number") {
      const num = Number(variable.value);
      if (!isNaN(num)) value = num;
    } else if (variable.type === "boolean") {
      value = variable.value.toLowerCase() === "true" || variable.value === "1";
    }
    params[variable.key.trim()] = value;
  }
  return params;
};

const activeTools = computed(() => tools.value.filter((tool) => tool.enabled && tool.name.trim()));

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
  if (!previous || previous === val || ignoredSettings.value.length === 0) return;
  toast.warning(t("chat.endpointSwitchIgnored", { count: ignoredSettings.value.length }), {
    description: t("chat.endpointSwitchIgnoredHelp", { endpoint: val }),
  });
});

const canSend = computed(
  () =>
    (input.value.trim().length > 0 || attachedFiles.value.length > 0) &&
    !isLoading.value &&
    !isSubmitting.value &&
    !!selectedModel.value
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
    void loadModels();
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
  if (stopRequested.value) return t("chat.responseStopped");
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
  if (!last || last.failed || stopRequested.value || error.value) return;
  announcedAnswer.value = messageText(last).trim();
});

const isSubmitting = ref(false);

const chatStore = useChatStore();

const toggleSettings = () => {
  showSettings.value = !showSettings.value;
};

const getBaseChatOptions = (): ChatOptions => {
  const opts: ChatOptions = {
    settings: collectSettings(),
    tools: activeTools.value.length > 0 ? activeTools.value : undefined,
    customParams: collectCustomParams(),
    webSearch: webSearch.value,
  };

  if (selectedEndpoint.value === "/v1/audio/speech") {
    opts.voice = speechVoice.value;
    opts.speed = speechSpeed.value;
  }

  return opts;
};

const handleSendMessage = async () => {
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

    await sendMessage(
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

    await smartScrollToBottom();
  } catch (error) {
    input.value = rawInput;
    attachedFiles.value = filesToSend;
    toast.error(t("chat.messageFailed"), {
      description: getErrorMessage(error),
    });
  } finally {
    isSubmitting.value = false;
  }
};

const handleRetryMessage = async (msg: ChatMessageType) => {
  if (isLoading.value || isSubmitting.value) return;

  const model = selectedModel.value;
  if (!model) {
    toast.warning(t("chat.selectModel"));
    return;
  }

  // Find the index of the message to retry
  const idx = messages.value.findIndex((m) => m.id === msg.id);
  if (idx === -1) return;

  // Find the preceding user message index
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

  // Remove the assistant message and all subsequent messages
  messages.value.splice(idx);

  // Remove the user message as well because sendMessage will push a new one
  messages.value.splice(userMsgIdx, 1);
  chatStore.touchChat();

  isSubmitting.value = true;
  isAutoScroll.value = true;

  try {
    await sendMessage(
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
    await smartScrollToBottom();
  } catch (error) {
    toast.error(t("chat.messageFailed"), {
      description: getErrorMessage(error),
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
    (tc) => tc && tc.id && !responseIds.has(tc.id) && tc.function?.name !== WEB_SEARCH_TOOL_NAME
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
      if (!(tc.id in toolOutputs.value)) {
        toolOutputs.value[tc.id] = JSON.stringify({ status: "pending", data: "" }, null, 2);
      }
    }
  },
  { immediate: true }
);

const cancelPendingToolCalls = () => {
  isToolCallFormCancelled.value = true;
  const calls = [...pendingToolCalls.value];
  for (const tc of calls) {
    const toolMsg: ChatMessageType = {
      role: "tool",
      content: JSON.stringify({ error: "Tool execution cancelled by user" }, null, 2),
      tool_call_id: tc.id,
      name: tc.function.name,
    };
    useChatStore().pushMessage(toolMsg);
  }
  toolOutputs.value = {};
};

const submitToolOutputs = async () => {
  if (isLoading.value || isSubmitting.value || !selectedModel.value) return;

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

const handleClearChat = () => {
  showClearConfirmDialog.value = true;
};

const confirmClearChat = () => {
  clearChat();
  showClearConfirmDialog.value = false;
};

const setQuickPrompt = (text: string) => {
  input.value = text;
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
      <header class="config-header-bar flex items-center justify-between h-14 z-20 shrink-0 gap-2">
        <div class="flex min-w-0 flex-1 items-center gap-2">
          <h1 class="brand-heading hidden shrink-0 text-base text-foreground lg:block">
            {{ t("chat.title") }}
          </h1>
          <!-- Model Selector -->
          <Select v-if="models.length > 0" v-model="selectedModel">
            <SelectTrigger
              :aria-label="t('chat.selectModel')"
              :class="[
                HEADER_CHIP_CLASS,
                'flex min-w-0 flex-1 items-center font-mono text-[11px] sm:flex-none sm:max-w-none',
              ]"
            >
              <div class="flex items-center gap-2 min-w-0">
                <BrandMark
                  v-if="selectedModel"
                  size="xs"
                  :icon="modelIconFor(selectedModel)"
                  :label="selectedModel"
                />
                <span class="min-w-0 truncate font-medium sm:max-w-[200px]" v-if="selectedModel">
                  {{ selectedModel }}
                </span>
                <span v-else class="text-muted-foreground">{{ t("chat.selectModel") }}</span>
              </div>
            </SelectTrigger>
            <SelectContent class="min-w-64">
              <SelectItem
                v-for="modelOption in models"
                :key="modelOption.id"
                :value="modelOption.id"
                class="rounded-sm"
              >
                <div class="flex items-center gap-2.5 min-w-0 w-full py-0.5">
                  <BrandMark
                    size="xs"
                    :icon="modelIconFor(modelOption.id)"
                    :label="modelOption.id"
                  />
                  <span
                    class="min-w-0 truncate max-w-[40vw] sm:max-w-[250px] text-[11px] font-mono text-foreground leading-none"
                    :title="modelOption.id"
                    >{{ modelOption.id }}</span
                  >
                </div>
              </SelectItem>
            </SelectContent>
          </Select>

          <!-- Model Selector placeholder: stays interactive so a failed or
               empty load is retryable in place. -->
          <ModelPickerPlaceholder
            v-else
            :loading="isLoadingModels"
            :error="modelsError"
            :label="modelsPlaceholderLabel"
            :to="authStore.isAdmin ? '/models' : undefined"
            @retry="refreshModels"
          />

          <!-- Selected model pricing/context readout -->
          <span
            v-if="selectedModelMeta"
            data-test="model-meta"
            class="hidden shrink-0 text-data-xs text-muted-foreground xl:inline"
          >
            {{ selectedModelMeta }}
          </span>

          <!-- Hairline divider between the primary model picker and the secondary endpoint -->
          <div class="hidden sm:block h-4 w-px bg-border/60 shrink-0" aria-hidden="true" />

          <!-- Endpoint Selector: protocol name first, wire path second -->
          <Select v-model="selectedEndpoint">
            <SelectTrigger
              :class="[
                HEADER_CHIP_CLASS,
                'flex shrink-0 items-center text-[11px] max-w-[30vw] sm:max-w-none',
              ]"
              :aria-label="t('chat.protocolEndpoint')"
            >
              <div class="flex items-center gap-2 min-w-0">
                <span class="font-medium text-foreground truncate">
                  {{ t(activeEndpoint.labelKey) }}
                </span>
                <span class="hidden md:inline text-muted-foreground font-mono text-[11px] truncate">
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
                  <span class="font-mono text-[11px] text-muted-foreground shrink-0">
                    {{ endpointOption.path }}
                  </span>
                </div>
              </SelectItem>
            </SelectContent>
          </Select>
        </div>

        <div class="flex shrink-0 items-center gap-1">
          <!-- New conversation: always reachable, even from an empty canvas where
               the eraser icon used to hide. Goes straight through handleClearChat
               so the existing confirmation still protects typed/loaded turns. -->
          <Button
            variant="outline"
            size="sm"
            class="h-9 gap-1.5 px-2.5 text-xs"
            :aria-label="t('chat.newConversation')"
            @click="handleClearChat"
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
              <p v-if="ignoredSettings.length > 0" class="text-status-warning text-[11px] mt-0.5">
                {{ t("chat.endpointSwitchIgnored", { count: ignoredSettings.length }) }}
              </p>
            </TooltipContent>
          </Tooltip>

          <!-- Clear Chat -->
          <Tooltip v-if="messages.length > 0">
            <TooltipTrigger asChild>
              <Button
                variant="ghost"
                size="icon-sm"
                @click="handleClearChat"
                :aria-label="t('chat.clearChatTitle')"
                class="rounded-lg text-muted-foreground hover:text-destructive hover:bg-destructive/10"
              >
                <Eraser class="w-4 h-4" />
              </Button>
            </TooltipTrigger>
            <TooltipContent side="bottom">
              <p>{{ t("chat.clearChatTitle") }}</p>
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
              @prompt="setQuickPrompt"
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
                @retry="handleRetryMessage"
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
          v-model:input="input"
          v-model:attached-files="attachedFiles"
          v-model:speech-voice="speechVoice"
          v-model:speech-speed="speechSpeed"
          v-model:web-search-enabled="webSearch.enabled"
          v-model:is-keyboard-visible="isKeyboardVisible"
          :selected-endpoint="selectedEndpoint"
          :speech-voices="speechVoices"
          :is-loading="isLoading"
          :is-submitting="isSubmitting"
          :can-send="canSend"
          :show-scroll-to-bottom="!isAutoScroll && messages.length > 0"
          :is-mobile="isMobile"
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
        v-model:reasoningEffort="reasoningEffort"
        v-model:reasoningEffortEnabled="reasoningEffortEnabled"
        v-model:customVariables="customVariables"
        v-model:tools="tools"
        v-model:webSearch="webSearch"
        :server-web-search-enabled="serverWebSearchEnabled"
        v-model:speechVoice="speechVoice"
        v-model:speechSpeed="speechSpeed"
        v-model:speechModel="speechModel"
        @reset="resetSettings"
      />
    </div>

    <!-- Clear Chat Confirmation Dialog -->
    <ConfirmDialog
      v-model:open="showClearConfirmDialog"
      :title="t('chat.clearChatTitle')"
      :description="t('chat.clearChatDescription')"
      :confirm-text="t('common.delete')"
      :cancel-text="t('common.cancel')"
      :danger="true"
      @confirm="confirmClearChat"
    />
  </AppLayout>
</template>
