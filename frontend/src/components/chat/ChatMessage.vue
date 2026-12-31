<script setup lang="ts">
import {
  AlertTriangle,
  Brain,
  Wrench,
  Copy,
  Volume2,
  VolumeX,
  Check,
  ChevronDown,
  Loader2,
  X,
  FileText,
  RotateCcw,
  Pencil,
  Settings2,
  Square,
  PanelRightOpen,
} from "@lucide/vue";
import MarkdownIt from "markdown-it";
import { useClipboard } from "@vueuse/core";
import { computed, ref, onUnmounted, watch } from "vue";
import { highlightCode } from "@/utils/highlighter";
import { useI18n } from "vue-i18n";

import type { ChatMessage } from "@/types/schemas";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { sanitizeMarkdownHtml } from "@/utils/sanitize";
import { useChatStore } from "@/stores/chat";
import { csrfHeaders } from "@/services/csrf";
import { useModelStore } from "@/stores/models";
import { toast } from "vue-sonner";
import { useTtsSettings } from "@/composables/useTtsSettings";
import StatusBadge from "@/components/common/StatusBadge.vue";
import { formatCost, formatDuration, formatTokens } from "@/utils/format";

const previewImageUrl = ref<string | null>(null);
const openImageModal = (url: string) => {
  previewImageUrl.value = url;
};
const closeImageModal = () => {
  previewImageUrl.value = null;
};

const props = withDefaults(
  defineProps<{
    message: ChatMessage;
    isStreaming?: boolean;
  }>(),
  { isStreaming: false }
);

const emit = defineEmits<{
  (e: "retry", message: ChatMessage): void;
  (e: "edit", message: ChatMessage): void;
  (e: "inspect", message: ChatMessage): void;
  (e: "view-log", requestId: string): void;
}>();

const { t, locale } = useI18n();

/**
 * The author label is user-facing text, so it is translated. It also names the
 * per-message group below: a scroll region full of unnamed groups is a
 * tab-stop maze for a screen reader.
 */
const roleLabel = computed(() =>
  props.message.role === "user"
    ? t("chat.roleHuman")
    : props.message.role === "tool"
      ? t("chat.roleTool")
      : t("chat.roleModel")
);

const md = new MarkdownIt({
  html: true,
  linkify: true,
  breaks: true,
});

// The page's single <h1> is the console title; shift model headings down one
// level (`#` -> h2, `##` -> h3, ...) so transcripts keep their relative order
// without minting a competing h1 or duplicating two levels onto the same size.
const SHIFTED_HEADINGS: Record<string, string> = {
  h1: "h2",
  h2: "h3",
  h3: "h4",
  h4: "h5",
  h5: "h6",
  h6: "h6",
};
const defaultHeadingOpen = md.renderer.rules.heading_open;
const defaultHeadingClose = md.renderer.rules.heading_close;

// Wide tables scroll inside their own frame instead of stretching the column.
const defaultTableOpen = md.renderer.rules.table_open;
const defaultTableClose = md.renderer.rules.table_close;
md.renderer.rules.table_open = (tokens, idx, options, env, self) => {
  const open = defaultTableOpen
    ? defaultTableOpen(tokens, idx, options, env, self)
    : self.renderToken(tokens, idx, options);
  return `<div class="markdown-table-wrap my-3 w-full overflow-x-auto rounded-lg border border-border/40">${open}`;
};
md.renderer.rules.table_close = (tokens, idx, options, env, self) => {
  const close = defaultTableClose
    ? defaultTableClose(tokens, idx, options, env, self)
    : self.renderToken(tokens, idx, options);
  return `${close}</div>`;
};
md.renderer.rules.heading_open = (tokens, idx, options, env, self) => {
  const token = tokens[idx];
  if (token && SHIFTED_HEADINGS[token.tag]) token.tag = SHIFTED_HEADINGS[token.tag];
  return defaultHeadingOpen
    ? defaultHeadingOpen(tokens, idx, options, env, self)
    : self.renderToken(tokens, idx, options);
};
md.renderer.rules.heading_close = (tokens, idx, options, env, self) => {
  const token = tokens[idx];
  if (token && SHIFTED_HEADINGS[token.tag]) token.tag = SHIFTED_HEADINGS[token.tag];
  return defaultHeadingClose
    ? defaultHeadingClose(tokens, idx, options, env, self)
    : self.renderToken(tokens, idx, options);
};

// The code-block copy buttons live inside v-html and render their own
// feedback. VueUse owns the feedback window so no per-click timer survives.
const { copy: copyCode, copied: codeCopied } = useClipboard({
  legacy: true,
  copiedDuring: 2000,
});
let lastCodeCopyButton: Element | null = null;

const setCodeCopyFeedback = (btn: Element, copied: boolean): void => {
  const copyText = btn.querySelector(".copy-text");
  const copyIcon = btn.querySelector(".copy-icon");
  const checkIcon = btn.querySelector(".check-icon");
  if (copyText) copyText.textContent = copied ? t("common.copied") : t("common.copy");
  if (!copyIcon || !checkIcon) return;
  copyIcon.classList.toggle("hidden", copied);
  checkIcon.classList.toggle("hidden", !copied);
};

watch(codeCopied, (copied) => {
  if (copied || !lastCodeCopyButton) return;
  setCodeCopyFeedback(lastCodeCopyButton, false);
  lastCodeCopyButton = null;
});

const escapeAttr = (value: string) =>
  value.replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

/** Fence info may carry arbitrary text; keep the class-safe token only. */
const languageLabel = (lang: string): string => {
  const token = lang.trim().split(/\s+/)[0] ?? "";
  return /^[\w+#.-]+$/.test(token) ? token : "code";
};

const renderCodeBlock = (code: string, lang: string) => {
  // highlight.js escapes the source it tokenizes; unknown languages come back
  // as escaped plain text from highlightCode().
  const langLabel = languageLabel(lang);
  const highlighted = highlightCode(code, langLabel);

  return `<div class="code-block-wrapper my-4 overflow-hidden rounded-xl border border-code-border bg-code-bg font-mono">
  <div class="flex items-center justify-between px-4 py-2 border-b border-code-border bg-code-header-bg text-xs text-muted-foreground select-none">
    <span class="font-medium lowercase">${langLabel}</span>
    <button type="button" class="code-copy-btn flex items-center gap-1 min-h-6 px-2 rounded hover:text-foreground transition-colors cursor-pointer max-sm:min-h-11 max-sm:px-3 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring/50" aria-label="${escapeAttr(t("chat.copyCode"))}">
      <svg xmlns="http://www.w3.org/2000/svg" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="copy-icon"><rect width="14" height="14" x="8" y="8" rx="2" ry="2"/><path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"/></svg>
      <svg xmlns="http://www.w3.org/2000/svg" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="check-icon hidden text-status-success"><polyline points="20 6 9 17 4 12"/></svg>
      <span class="copy-text text-[11px] font-sans">${escapeAttr(t("common.copy"))}</span>
    </button>
  </div>
  <pre class="p-4 overflow-x-auto text-[13px] leading-relaxed text-foreground/90"><code class="language-${langLabel}">${highlighted}</code></pre>
</div>
`;
};

md.renderer.rules.fence = (tokens, idx) => {
  const token = tokens[idx];
  return renderCodeBlock(token.content, token.info.trim());
};

md.renderer.rules.code_block = (tokens, idx) => {
  const token = tokens[idx];
  return renderCodeBlock(token.content, "");
};

// Markdown images are zoomable. Wrap the rendered image element in a real
// button so the lightbox stays reachable by keyboard (the same pattern
// LogImagePreview uses). The name comes from the image's alt text; a decorative
// image falls back to the localized "image" label rather than shipping a
// nameless button.
md.renderer.rules.image = (tokens, idx, options, env, self) => {
  const token = tokens[idx];
  const alt = self.renderInlineAsText(token.children ?? [], options, env);
  const altIndex = token.attrIndex("alt");
  if (altIndex >= 0) {
    token.attrs![altIndex][1] = alt;
  }
  const label = alt.trim() || t("images.image");
  return `<button type="button" class="zoomable-image focus-visible-ring" aria-label="${escapeAttr(label)}">${self.renderToken(tokens, idx, options)}</button>`;
};

const handleCodeCopy = async (btn: Element) => {
  const wrapper = btn.closest(".code-block-wrapper");
  const codeEl = wrapper?.querySelector("code");
  if (!codeEl) return;

  try {
    await copyCode(codeEl.textContent || "");
    if (lastCodeCopyButton && lastCodeCopyButton !== btn) {
      setCodeCopyFeedback(lastCodeCopyButton, false);
    }
    lastCodeCopyButton = btn;
    setCodeCopyFeedback(btn, true);
  } catch (err) {
    console.error("Failed to copy code snippet:", err);
  }
};

const handleContentClick = (e: MouseEvent) => {
  const target = e.target as HTMLElement;

  // Keyboard activation of a zoomable image reports the wrapper button, so
  // resolve the image through it instead of matching the image tag alone.
  const zoomWrapper = target.closest(".zoomable-image");
  const zoomedImg = zoomWrapper
    ? zoomWrapper.querySelector("img")
    : target instanceof HTMLImageElement
      ? target
      : null;
  if (zoomedImg?.src) {
    openImageModal(zoomedImg.src);
    return;
  }

  const btn = target.closest(".code-copy-btn");
  if (btn) {
    handleCodeCopy(btn);
  }
};

const reasoningUserExpanded = ref<boolean | null>(null);
const isToolCallsExpanded = ref(false);
const isWebSearchExpanded = ref(false);
const isToolUseExpanded = ref(false);

/** Prefer structured error detail; fall back to legacy transcripts' text marker. */
const failureDetail = computed(
  () =>
    props.message.errorInfo?.message ||
    getMessageText(props.message)
      .replace(/\*\*Error:\*\*\s*/g, "")
      .trim() ||
    t("chat.unknownError")
);

const hasTokenUsage = computed(
  () =>
    props.message.run?.promptTokens !== undefined ||
    props.message.run?.completionTokens !== undefined
);

const hasReasoningContent = computed(() => {
  return (props.message.reasoning_content?.trim().length ?? 0) > 0;
});

const activeToolCalls = computed(() => {
  return (props.message.tool_calls || []).filter((tc) => tc != null);
});

const hasToolCalls = computed(() => {
  return activeToolCalls.value.length > 0;
});

const toolUseCalls = computed(() => {
  const content = props.message.content;
  if (!Array.isArray(content)) return [];
  return content.filter(
    (
      part
    ): part is { type: "tool_use"; id: string; name: string; input: Record<string, unknown> } =>
      part.type === "tool_use"
  );
});

// Image parts from message content (for assistant messages with image generation)
const imageParts = computed(() => {
  const content = props.message.content;
  if (!Array.isArray(content)) return [];
  return content.filter(
    (part): part is { type: "image_url"; image_url: { url: string } } => part.type === "image_url"
  );
});

const hasImageParts = computed(() => imageParts.value.length > 0);

const extractText = (content: ChatMessage["content"]): string => {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content
      .filter((part): part is { type: "text"; text: string } => part.type === "text")
      .map((part) => part.text)
      .join("\n");
  }
  return "";
};

const markdownToHtml = (text: string) => sanitizeMarkdownHtml(md.render(text));

// A streaming response appends to `content` on every flush. Re-parsing the whole
// message each time (markdown + DOMPurify + syntax highlighting) is O(n²), so the
// settled prefix is rendered once, frozen at a blank-line boundary, and only the
// growing tail is re-rendered. `renderFull` runs when the stream ends: a full
// pass corrects anything a boundary split could not see (reference-style links,
// HTML blocks spanning blank lines).
const renderedContent = ref("");
let frozenHtml = "";
let frozenLength = 0;
let renderedSource = "";

const hasBalancedFences = (text: string): boolean => {
  const fences = text.match(/^[ \t]*```/gm);
  return !fences || fences.length % 2 === 0;
};

/** First blank-line boundary after `from` that is safe to freeze at (-1 if none). */
const findFreezePoint = (source: string, from: number): number => {
  let index = source.indexOf("\n\n", from);
  while (index !== -1) {
    const candidate = index + 2;
    if (hasBalancedFences(source.slice(0, candidate))) return candidate;
    index = source.indexOf("\n\n", candidate);
  }
  return -1;
};

const renderIncremental = () => {
  const source = extractText(props.message.content);
  if (!source.startsWith(renderedSource)) {
    // Content was replaced or edited rather than appended to: start over.
    frozenHtml = "";
    frozenLength = 0;
  }
  renderedSource = source;

  const freezePoint = findFreezePoint(source, frozenLength);
  if (freezePoint > frozenLength) {
    frozenHtml += markdownToHtml(source.slice(frozenLength, freezePoint));
    frozenLength = freezePoint;
  }
  renderedContent.value = frozenHtml + markdownToHtml(source.slice(frozenLength));
};

const renderFull = () => {
  renderedSource = extractText(props.message.content);
  frozenHtml = "";
  frozenLength = 0;
  renderedContent.value = markdownToHtml(renderedSource);
};

watch(
  () => props.message.content,
  () => renderIncremental(),
  { immediate: true, deep: true }
);

const formatToolArguments = (args: string): string => {
  try {
    const parsed = JSON.parse(args);
    return JSON.stringify(parsed, null, 2);
  } catch {
    return args;
  }
};

const chatStore = useChatStore();
const modelStore = useModelStore();

// The stream settled: re-render this message in one full pass so an incremental
// freeze boundary can never leave a stale interpretation behind.
watch(
  () => chatStore.isLoading,
  (loading) => {
    if (!loading) renderFull();
  }
);

// The rendered HTML carries translated chrome (the code block's copy label), so
// a locale switch has to rebuild it; otherwise the block keeps the old language
// until the message streams again.
watch(locale, () => renderFull());

const isTtsLoading = ref(false);
const { copy: copyMessage, copied: isCopied } = useClipboard({
  legacy: true,
  copiedDuring: 2000,
});
const ttsAbortController = ref<AbortController | null>(null);

// Track available browser voices (populated asynchronously)
const browserVoices = ref<SpeechSynthesisVoice[]>([]);

const updateBrowserVoices = () => {
  browserVoices.value = speechSynthesis.getVoices();
};

if (typeof speechSynthesis !== "undefined") {
  updateBrowserVoices();
  speechSynthesis.addEventListener("voiceschanged", updateBrowserVoices);
}

onUnmounted(() => {
  if (waitTimer) clearInterval(waitTimer);
  ttsAbortController.value?.abort();
  if (typeof speechSynthesis !== "undefined") {
    speechSynthesis.cancel();
    speechSynthesis.removeEventListener("voiceschanged", updateBrowserVoices);
  }
});

const getMessageText = (msg: ChatMessage): string => {
  const content = msg.content;
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content
      .filter((p): p is { type: "text"; text: string } => p.type === "text")
      .map((p) => p.text)
      .join("\n");
  }
  return "";
};

const handleCopy = async () => {
  try {
    await copyMessage(getMessageText(props.message));
  } catch (err) {
    console.error("Failed to copy text:", err);
  }
};

const {
  speechModel,
  speechVoice,
  speechSpeed,
  availableVoiceNames,
  isBrowserTts,
  isGptTts,
  resolveModel: resolveTtsModel,
  GPT_TTS_VOICES,
} = useTtsSettings();

const ttsCapableModels = computed(() => modelStore.models.filter((m) => m.supports_tts));
const effectiveSpeechModel = computed({
  get: () => resolveTtsModel(modelStore.models),
  set: (val: string) => {
    speechModel.value = val;
  },
});

const getTtsModel = () => resolveTtsModel(modelStore.models);

const isThinkingStreaming = computed(
  () => props.isStreaming && hasReasoningContent.value && !getMessageText(props.message)
);
const isThinkingExpanded = computed({
  get: () => reasoningUserExpanded.value ?? isThinkingStreaming.value,
  set: (val: boolean) => {
    reasoningUserExpanded.value = val;
  },
});

const isWaitingFirstByte = computed(
  () =>
    props.isStreaming &&
    !getMessageText(props.message) &&
    !hasReasoningContent.value &&
    !hasToolCalls.value
);
const waitingSeconds = ref(0);
let waitTimer: ReturnType<typeof setInterval> | null = null;
watch(
  isWaitingFirstByte,
  (waiting) => {
    if (waitTimer) {
      clearInterval(waitTimer);
      waitTimer = null;
    }
    if (!waiting) return;
    const startedAt = props.message.run?.startedAt || Date.now();
    const updateSeconds = () => {
      waitingSeconds.value = Math.max(0, Math.floor((Date.now() - startedAt) / 1000));
    };
    updateSeconds();
    waitTimer = setInterval(updateSeconds, 500);
  },
  { immediate: true }
);

const handleBrowserTts = (text: string, voice: string): SpeechSynthesisUtterance => {
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.rate = speechSpeed.value;

  const voices = browserVoices.value.length > 0 ? browserVoices.value : speechSynthesis.getVoices();
  const exactMatch = voices.find((v) => v.name === voice);
  if (exactMatch) {
    utterance.voice = exactMatch;
    utterance.lang = exactMatch.lang;
  }

  return utterance;
};

const handleReadAloud = async () => {
  const msgId = props.message.id;
  if (!msgId) return;

  // If already playing this message, stop it
  if (chatStore.currentlyPlayingId === msgId) {
    speechSynthesis.cancel();
    chatStore.stopAudio();
    return;
  }

  // Ignore clicks while a TTS request is already in flight for this message.
  // Without this guard a second click fires a duplicate request; when both
  // resolve, the second handler revokes the first blob URL and playAudio
  // drops the second URL, leaving the message silently unplayed.
  if (isTtsLoading.value) return;

  // Cancel any in-flight TTS request
  ttsAbortController.value?.abort();
  ttsAbortController.value = new AbortController();

  const storeMsg = chatStore.messages.find((m) => m.id === msgId);
  const existingAudioUrl = storeMsg?.audioUrl || props.message.audioUrl;
  if (existingAudioUrl) {
    chatStore.playAudio(msgId, existingAudioUrl);
    return;
  }

  isTtsLoading.value = true;
  try {
    const textToSpeech = getMessageText(props.message);

    if (!textToSpeech.trim()) return;

    const ttsModel = getTtsModel();

    // Use browser TTS if no model is configured or user chose browser
    if (ttsModel === "browser") {
      const utterance = handleBrowserTts(textToSpeech.trim(), speechVoice.value);

      // Play using browser's speech synthesis
      speechSynthesis.cancel(); // Cancel any ongoing speech
      speechSynthesis.speak(utterance);

      // For browser TTS, we don't have a blob URL, so just track playing state
      chatStore.currentlyPlayingId = msgId;

      utterance.onend = () => {
        chatStore.currentlyPlayingId = null;
      };
      utterance.onerror = (event) => {
        chatStore.currentlyPlayingId = null;
        if ((event as SpeechSynthesisErrorEvent).error !== "canceled") {
          toast.error(t("chat.messageFailed"), {
            description: t("dialogs.errorGenerating"),
          });
        }
      };

      return;
    }

    // API-based TTS
    const voice = speechVoice.value || "alloy";
    const speed = speechSpeed.value;

    const response = await fetch("/v1/audio/speech", {
      method: "POST",
      credentials: "same-origin",
      headers: {
        "Content-Type": "application/json",
        ...csrfHeaders("POST"),
      },
      body: JSON.stringify({
        model: ttsModel,
        input: textToSpeech.trim(),
        voice,
        speed,
        response_format: "mp3",
      }),
      signal: ttsAbortController.value?.signal,
    });

    if (!response.ok) {
      let errData;
      try {
        errData = await response.json();
      } catch {
        errData = await response.text();
      }
      const errMsg = errData?.error?.message || errData?.message || `HTTP ${response.status}`;
      throw new Error(errMsg);
    }

    const blob = await response.blob();

    // Revoke the previous blob URL to prevent a memory leak — but never while
    // audio playback is still using it, or the sound dies silently.
    const prevAudioUrl = storeMsg?.audioUrl || props.message.audioUrl;
    if (
      prevAudioUrl &&
      prevAudioUrl.startsWith("blob:") &&
      chatStore.currentlyPlayingId !== msgId
    ) {
      URL.revokeObjectURL(prevAudioUrl);
    }

    const audioUrl = URL.createObjectURL(blob);

    if (storeMsg) {
      storeMsg.audioUrl = audioUrl;
      // The store persists on an explicit dirty flag, not a deep watcher.
      chatStore.touchChat();
    }

    chatStore.playAudio(msgId, audioUrl);
  } catch (err: unknown) {
    // A newer read-aloud (or unmount) aborted this request — not an error.
    if ((err as Error).name === "AbortError") return;
    console.error("Read aloud failed:", err);
    const errorMessage = (err as Error).message || t("dialogs.errorGenerating");
    toast.error(t("chat.messageFailed"), {
      description: errorMessage,
    });
  } finally {
    isTtsLoading.value = false;
  }
};
</script>

<template>
  <div
    class="flex flex-col gap-3 group py-6 border-b border-border/20 last:border-0 relative outline-none focus-within:ring-1 focus-within:ring-border/50"
    role="group"
    :aria-label="roleLabel"
  >
    <!-- Header: Meta & Actions -->
    <div class="flex items-center justify-between gap-2">
      <div class="flex min-w-0 items-center gap-2">
        <span
          class="text-xs uppercase tracking-wider font-semibold"
          :class="{
            'text-foreground/80': message.role === 'user',
            'text-foreground': message.role === 'assistant',
            'text-action-amber': message.role === 'tool',
          }"
        >
          {{ roleLabel }}
        </span>
        <span
          v-if="message.role === 'assistant' && message.run?.model"
          class="truncate font-mono text-xs text-muted-foreground"
          :title="message.run.model"
        >
          {{ message.run.model }}
        </span>
      </div>

      <!-- Actions (Visible on hover; always visible on touch devices) -->
      <div
        v-if="message.role === 'assistant' && !message.failed && getMessageText(message)"
        class="flex items-center gap-1 opacity-0 group-focus-within:opacity-100 group-hover:opacity-100 [@media(hover:none)]:opacity-100 transition-opacity duration-200"
      >
        <Tooltip>
          <TooltipTrigger as-child>
            <button
              type="button"
              @click="handleReadAloud"
              class="touch-target touch-target-square p-1.5 rounded-md hover:bg-muted/40 text-muted-foreground hover:text-foreground transition-colors flex items-center justify-center focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
              :aria-label="
                chatStore.currentlyPlayingId === message.id
                  ? t('chat.stopReading')
                  : t('chat.readAloud')
              "
            >
              <Loader2 v-if="isTtsLoading" class="w-3.5 h-3.5 animate-spin text-primary" />
              <VolumeX
                v-else-if="chatStore.currentlyPlayingId === message.id"
                class="w-3.5 h-3.5 text-primary animate-pulse"
              />
              <Volume2 v-else class="w-3.5 h-3.5" />
            </button>
          </TooltipTrigger>
          <TooltipContent>
            {{
              chatStore.currentlyPlayingId === message.id
                ? t("chat.stopReading")
                : isTtsLoading
                  ? t("chat.generatingSpeech")
                  : t("chat.readAloud")
            }}
          </TooltipContent>
        </Tooltip>

        <Tooltip>
          <TooltipTrigger as-child>
            <button
              type="button"
              @click="handleCopy"
              class="touch-target touch-target-square p-1.5 rounded-md hover:bg-muted/40 text-muted-foreground hover:text-foreground transition-colors flex items-center justify-center focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
              :aria-label="t('chat.copyMessage')"
            >
              <Check v-if="isCopied" class="w-3.5 h-3.5 text-status-success" />
              <Copy v-else class="w-3.5 h-3.5" />
            </button>
          </TooltipTrigger>
          <TooltipContent>{{ isCopied ? t("common.copied") : t("common.copy") }}</TooltipContent>
        </Tooltip>

        <Tooltip>
          <TooltipTrigger as-child>
            <button
              type="button"
              @click="emit('retry', message)"
              class="touch-target touch-target-square p-1.5 rounded-md hover:bg-muted/40 text-muted-foreground hover:text-foreground transition-colors flex items-center justify-center focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
              :aria-label="t('chat.retry')"
            >
              <RotateCcw class="w-3.5 h-3.5" />
            </button>
          </TooltipTrigger>
          <TooltipContent>{{ t("chat.retry") }}</TooltipContent>
        </Tooltip>

        <Popover>
          <Tooltip>
            <TooltipTrigger as-child>
              <PopoverTrigger as-child>
                <button
                  type="button"
                  class="touch-target touch-target-square p-1.5 rounded-md hover:bg-muted/40 text-muted-foreground hover:text-foreground transition-colors flex items-center justify-center focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
                  :aria-label="t('chat.ttsSettings')"
                >
                  <Settings2 class="w-3.5 h-3.5" />
                </button>
              </PopoverTrigger>
            </TooltipTrigger>
            <TooltipContent>{{ t("chat.ttsSettings") }}</TooltipContent>
          </Tooltip>
          <PopoverContent class="w-72 space-y-3 p-3" align="start">
            <p class="text-xs text-muted-foreground">{{ t("chat.ttsPlaybackOnly") }}</p>
            <div class="space-y-1.5">
              <Label class="text-xs text-muted-foreground">{{ t("chat.ttsModel") }}</Label>
              <Select v-model="effectiveSpeechModel">
                <SelectTrigger class="h-8 text-xs" :aria-label="t('chat.ttsModel')">
                  <SelectValue :placeholder="t('chat.selectModel')" />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="browser">{{ t("chat.browserTts") }}</SelectItem>
                  <SelectItem v-for="m in ttsCapableModels" :key="m.name" :value="m.name">
                    {{ m.name }}
                  </SelectItem>
                </SelectContent>
              </Select>
            </div>
            <div class="space-y-1.5">
              <Label class="text-xs text-muted-foreground">{{ t("chat.speechVoice") }}</Label>
              <Select v-if="isBrowserTts" v-model="speechVoice">
                <SelectTrigger class="h-8 text-xs" :aria-label="t('chat.speechVoice')">
                  <SelectValue :placeholder="t('chat.selectVoice')" />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem v-for="v in availableVoiceNames" :key="v" :value="v">
                    {{ v }}
                  </SelectItem>
                </SelectContent>
              </Select>
              <Select v-else-if="isGptTts" v-model="speechVoice">
                <SelectTrigger class="h-8 text-xs" :aria-label="t('chat.speechVoice')">
                  <SelectValue :placeholder="t('chat.selectVoice')" />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem v-for="v in GPT_TTS_VOICES" :key="v" :value="v">
                    {{ v }}
                  </SelectItem>
                </SelectContent>
              </Select>
              <Input
                v-else
                v-model="speechVoice"
                type="text"
                :aria-label="t('chat.speechVoice')"
                :placeholder="t('chat.speechVoicePlaceholder')"
                class="h-8 bg-background text-xs shadow-none"
              />
            </div>
            <div class="space-y-1.5">
              <Label class="text-xs text-muted-foreground">{{ t("chat.speechSpeed") }}</Label>
              <div class="flex items-center gap-2">
                <Input
                  v-model.number="speechSpeed"
                  type="number"
                  :aria-label="t('chat.speechSpeed')"
                  min="0.25"
                  max="4.0"
                  step="0.05"
                  class="h-8 flex-1 bg-background text-xs shadow-none"
                />
                <span class="whitespace-nowrap text-xs text-muted-foreground">x (0.25 - 4.0)</span>
              </div>
            </div>
          </PopoverContent>
        </Popover>
      </div>

      <div
        v-else-if="message.role === 'user'"
        class="flex items-center gap-1 opacity-0 group-focus-within:opacity-100 group-hover:opacity-100 [@media(hover:none)]:opacity-100 transition-opacity duration-200"
      >
        <Tooltip>
          <TooltipTrigger as-child>
            <button
              type="button"
              @click="emit('edit', message)"
              class="touch-target touch-target-square p-1.5 rounded-md hover:bg-muted/40 text-muted-foreground hover:text-foreground transition-colors flex items-center justify-center focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
              :aria-label="t('chat.editMessage')"
            >
              <Pencil class="w-3.5 h-3.5" />
            </button>
          </TooltipTrigger>
          <TooltipContent>{{ t("chat.editMessage") }}</TooltipContent>
        </Tooltip>
      </div>
    </div>

    <!-- Content -->
    <div class="min-w-0 flex flex-col gap-4">
      <!-- Tool Output Block -->
      <div v-if="message.role === 'tool'" class="w-full min-w-0">
        <div class="text-xs font-mono font-medium text-action-amber mb-2 flex items-center gap-1.5">
          <Wrench class="w-3.5 h-3.5" />
          <span>{{ message.name || message.tool_call_id }}()</span>
          <span
            v-if="message.cancelled"
            class="ml-1 rounded border border-border/60 bg-muted/40 px-1.5 py-0.5 font-sans text-xs font-normal text-muted-foreground"
          >
            {{ t("chat.toolCancelledBadge") }}
          </span>
        </div>
        <pre
          v-if="!message.cancelled"
          class="text-code-xs text-foreground/85 whitespace-pre-wrap overflow-x-auto rounded-lg border border-code-border bg-code-bg p-3"
          >{{
            typeof message.content === "string"
              ? formatToolArguments(message.content)
              : JSON.stringify(message.content, null, 2)
          }}</pre>
      </div>

      <!-- Assistant / User Content Block -->
      <div v-else class="w-full flex flex-col gap-4">
        <div
          v-if="isWaitingFirstByte"
          class="flex items-center gap-2 text-xs text-muted-foreground"
          role="status"
        >
          <Loader2 class="size-3.5 animate-spin text-primary" aria-hidden="true" />
          <span>{{ t("chat.waitingFirstByte") }}</span>
          <span class="font-mono tabular-nums text-muted-foreground/80">{{ waitingSeconds }}s</span>
        </div>

        <!-- System Traces (Reasoning) -->
        <div
          v-if="hasReasoningContent"
          class="w-full rounded-lg border border-border/50 bg-background/45 p-3"
        >
          <button
            type="button"
            @click="isThinkingExpanded = !isThinkingExpanded"
            :aria-expanded="isThinkingExpanded"
            class="flex items-center gap-2 rounded-md text-xs font-semibold uppercase tracking-wider transition-colors w-full text-left text-muted-foreground hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring/50"
          >
            <Brain
              class="w-3 h-3 text-action-violet"
              :class="{ 'animate-pulse': isStreaming }"
              aria-hidden="true"
            />
            <span>{{ t("chat.reasoningTrace") }}</span>
            <span class="opacity-60 lowercase ml-2 font-medium font-mono"
              >({{ t("chat.charCount", { count: message.reasoning_content?.length || 0 }) }})</span
            >
            <ChevronDown
              class="ml-auto size-3.5 shrink-0 transition-transform"
              :class="{ 'rotate-180': isThinkingExpanded }"
              aria-hidden="true"
            />
          </button>
          <div
            v-if="isThinkingExpanded"
            class="mt-3 pt-3 border-t border-border/50 text-code-xs text-muted-foreground whitespace-pre-wrap max-h-96 overflow-y-auto"
          >
            {{ message.reasoning_content }}
          </div>
        </div>

        <!-- Tool Calls Traces -->
        <div
          v-if="hasToolCalls"
          class="w-full rounded-lg border border-border/50 bg-background/45 p-3"
        >
          <button
            type="button"
            @click="isToolCallsExpanded = !isToolCallsExpanded"
            :aria-expanded="isToolCallsExpanded"
            class="flex items-center gap-2 rounded-md text-xs font-semibold uppercase tracking-wider transition-colors w-full text-left text-muted-foreground hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring/50"
          >
            <Wrench class="w-3 h-3 text-action-blue" aria-hidden="true" />
            <span>{{ t("chat.toolCalls") }}</span>
            <span class="opacity-50 lowercase ml-2 font-medium"
              >({{ activeToolCalls.length }})</span
            >
            <ChevronDown
              class="ml-auto size-3.5 shrink-0 transition-transform"
              :class="{ 'rotate-180': isToolCallsExpanded }"
              aria-hidden="true"
            />
          </button>
          <div v-if="isToolCallsExpanded" class="mt-3 space-y-3 pt-3 border-t border-border/50">
            <div v-for="(toolCall, index) in activeToolCalls" :key="toolCall.id ?? `tool-${index}`">
              <div class="text-[11px] font-mono text-action-blue mb-1">
                › {{ toolCall.function.name }}()
              </div>
              <pre
                class="text-code-xs rounded-lg text-foreground/85 whitespace-pre-wrap p-3 border border-code-border bg-code-bg"
                >{{ formatToolArguments(toolCall.function.arguments) }}</pre>
            </div>
          </div>
        </div>

        <!-- Web Search Traces -->
        <div
          v-if="message.web_search_calls?.some((c) => c != null)"
          class="w-full rounded-lg border border-border/50 bg-background/45 p-3"
        >
          <button
            type="button"
            @click="isWebSearchExpanded = !isWebSearchExpanded"
            :aria-expanded="isWebSearchExpanded"
            class="flex items-center gap-2 rounded-md text-xs font-semibold uppercase tracking-wider transition-colors w-full text-left text-muted-foreground hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring/50"
          >
            <span
              class="w-3 h-3 flex items-center justify-center text-action-blue"
              aria-hidden="true"
            >
              <svg
                xmlns="http://www.w3.org/2000/svg"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                stroke-width="2"
                stroke-linecap="round"
                stroke-linejoin="round"
                class="w-3 h-3"
              >
                <circle cx="12" cy="12" r="10" />
                <path d="M12 2a14.5 14.5 0 0 0 0 20 14.5 14.5 0 0 0 0-20" />
                <path d="M2 12h20" />
              </svg>
            </span>
            <span>{{ t("chat.webSearch") }}</span>
            <ChevronDown
              class="ml-auto size-3.5 shrink-0 transition-transform"
              :class="{ 'rotate-180': isWebSearchExpanded }"
              aria-hidden="true"
            />
          </button>
          <div v-if="isWebSearchExpanded" class="mt-3 space-y-3 pt-3 border-t border-border/50">
            <div
              v-for="(call, index) in (props.message.web_search_calls || []).filter(
                (c) => c != null
              )"
              :key="call.id ?? `search-${index}`"
            >
              <div class="flex items-center gap-2 mb-1">
                <span class="text-[11px] font-mono text-action-blue">› search</span>
                <span
                  v-if="call.status === 'in_progress'"
                  class="text-[11px] font-medium text-action-amber animate-pulse"
                  >{{ t("chat.searching") }}</span
                >
                <span v-else class="text-[11px] font-medium text-status-success">{{
                  t("chat.completed")
                }}</span>
              </div>
              <div class="text-xs text-muted-foreground pl-2">"{{ call.query }}"</div>
            </div>
          </div>
        </div>

        <!-- Anthropic Tool Use -->
        <div
          v-if="toolUseCalls.length > 0"
          class="w-full rounded-lg border border-border/50 bg-background/45 p-3"
        >
          <button
            type="button"
            @click="isToolUseExpanded = !isToolUseExpanded"
            :aria-expanded="isToolUseExpanded"
            class="flex items-center gap-2 rounded-md text-xs font-semibold uppercase tracking-wider transition-colors w-full text-left text-muted-foreground hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring/50"
          >
            <Wrench class="w-3 h-3 text-action-blue" aria-hidden="true" />
            <span>{{ t("chat.toolUse") }}</span>
            <span class="opacity-50 lowercase ml-2 font-medium">({{ toolUseCalls.length }})</span>
            <ChevronDown
              class="ml-auto size-3.5 shrink-0 transition-transform"
              :class="{ 'rotate-180': isToolUseExpanded }"
              aria-hidden="true"
            />
          </button>
          <div v-if="isToolUseExpanded" class="mt-3 space-y-3 pt-3 border-t border-border/50">
            <div v-for="(toolUse, index) in toolUseCalls" :key="toolUse.id ?? `tooluse-${index}`">
              <div class="text-[11px] font-mono text-action-blue mb-1">› {{ toolUse.name }}()</div>
              <pre
                class="text-code-xs rounded-lg text-foreground/85 whitespace-pre-wrap p-3 border border-code-border bg-code-bg"
                >{{ JSON.stringify(toolUse.input, null, 2) }}</pre>
            </div>
          </div>
        </div>

        <!-- Message Body -->
        <div
          v-if="message.role === 'user'"
          class="w-full font-sans text-[15px] leading-relaxed text-foreground/90 whitespace-pre-wrap break-words"
        >
          <template v-if="typeof message.content === 'string'">
            {{ message.content }}
          </template>
          <template v-else-if="Array.isArray(message.content)">
            <div
              v-for="(part, idx) in message.content.filter((p) => p.type === 'text')"
              :key="'text-' + idx"
            >
              {{ part.text }}
            </div>

            <div
              v-if="message.content.some((p) => p.type === 'image_url')"
              class="grid grid-cols-2 sm:grid-cols-3 gap-2 mt-4"
            >
              <button
                v-for="(part, idx) in message.content.filter((p) => p.type === 'image_url')"
                :key="'img-' + idx"
                type="button"
                class="focus-visible-ring relative overflow-hidden rounded-md border border-border/50 bg-muted/15 aspect-video flex items-center justify-center cursor-zoom-in"
                :aria-label="t('chat.openImage', { n: idx + 1 })"
                @click="openImageModal(part.image_url.url)"
              >
                <img
                  :src="part.image_url.url"
                  :alt="t('chat.uploadedImageAlt', { n: idx + 1 })"
                  class="w-full h-full object-cover hover:opacity-90 transition-opacity"
                  loading="lazy"
                />
              </button>
            </div>

            <div
              v-if="message.content.some((p) => p.type === 'file')"
              class="flex flex-col gap-2 mt-4"
            >
              <div
                v-for="(part, idx) in message.content.filter((p) => p.type === 'file')"
                :key="'file-' + idx"
                class="flex items-center gap-3 rounded-md border border-border/50 bg-muted/15 p-2 max-w-sm"
              >
                <FileText class="w-5 h-5 text-muted-foreground shrink-0" />
                <div class="min-w-0">
                  <p class="text-[13px] font-medium truncate font-sans">{{ part.file.filename }}</p>
                </div>
              </div>
            </div>
          </template>
        </div>

        <!-- Failed generation: persistent error panel with an always-visible
             retry — hover-only actions vanish exactly when they are needed. -->
        <div
          v-else-if="message.failed"
          class="w-full rounded-lg border border-status-error/30 bg-status-error/5 p-3.5 flex flex-wrap items-start gap-3"
          role="alert"
          data-test="chat-error-card"
        >
          <AlertTriangle class="w-4 h-4 text-status-error shrink-0 mt-0.5" />
          <div class="flex-1 min-w-[200px] space-y-1.5">
            <div class="flex flex-wrap items-center gap-2">
              <p class="text-sm font-medium text-status-error">
                {{ t("chat.generationFailed") }}
              </p>
              <StatusBadge
                v-if="message.errorInfo?.httpStatus"
                variant="status"
                status="error"
                mono
              >
                HTTP {{ message.errorInfo.httpStatus }}
              </StatusBadge>
            </div>
            <p class="text-xs text-foreground/90 break-words leading-relaxed whitespace-pre-wrap">
              {{ failureDetail }}
            </p>
            <div
              v-if="message.errorInfo?.requestId || message.run?.requestId"
              class="flex flex-wrap items-center gap-x-3 gap-y-1 pt-0.5 font-mono text-xs text-muted-foreground"
            >
              <span class="truncate">
                {{ t("chat.requestIdLabel") }}:
                {{ message.errorInfo?.requestId || message.run?.requestId }}
              </span>
              <button
                v-if="message.errorInfo?.requestId || message.run?.requestId"
                type="button"
                class="font-sans text-primary-ink hover:underline underline-offset-2 cursor-pointer"
                @click="emit('view-log', (message.errorInfo?.requestId || message.run?.requestId)!)"
              >
                {{ t("chat.viewInLogs") }}
              </button>
            </div>
          </div>
          <button
            type="button"
            @click="emit('retry', message)"
            class="touch-target shrink-0 flex items-center gap-1.5 h-8 px-3 rounded-md border border-status-error/40 text-status-error text-xs font-medium hover:bg-status-error/10 transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
            :aria-label="t('chat.retry')"
          >
            <RotateCcw class="w-3.5 h-3.5" />
            {{ t("chat.retry") }}
          </button>
        </div>

        <!-- eslint-disable vue/no-v-html -->
        <div
          v-else
          class="prose prose-sm dark:prose-invert max-w-none break-words font-sans prose-p:leading-[1.7] prose-p:text-[15px] prose-p:text-foreground/90 prose-headings:font-display prose-headings:font-semibold prose-headings:tracking-tight prose-h2:text-lg prose-h2:mt-5 prose-h2:mb-2 prose-h3:text-base prose-h3:mt-4 prose-h3:mb-1.5 prose-h4:text-sm prose-h4:mt-3 prose-h4:mb-1 prose-h5:text-sm prose-h6:text-sm prose-a:text-primary-ink prose-a:underline prose-a:decoration-primary/40 prose-a:underline-offset-2 hover:prose-a:decoration-primary prose-table:my-0 prose-code:before:content-none prose-code:after:content-none prose-code:bg-muted/50 prose-code:px-1.5 prose-code:py-0.5 prose-code:font-mono prose-code:text-[13px] prose-code:text-foreground prose-pre:bg-muted/10 prose-pre:border prose-pre:border-border/40 prose-pre:rounded-none prose-pre:p-4"
          v-html="renderedContent"
          @click="handleContentClick"
        ></div>

        <div v-if="message.stopped && !message.failed">
          <StatusBadge variant="status" status="warning" class="gap-1.5">
            <Square class="size-2.5 fill-current" aria-hidden="true" />
            {{ t("chat.responseStopped") }}
          </StatusBadge>
        </div>

        <!-- Generated Images (for assistant messages with image generation) -->
        <div
          v-if="message.role === 'assistant' && hasImageParts"
          class="grid grid-cols-2 sm:grid-cols-3 gap-2 mt-4"
        >
          <button
            v-for="(part, idx) in imageParts"
            :key="'img-' + idx"
            type="button"
            class="focus-visible-ring relative overflow-hidden rounded-md border border-border/50 bg-muted/15 aspect-video flex items-center justify-center cursor-zoom-in"
            :aria-label="t('chat.openImage', { n: idx + 1 })"
            @click="openImageModal(part.image_url.url)"
          >
            <img
              :src="part.image_url.url"
              :alt="t('chat.generatedImageAlt', { n: idx + 1 })"
              class="w-full h-full object-cover hover:opacity-90 transition-opacity"
              loading="lazy"
            />
          </button>
        </div>

        <!-- Generated Audio Player -->
        <div
          v-if="message.audioUrl && message.explicitAudio"
          class="mt-4 pt-4 border-t border-border/40"
        >
          <div
            class="text-[11px] uppercase tracking-wider font-semibold text-muted-foreground mb-2"
          >
            {{ t("chat.generatedAudio") }}
          </div>
          <audio
            controls
            :src="message.audioUrl"
            class="w-full h-8 max-w-md grayscale"
            preload="metadata"
          ></audio>
        </div>

        <!-- Run telemetry: served provider, fallbacks, timing, tokens, cost -->
        <div
          v-if="message.role === 'assistant' && message.run"
          class="flex flex-wrap items-center gap-x-3 gap-y-1.5 pt-1 font-mono text-xs text-muted-foreground"
          data-test="run-telemetry"
        >
          <span v-if="message.run.httpStatus" class="tabular-nums">
            HTTP {{ message.run.httpStatus }}
          </span>
          <span
            v-if="message.run.stream === false"
            class="rounded border border-border/60 bg-muted/30 px-1.5 py-0.5 font-sans text-xs text-foreground/80"
          >
            {{ t("chat.nonStreamBadge") }}
          </span>
          <span v-if="message.run.provider" class="font-medium text-foreground/85">
            {{ message.run.provider }}
          </span>
          <span
            v-if="message.run.fallbackCount"
            class="inline-flex items-center rounded border border-corridor-magenta/30 bg-corridor-magenta/12 px-1.5 py-0.5 text-xs font-medium text-corridor-magenta"
          >
            {{ t("chat.fallbackBadge", { count: message.run.fallbackCount }) }}
          </span>
          <span v-if="message.run.ttftMs !== undefined" class="tabular-nums">
            {{ t("chat.ttftLabel") }} {{ formatDuration(message.run.ttftMs) }}
          </span>
          <span v-if="message.run.latencyMs !== undefined" class="tabular-nums">
            {{ t("chat.totalLatencyLabel") }} {{ formatDuration(message.run.latencyMs) }}
          </span>
          <span v-if="hasTokenUsage" class="tabular-nums" :title="t('chat.tokenUsageHint')">
            ↑{{ formatTokens(message.run.promptTokens) }} ↓{{
              formatTokens(message.run.completionTokens)
            }}
            tok
          </span>
          <span v-if="message.run.costUsd !== undefined" class="tabular-nums">
            {{ formatCost(message.run.costUsd) }}
          </span>
          <button
            type="button"
            class="ml-auto inline-flex min-h-6 items-center gap-1 font-sans text-xs text-muted-foreground hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50 rounded px-1.5 py-0.5 transition-colors cursor-pointer"
            :aria-label="t('chat.inspectRun')"
            @click="emit('inspect', message)"
          >
            <PanelRightOpen class="size-3.5" aria-hidden="true" />
            {{ t("chat.inspectRun") }}
          </button>
        </div>
      </div>
    </div>
    <!-- Image Lightbox Modal -->
    <Dialog :open="previewImageUrl !== null" @update:open="(open) => !open && closeImageModal()">
      <DialogContent variant="media" :show-close-button="false" @click="closeImageModal">
        <DialogTitle class="sr-only">{{ t("chat.imagePreviewAlt") }}</DialogTitle>
        <DialogDescription class="sr-only">{{ t("chat.imagePreviewAlt") }}</DialogDescription>
        <button
          type="button"
          class="focus-visible-ring absolute top-6 right-6 rounded-md p-2 text-muted-foreground transition-colors hover:text-foreground cursor-pointer"
          :aria-label="t('common.close')"
          @click.stop="closeImageModal"
        >
          <X class="w-6 h-6" aria-hidden="true" />
        </button>
        <img
          v-if="previewImageUrl"
          :src="previewImageUrl"
          :alt="t('chat.imagePreviewAlt')"
          class="max-w-full max-h-[90vh] object-contain shadow-lg animate-in zoom-in-95 duration-200"
          @click.stop
        />
      </DialogContent>
    </Dialog>
  </div>
</template>

<style scoped>
/* Use system default text selection highlight - no custom background */

:deep(.code-block-wrapper pre) {
  margin: 0 !important;
  background: transparent !important;
  padding: 1rem !important;
  border-radius: 0 !important;
  color: var(--color-foreground) !important;
}

:deep(.code-block-wrapper code) {
  background: transparent !important;
  padding: 0 !important;
  border-radius: 0 !important;
  color: inherit !important;
}

/* On touch devices, keep action bar always visible since hover doesn't work */
@media (hover: none) {
  .action-bar {
    opacity: 1 !important;
    pointer-events: auto !important;
  }
}

/* Markdown-rendered images: style and make them clickable for lightbox */
:deep(img) {
  max-width: 100%;
  max-height: 512px;
  object-fit: contain;
  border-radius: 0.5rem;
  border: 1px solid hsl(var(--border));
  cursor: zoom-in;
  transition: opacity 0.2s ease;
}

:deep(img:hover) {
  opacity: 0.9;
}

/* Markdown images are wrapped in a button for keyboard access, so the wrapper
   must not paint button chrome. */
:deep(.zoomable-image) {
  display: inline-block;
  padding: 0;
  border: 0;
  background: none;
  cursor: zoom-in;
}
</style>
