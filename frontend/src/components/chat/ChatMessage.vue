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
  ExternalLink,
  Globe,
  Link2,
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

import type { ChatMessage, ToolCall, WebSearchCall, WebSearchSource } from "@/types/schemas";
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

// Entire process timeline starts collapsed so multi-hop turns stay compact;
// users expand on demand to inspect the continuous step-by-step rail.
const isProcessExpanded = ref(false);

// Per-step expansion state keyed by timeline item key so multiple reasoning,
// search, and tool steps expand and collapse independently.
const stepExpandedOverrides = ref<Record<string, boolean>>({});
const expandedSearchAllResults = ref<Record<string, boolean>>({});
const showAllSources = ref(false);

const INITIAL_RESULTS_PER_SEARCH = 6;
const INITIAL_SUMMARY_SOURCES = 6;

type TimelineItem =
  | { kind: "reasoning"; key: string; text: string; isLastPart: boolean }
  | { kind: "text"; key: string; text: string; isCommentary: boolean }
  | { kind: "web_search"; key: string; call: WebSearchCall }
  | { kind: "tool_call"; key: string; call: ToolCall; index: number }
  | {
      kind: "tool_use";
      key: string;
      toolUse: { type: "tool_use"; id: string; name: string; input: Record<string, unknown> };
    };

const activeWebSearchCalls = computed(() =>
  (props.message.web_search_calls || []).filter((c): c is WebSearchCall => c != null)
);

const findWebSearchCall = (callId: string): WebSearchCall | undefined =>
  activeWebSearchCalls.value.find((c) => c.id === callId);

const safeExternalUrl = (raw: string | undefined): string | null => {
  if (!raw) return null;
  const trimmed = raw.trim();
  try {
    const parsed = new URL(trimmed);
    return parsed.protocol === "https:" || parsed.protocol === "http:" ? parsed.href : null;
  } catch {
    return null;
  }
};

const getHostname = (url: string): string => {
  try {
    return new URL(url).hostname.replace(/^www\./i, "");
  } catch {
    return url;
  }
};

const extractSearchError = (call: WebSearchCall): { code?: string; message: string } | null => {
  if (call.status !== "failed") return null;
  const fallback =
    call.kind === "fetch" ? t("chat.fetchErrorFallback") : t("chat.searchErrorFallback");
  const result = call.result;
  if (result && typeof result === "object" && !Array.isArray(result)) {
    const rec = result as Record<string, unknown>;
    const code = typeof rec.error_code === "string" && rec.error_code ? rec.error_code : undefined;
    const message =
      typeof rec.error_message === "string" && rec.error_message
        ? rec.error_message
        : code || fallback;
    return { code, message };
  }
  if (typeof result === "string" && result.trim()) {
    try {
      const parsed = JSON.parse(result) as Record<string, unknown>;
      const code = typeof parsed.error_code === "string" ? parsed.error_code : undefined;
      const message =
        typeof parsed.error_message === "string" && parsed.error_message
          ? parsed.error_message
          : code || fallback;
      return { code, message };
    } catch {
      return { message: result.trim().slice(0, 300) };
    }
  }
  return { message: fallback };
};

interface NormalizedSearchSource {
  url: string;
  title: string;
  host: string;
}

const normalizeSources = (sources: WebSearchSource[] | undefined): NormalizedSearchSource[] => {
  if (!Array.isArray(sources) || sources.length === 0) return [];
  const seen = new Set<string>();
  const out: NormalizedSearchSource[] = [];
  for (const s of sources) {
    const href = safeExternalUrl(s?.url);
    if (!href || seen.has(href)) continue;
    seen.add(href);
    const host = getHostname(href);
    out.push({ url: href, title: s.title?.trim() || host, host });
  }
  return out;
};

const searchSourcesFor = (call: WebSearchCall): NormalizedSearchSource[] =>
  normalizeSources(call.sources);

const visibleSearchSources = (key: string, call: WebSearchCall): NormalizedSearchSource[] => {
  const all = searchSourcesFor(call);
  if (expandedSearchAllResults.value[key]) return all;
  return all.slice(0, INITIAL_RESULTS_PER_SEARCH);
};

const allUniqueSources = computed<NormalizedSearchSource[]>(() => {
  const seen = new Set<string>();
  const out: NormalizedSearchSource[] = [];
  for (const call of activeWebSearchCalls.value) {
    if (call.status === "failed") continue;
    for (const s of searchSourcesFor(call)) {
      if (seen.has(s.url)) continue;
      seen.add(s.url);
      out.push(s);
    }
  }
  return out;
});

const visibleSummarySources = computed(() =>
  showAllSources.value
    ? allUniqueSources.value
    : allUniqueSources.value.slice(0, INITIAL_SUMMARY_SOURCES)
);

/**
 * Chronological sequence for rendering the assistant turn. Uses `message.parts`
 * when captured during streaming/parsing, and falls back to legacy flat fields
 * for transcripts persisted before `parts` existed.
 */
const timelineItems = computed<TimelineItem[]>(() => {
  if (props.message.role !== "assistant") return [];

  const rawParts = props.message.parts;
  if (Array.isArray(rawParts) && rawParts.length > 0) {
    const items: TimelineItem[] = [];
    const lastNonEmptyTextIndex = rawParts.reduce(
      (last, part, idx) => (part.type === "text" && part.text.trim() ? idx : last),
      -1
    );
    const seenToolIndices = new Set<number>();
    const seenSearchIds = new Set<string>();

    for (let i = 0; i < rawParts.length; i++) {
      const part = rawParts[i];
      if (!part) continue;
      if (part.type === "reasoning" && part.text.trim()) {
        items.push({
          kind: "reasoning",
          key: `reasoning-${i}`,
          text: part.text,
          isLastPart: i === rawParts.length - 1,
        });
      } else if (part.type === "text" && part.text.trim()) {
        const hasLaterStep = rawParts.slice(i + 1).some((p) => {
          if (p.type === "reasoning") return p.text.trim().length > 0;
          return p.type === "web_search" || p.type === "tool_call";
        });
        items.push({
          kind: "text",
          key: `text-${i}`,
          text: part.text,
          isCommentary: hasLaterStep || i < lastNonEmptyTextIndex,
        });
      } else if (part.type === "web_search") {
        const call = findWebSearchCall(part.callId);
        if (call && !seenSearchIds.has(call.id)) {
          seenSearchIds.add(call.id);
          items.push({ kind: "web_search", key: `search-${call.id}`, call });
        }
      } else if (part.type === "tool_call") {
        const call = props.message.tool_calls?.[part.index];
        if (call && !seenToolIndices.has(part.index)) {
          seenToolIndices.add(part.index);
          items.push({
            kind: "tool_call",
            key: `tool-${call.id || part.index}`,
            call,
            index: part.index,
          });
        }
      }
    }

    // Append any tool_use content blocks (Anthropic legacy content arrays).
    for (const toolUse of toolUseCalls.value) {
      items.push({
        kind: "tool_use",
        key: `tooluse-${toolUse.id}`,
        toolUse,
      });
    }
    return items;
  }

  // Legacy fallback for transcripts persisted without `parts`.
  const items: TimelineItem[] = [];
  if (hasReasoningContent.value) {
    const hasTextAfter = extractText(props.message.content).trim().length > 0;
    items.push({
      kind: "reasoning",
      key: "reasoning-legacy",
      text: props.message.reasoning_content || "",
      isLastPart: !hasTextAfter && !hasToolCalls.value && activeWebSearchCalls.value.length === 0,
    });
  }
  activeToolCalls.value.forEach((call, idx) => {
    items.push({
      kind: "tool_call",
      key: `tool-${call.id || idx}`,
      call,
      index: idx,
    });
  });
  activeWebSearchCalls.value.forEach((call, idx) => {
    items.push({
      kind: "web_search",
      key: `search-${call.id || idx}`,
      call,
    });
  });
  toolUseCalls.value.forEach((toolUse, idx) => {
    items.push({
      kind: "tool_use",
      key: `tooluse-${toolUse.id || idx}`,
      toolUse,
    });
  });
  const text = extractText(props.message.content);
  if (text.trim()) {
    items.push({ kind: "text", key: "text-legacy", text, isCommentary: false });
  }
  return items;
});

// Separate the trailing final answer from the process timeline so the final
// answer sits cleanly at full reading measure below the rail.
const splitTimeline = computed(() => {
  const items = timelineItems.value;
  const last = items[items.length - 1];
  if (last && last.kind === "text" && !last.isCommentary) {
    return {
      processItems: items.slice(0, -1),
      finalTextItem: last,
    };
  }
  return {
    processItems: items,
    finalTextItem: null,
  };
});

const isStepExpanded = (key: string, defaultExpanded = false): boolean => {
  if (key in stepExpandedOverrides.value) return stepExpandedOverrides.value[key]!;
  return defaultExpanded;
};

const toggleStep = (key: string, defaultExpanded = false) => {
  stepExpandedOverrides.value[key] = !isStepExpanded(key, defaultExpanded);
};

const isReasoningStepActive = (item: { isLastPart: boolean }): boolean =>
  props.isStreaming && item.isLastPart;

const isFetchCall = (call: WebSearchCall): boolean => call.kind === "fetch";

const isSearchInProgress = (call: WebSearchCall): boolean =>
  call.status === "in_progress" && props.isStreaming;

const searchStatusLabel = (call: WebSearchCall): string => {
  if (call.status === "in_progress") {
    if (!props.isStreaming) return t("chat.searchInterrupted");
    return isFetchCall(call) ? t("chat.fetchingPage") : t("chat.searching");
  }
  if (call.status === "failed") {
    return isFetchCall(call) ? t("chat.fetchFailed") : t("chat.searchFailed");
  }
  if (isFetchCall(call)) return t("chat.completed");
  const count = searchSourcesFor(call).length;
  if (count > 0) return t("chat.searchResultCount", { count });
  return t("chat.completed");
};

const processStats = computed(() => {
  let reasoning = 0;
  let searches = 0;
  let fetches = 0;
  let toolCalls = 0;
  let failed = 0;
  let latestQuery = "";
  let latestKind: "reasoning" | "search" | "fetch" | "tool" | "text" | null = null;

  for (const item of splitTimeline.value.processItems) {
    if (item.kind === "reasoning") {
      reasoning += 1;
      latestKind = "reasoning";
    } else if (item.kind === "web_search") {
      if (isFetchCall(item.call)) {
        fetches += 1;
        latestKind = "fetch";
      } else {
        searches += 1;
        latestKind = "search";
      }
      if (item.call.status === "failed") failed += 1;
      if (item.call.query) latestQuery = item.call.query;
    } else if (item.kind === "tool_call" || item.kind === "tool_use") {
      toolCalls += 1;
      latestKind = "tool";
    } else if (item.kind === "text") {
      latestKind = "text";
    }
  }

  return {
    reasoning,
    searches,
    fetches,
    toolCalls,
    failed,
    sources: allUniqueSources.value.length,
    latestQuery,
    latestKind,
  };
});

const isProcessRunning = computed(
  () =>
    props.isStreaming &&
    !splitTimeline.value.finalTextItem &&
    splitTimeline.value.processItems.length > 0
);

const processSummaryDetail = computed(() => {
  const s = processStats.value;
  const parts: string[] = [];
  if (s.reasoning > 0) parts.push(t("chat.processReasoningCount", { count: s.reasoning }));
  if (s.searches > 0) parts.push(t("chat.processSearchCount", { count: s.searches }));
  if (s.fetches > 0) parts.push(t("chat.processFetchCount", { count: s.fetches }));
  if (s.toolCalls > 0) parts.push(t("chat.processToolCount", { count: s.toolCalls }));
  if (s.sources > 0) parts.push(t("chat.processSourceCount", { count: s.sources }));
  return parts.join(" · ");
});

/** Prefer structured error detail; fall back to legacy transcripts' text marker. */
const failureDetail = computed(
  () =>
    props.message.errorInfo?.message ||
    extractText(props.message.content)
      .replace(/\*\*Error:\*\*\s*/g, "")
      .trim() ||
    t("chat.unknownError")
);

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
  const source = splitTimeline.value.finalTextItem?.text ?? extractText(props.message.content);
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
  renderedSource = splitTimeline.value.finalTextItem?.text ?? extractText(props.message.content);
  frozenHtml = "";
  frozenLength = 0;
  renderedContent.value = markdownToHtml(renderedSource);
};

const renderSegmentMarkdown = (text: string): string => {
  if (splitTimeline.value.finalTextItem?.text === text) {
    return renderedContent.value;
  }
  return markdownToHtml(text);
};

watch(
  () => splitTimeline.value.finalTextItem?.text ?? "",
  () => renderIncremental(),
  { immediate: true }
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

const isWaitingFirstByte = computed(
  () =>
    props.isStreaming &&
    !getMessageText(props.message) &&
    !hasReasoningContent.value &&
    !hasToolCalls.value &&
    activeWebSearchCalls.value.length === 0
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
    class="flex flex-col gap-3 group py-6 border-b border-border/20 last:border-0 relative outline-none"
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

        <!-- User Message Body -->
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

        <!-- Assistant: Default-collapsed process summary wrapping the ordered
             continuous timeline (reasoning, commentary, web searches/fetches, tool calls). -->
        <template v-else>
          <div v-if="splitTimeline.processItems.length > 0" class="flex flex-col gap-2">
            <button
              type="button"
              data-test="process-summary-toggle"
              :aria-expanded="isProcessExpanded"
              class="inline-flex w-full min-w-0 items-center gap-2 rounded-md py-1 text-left text-[13px] text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50 cursor-pointer"
              @click="isProcessExpanded = !isProcessExpanded"
            >
              <Loader2
                v-if="isProcessRunning"
                class="size-3.5 shrink-0 animate-spin text-primary"
                aria-hidden="true"
              />
              <AlertTriangle
                v-else-if="processStats.failed > 0"
                class="size-3.5 shrink-0 text-status-error"
                aria-hidden="true"
              />
              <Globe
                v-else-if="processStats.searches > 0"
                class="size-3.5 shrink-0 text-action-blue"
                aria-hidden="true"
              />
              <Link2
                v-else-if="processStats.fetches > 0"
                class="size-3.5 shrink-0 text-action-teal"
                aria-hidden="true"
              />
              <Brain
                v-else-if="processStats.reasoning > 0"
                class="size-3.5 shrink-0 text-action-violet"
                aria-hidden="true"
              />
              <Wrench v-else class="size-3.5 shrink-0 text-action-blue" aria-hidden="true" />

              <span class="shrink-0 font-medium text-foreground/85">
                {{ isProcessRunning ? t("chat.processRunning") : t("chat.processDone") }}
              </span>
              <span
                v-if="processSummaryDetail"
                class="min-w-0 truncate font-mono text-xs tabular-nums text-muted-foreground"
              >
                {{ processSummaryDetail }}
              </span>
              <span
                v-if="isProcessRunning && processStats.latestQuery"
                class="hidden min-w-0 truncate text-xs text-muted-foreground/80 sm:inline"
              >
                — {{ processStats.latestQuery }}
              </span>
              <span
                v-if="processStats.failed > 0"
                class="shrink-0 rounded-full border border-status-error/30 bg-status-error/12 px-1.5 py-0.5 font-mono text-[11px] font-medium text-status-error"
              >
                {{ t("chat.processFailedCount", { count: processStats.failed }) }}
              </span>
              <ChevronDown
                class="ml-auto size-3.5 shrink-0 text-muted-foreground/70 transition-transform"
                :class="{ 'rotate-180': isProcessExpanded }"
                aria-hidden="true"
              />
            </button>

            <div
              v-if="isProcessExpanded"
              class="relative flex flex-col gap-2.5 pl-6 pt-0.5"
              data-test="process-timeline"
            >
              <!-- Continuous vertical hairline rail linking consecutive steps -->
              <span
                v-if="splitTimeline.processItems.length > 1"
                class="pointer-events-none absolute left-[7px] top-3 bottom-3 w-px bg-border/60"
                aria-hidden="true"
              />

              <template v-for="item in splitTimeline.processItems" :key="item.key">
                <!-- Reasoning step -->
                <div v-if="item.kind === 'reasoning'" class="relative min-w-0">
                  <span
                    class="absolute -left-6 top-1 flex size-4 items-center justify-center rounded-full bg-background"
                    aria-hidden="true"
                  >
                    <Brain
                      class="size-3.5 text-action-violet"
                      :class="{ 'animate-pulse': isReasoningStepActive(item) }"
                    />
                  </span>
                  <button
                    type="button"
                    :aria-expanded="isStepExpanded(item.key, isReasoningStepActive(item))"
                    class="flex w-full min-w-0 items-center gap-2 rounded-md py-0.5 text-left text-[13px] text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50 cursor-pointer"
                    @click="toggleStep(item.key, isReasoningStepActive(item))"
                  >
                    <span class="font-medium text-foreground/85 shrink-0">
                      {{
                        isReasoningStepActive(item)
                          ? t("chat.reasoningInProgress")
                          : t("chat.reasoningTrace")
                      }}
                    </span>
                    <span class="font-mono text-xs tabular-nums text-muted-foreground/80 shrink-0">
                      ({{ t("chat.charCount", { count: item.text.length }) }})
                    </span>
                    <ChevronDown
                      class="ml-auto size-3.5 shrink-0 text-muted-foreground/70 transition-transform"
                      :class="{
                        'rotate-180': isStepExpanded(item.key, isReasoningStepActive(item)),
                      }"
                      aria-hidden="true"
                    />
                  </button>
                  <div
                    v-if="isStepExpanded(item.key, isReasoningStepActive(item))"
                    class="mt-1.5 max-h-96 overflow-y-auto whitespace-pre-wrap break-words rounded-md bg-muted/20 px-3 py-2.5 text-[13px] leading-relaxed text-muted-foreground"
                  >
                    {{ item.text }}
                  </div>
                </div>

                <!-- Intermediate commentary text emitted between tool/search steps -->
                <div v-else-if="item.kind === 'text'" class="relative min-w-0">
                  <span
                    class="absolute -left-6 top-1.5 flex size-4 items-center justify-center bg-background"
                    aria-hidden="true"
                  >
                    <span class="size-1.5 rounded-full bg-muted-foreground/60" />
                  </span>
                  <!-- eslint-disable vue/no-v-html -->
                  <div
                    class="prose prose-sm dark:prose-invert max-w-none break-words font-sans prose-p:my-0 prose-p:text-[14px] prose-p:leading-relaxed prose-p:text-foreground/80 prose-a:text-primary-ink"
                    v-html="renderSegmentMarkdown(item.text)"
                    @click="handleContentClick"
                  ></div>
                </div>

                <!-- Web Search step -->
                <div
                  v-else-if="item.kind === 'web_search'"
                  class="relative min-w-0"
                  data-test="web-search-step"
                >
                  <span
                    class="absolute -left-6 top-1 flex size-4 items-center justify-center rounded-full bg-background"
                    aria-hidden="true"
                  >
                    <Loader2
                      v-if="isSearchInProgress(item.call)"
                      class="size-3.5 animate-spin text-primary"
                    />
                    <AlertTriangle
                      v-else-if="item.call.status === 'failed'"
                      class="size-3.5 text-status-error"
                    />
                    <Link2 v-else-if="isFetchCall(item.call)" class="size-3.5 text-action-teal" />
                    <Globe v-else class="size-3.5 text-action-blue" />
                  </span>
                  <button
                    type="button"
                    :aria-expanded="isStepExpanded(item.key, item.call.status === 'failed')"
                    class="flex w-full min-w-0 items-center gap-2 rounded-md py-0.5 text-left text-[13px] text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50 cursor-pointer"
                    @click="toggleStep(item.key, item.call.status === 'failed')"
                  >
                    <span class="font-medium text-foreground/85 shrink-0">
                      {{ isFetchCall(item.call) ? t("chat.webFetch") : t("chat.webSearch") }}
                    </span>
                    <span
                      v-if="item.call.query"
                      class="min-w-0 flex-1 truncate text-xs text-muted-foreground"
                      :title="item.call.query"
                    >
                      {{ item.call.query }}
                    </span>
                    <span
                      class="ml-auto shrink-0 font-mono text-xs tabular-nums"
                      :class="{
                        'text-action-amber animate-pulse': isSearchInProgress(item.call),
                        'text-status-error': item.call.status === 'failed',
                        'text-status-success':
                          item.call.status === 'completed' &&
                          searchSourcesFor(item.call).length > 0,
                        'text-muted-foreground/80':
                          item.call.status === 'completed' &&
                          searchSourcesFor(item.call).length === 0,
                      }"
                    >
                      {{ searchStatusLabel(item.call) }}
                    </span>
                    <ChevronDown
                      class="size-3.5 shrink-0 text-muted-foreground/70 transition-transform"
                      :class="{
                        'rotate-180': isStepExpanded(item.key, item.call.status === 'failed'),
                      }"
                      aria-hidden="true"
                    />
                  </button>

                  <div
                    v-if="isStepExpanded(item.key, item.call.status === 'failed')"
                    class="mt-1.5 space-y-2 rounded-md bg-muted/20 px-3 py-2.5 text-xs"
                  >
                    <p
                      v-if="item.call.query"
                      class="font-mono text-xs text-foreground/80 break-words"
                    >
                      “{{ item.call.query }}”
                    </p>

                    <!-- Failed search detail -->
                    <div
                      v-if="extractSearchError(item.call)"
                      class="flex items-start gap-2 rounded-md border border-status-error/25 bg-status-error/8 px-2.5 py-2 text-status-error"
                      data-test="web-search-error"
                    >
                      <AlertTriangle class="mt-0.5 size-3.5 shrink-0" aria-hidden="true" />
                      <div class="min-w-0 space-y-0.5">
                        <span
                          v-if="extractSearchError(item.call)?.code"
                          class="block font-mono text-[11px] font-medium"
                        >
                          {{ extractSearchError(item.call)?.code }}
                        </span>
                        <p class="break-words text-foreground/90">
                          {{ extractSearchError(item.call)?.message }}
                        </p>
                      </div>
                    </div>

                    <!-- Returned search result sources -->
                    <template v-else-if="searchSourcesFor(item.call).length > 0">
                      <ol class="space-y-1.5" data-test="web-search-results">
                        <li
                          v-for="(source, sIdx) in visibleSearchSources(item.key, item.call)"
                          :key="source.url"
                          class="min-w-0"
                        >
                          <a
                            :href="source.url"
                            target="_blank"
                            rel="noopener noreferrer"
                            class="group/src flex items-start gap-2 rounded px-1.5 py-1 transition-colors hover:bg-muted/50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50"
                            :aria-label="t('chat.openSource', { title: source.title })"
                          >
                            <span
                              class="mt-0.5 w-4 shrink-0 font-mono text-[11px] tabular-nums text-muted-foreground/70"
                            >
                              {{ sIdx + 1 }}
                            </span>
                            <span class="min-w-0 flex-1">
                              <span
                                class="block truncate text-xs font-medium text-foreground/90 group-hover/src:text-primary-ink"
                              >
                                {{ source.title }}
                              </span>
                              <span
                                class="block truncate font-mono text-[11px] text-muted-foreground"
                              >
                                {{ source.host }}
                              </span>
                            </span>
                            <ExternalLink
                              class="mt-1 size-3 shrink-0 text-muted-foreground/60 group-hover/src:text-primary-ink"
                              aria-hidden="true"
                            />
                          </a>
                        </li>
                      </ol>
                      <button
                        v-if="searchSourcesFor(item.call).length > INITIAL_RESULTS_PER_SEARCH"
                        type="button"
                        class="rounded px-1.5 py-0.5 text-xs font-medium text-primary-ink hover:underline underline-offset-2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50 cursor-pointer"
                        @click="
                          expandedSearchAllResults[item.key] = !expandedSearchAllResults[item.key]
                        "
                      >
                        {{
                          expandedSearchAllResults[item.key]
                            ? t("chat.showLessSources")
                            : t("chat.showAllResults", {
                                count: searchSourcesFor(item.call).length,
                              })
                        }}
                      </button>
                    </template>

                    <p
                      v-else-if="!isSearchInProgress(item.call)"
                      class="text-xs text-muted-foreground"
                    >
                      {{ t("chat.searchNoSources") }}
                    </p>
                  </div>
                </div>

                <!-- Function tool call step -->
                <div v-else-if="item.kind === 'tool_call'" class="relative min-w-0">
                  <span
                    class="absolute -left-6 top-1 flex size-4 items-center justify-center rounded-full bg-background"
                    aria-hidden="true"
                  >
                    <Wrench class="size-3.5 text-action-blue" />
                  </span>
                  <button
                    type="button"
                    :aria-expanded="isStepExpanded(item.key, false)"
                    class="flex w-full min-w-0 items-center gap-2 rounded-md py-0.5 text-left text-[13px] text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50 cursor-pointer"
                    @click="toggleStep(item.key, false)"
                  >
                    <span class="font-medium text-foreground/85 shrink-0">
                      {{ t("chat.toolCalls") }}
                    </span>
                    <span class="min-w-0 truncate font-mono text-xs text-action-blue">
                      {{ item.call.function.name }}()
                    </span>
                    <ChevronDown
                      class="ml-auto size-3.5 shrink-0 text-muted-foreground/70 transition-transform"
                      :class="{ 'rotate-180': isStepExpanded(item.key, false) }"
                      aria-hidden="true"
                    />
                  </button>
                  <pre
                    v-if="isStepExpanded(item.key, false)"
                    class="mt-1.5 overflow-x-auto whitespace-pre-wrap rounded-lg border border-code-border bg-code-bg p-3 text-code-xs text-foreground/85"
                    >{{ formatToolArguments(item.call.function.arguments) }}</pre>
                </div>

                <!-- Anthropic tool_use block -->
                <div v-else-if="item.kind === 'tool_use'" class="relative min-w-0">
                  <span
                    class="absolute -left-6 top-1 flex size-4 items-center justify-center rounded-full bg-background"
                    aria-hidden="true"
                  >
                    <Wrench class="size-3.5 text-action-violet" />
                  </span>
                  <button
                    type="button"
                    :aria-expanded="isStepExpanded(item.key, false)"
                    class="flex w-full min-w-0 items-center gap-2 rounded-md py-0.5 text-left text-[13px] text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50 cursor-pointer"
                    @click="toggleStep(item.key, false)"
                  >
                    <span class="font-medium text-foreground/85 shrink-0">
                      {{ t("chat.toolUse") }}
                    </span>
                    <span class="min-w-0 truncate font-mono text-xs text-action-violet">
                      {{ item.toolUse.name }}()
                    </span>
                    <ChevronDown
                      class="ml-auto size-3.5 shrink-0 text-muted-foreground/70 transition-transform"
                      :class="{ 'rotate-180': isStepExpanded(item.key, false) }"
                      aria-hidden="true"
                    />
                  </button>
                  <pre
                    v-if="isStepExpanded(item.key, false)"
                    class="mt-1.5 overflow-x-auto whitespace-pre-wrap rounded-lg border border-code-border bg-code-bg p-3 text-code-xs text-foreground/85"
                    >{{ JSON.stringify(item.toolUse.input, null, 2) }}</pre>
                </div>
              </template>
            </div>
          </div>

          <!-- Failed generation: persistent error panel with an always-visible
               retry — hover-only actions vanish exactly when they are needed. -->
          <div
            v-if="message.failed"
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
                  @click="
                    emit('view-log', (message.errorInfo?.requestId || message.run?.requestId)!)
                  "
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

          <!-- Final answer markdown body -->
          <!-- eslint-disable vue/no-v-html -->
          <div
            v-else-if="splitTimeline.finalTextItem"
            class="prose prose-sm dark:prose-invert max-w-none break-words font-sans prose-p:leading-[1.7] prose-p:text-[15px] prose-p:text-foreground/90 prose-headings:font-display prose-headings:font-semibold prose-headings:tracking-tight prose-h2:text-lg prose-h2:mt-5 prose-h2:mb-2 prose-h3:text-base prose-h3:mt-4 prose-h3:mb-1.5 prose-h4:text-sm prose-h4:mt-3 prose-h4:mb-1 prose-h5:text-sm prose-h6:text-sm prose-a:text-primary-ink prose-a:underline prose-a:decoration-primary/40 prose-a:underline-offset-2 hover:prose-a:decoration-primary prose-table:my-0 prose-code:before:content-none prose-code:after:content-none prose-code:bg-muted/50 prose-code:px-1.5 prose-code:py-0.5 prose-code:font-mono prose-code:text-[13px] prose-code:text-foreground prose-pre:bg-muted/10 prose-pre:border prose-pre:border-border/40 prose-pre:rounded-none prose-pre:p-4"
            v-html="renderedContent"
            @click="handleContentClick"
          ></div>

          <!-- Deduplicated sources strip summarizing web search citations -->
          <div
            v-if="allUniqueSources.length > 0 && !message.failed"
            class="flex flex-wrap items-center gap-1.5 pt-1"
            data-test="web-search-sources-strip"
          >
            <span
              class="mr-1 inline-flex items-center gap-1.5 text-xs font-medium text-muted-foreground"
            >
              <Globe class="size-3.5 text-action-blue" aria-hidden="true" />
              {{ t("chat.sourcesLabel") }}
              <span class="font-mono tabular-nums text-muted-foreground/80">
                {{ allUniqueSources.length }}
              </span>
            </span>
            <a
              v-for="source in visibleSummarySources"
              :key="source.url"
              :href="source.url"
              target="_blank"
              rel="noopener noreferrer"
              :title="source.title"
              :aria-label="t('chat.openSource', { title: source.title })"
              class="inline-flex max-w-[230px] items-center gap-1.5 rounded-md border border-border/55 bg-muted/20 px-2 py-1 text-xs text-foreground/85 transition-colors hover:border-border hover:bg-muted/45 hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50"
            >
              <span
                class="max-w-[96px] truncate font-mono text-[11px] text-muted-foreground shrink-0"
              >
                {{ source.host }}
              </span>
              <span class="truncate">{{ source.title }}</span>
              <ExternalLink class="size-3 shrink-0 text-muted-foreground/70" aria-hidden="true" />
            </a>
            <button
              v-if="allUniqueSources.length > INITIAL_SUMMARY_SOURCES"
              type="button"
              class="inline-flex items-center rounded-md px-2 py-1 text-xs font-medium text-primary-ink transition-colors hover:bg-muted/35 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50 cursor-pointer"
              @click="showAllSources = !showAllSources"
            >
              {{
                showAllSources
                  ? t("chat.showLessSources")
                  : t("chat.showMoreSources", {
                      count: allUniqueSources.length - INITIAL_SUMMARY_SOURCES,
                    })
              }}
            </button>
          </div>
        </template>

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
