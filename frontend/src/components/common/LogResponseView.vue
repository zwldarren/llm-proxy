<script setup lang="ts">
/**
 * Response side of the Logs I/O view.
 *
 * Renders the parsed response as an ORDERED output timeline (reasoning,
 * text, tool calls, tool results, images in emission order) — the same
 * clarity as reading the raw stream, but structured and collapsible.
 * Response-level metadata (finish/stop reason, id, model, stream event
 * count) is surfaced as badges. Raw headers/body/stream live behind the
 * Formatted/Raw view-mode toggle (LogViewModeToggle), never mixed into
 * the formatted flow.
 */
import { Brackets, Code, Database, Gauge, Loader2, Scale, Search, Terminal } from "@lucide/vue";
import { computed, nextTick, onMounted, ref, watch } from "vue";
import { useI18n } from "vue-i18n";
import JsonViewer from "@/components/common/JsonViewer.vue";
import LogCollapsibleRow from "@/components/common/LogCollapsibleRow.vue";
import LogExpandControls from "@/components/common/LogExpandControls.vue";
import LogHeadersRow from "@/components/common/LogHeadersRow.vue";
import LogImagePreview from "@/components/common/LogImagePreview.vue";
import LogRawSection from "@/components/common/LogRawSection.vue";
import LogSystemOneCard from "@/components/common/LogSystemOneCard.vue";
import LogTextBlock from "@/components/common/LogTextBlock.vue";
import LogToolCallCard from "@/components/common/LogToolCallCard.vue";
import LogValueChip from "@/components/common/LogValueChip.vue";
import LogViewModeToggle from "@/components/common/LogViewModeToggle.vue";
import { Badge } from "@/components/ui/badge";
import { Input } from "@/components/ui/input";
import type { LogRead } from "@/types/schemas";
import { formatProbability, formatTokens } from "@/utils/format";
import {
  MAX_INLINE_BYTES,
  bodySentinel,
  bodySentinelMessage,
  firstLinePreview,
  formatBytes,
  formatCharCount,
  hasPayload,
  isOversizedPayload,
  parseResultOutput,
} from "@/utils/logFormat";
import {
  cacheCreationTokens,
  cachedPromptTokens,
  cacheReadTokens,
  completionTokens,
  promptTokens,
  totalTokens,
} from "@/utils/logEntryAccessors";
import {
  formatSystemOneAnswerValue,
  isResponsesStreamResponse,
  parseLogResponse,
  type ParsedResponse,
  type ResponseItem,
} from "@/utils/logResponseParser";
import { isStreamResponse } from "@/utils/sse";

const props = defineProps<{
  log: LogRead;
}>();

const { t } = useI18n();

// --- View mode ---------------------------------------------------------------
// Formatted (structured timeline) and Raw (headers + body/stream) are fully
// separate modes; raw never sits below the formatted content.
const viewMode = ref<"formatted" | "raw">("formatted");

// Switching logs always lands back on the formatted view and clears filters.
watch(
  () => props.log.request_id,
  () => {
    viewMode.value = "formatted";
    itemFilter.value = "";
  }
);

// --- Response parsing ---------------------------------------------------------
const parsedResponseBody = computed(() => {
  const body = props.log.response_body;
  if (typeof body === "string") {
    try {
      return JSON.parse(body);
    } catch {
      return null;
    }
  }
  return body;
});

// 10MB max before skipping expensive stream parsing
const STREAM_SIZE_LIMIT = 10_000_000;

const requestType = computed<string>(() => {
  const rt = props.log?.log_metadata?.request_type;
  return typeof rt === "string" ? rt : "chat";
});

// Cheap stream detection across all supported SSE dialects (OpenAI Chat,
// Anthropic, OpenAI Responses). Only inspects leading characters.
const isResponseStream = computed(() => {
  const body = props.log.response_body;
  if (typeof body !== "string") return false;
  if (body.length > STREAM_SIZE_LIMIT) return false;
  return isStreamResponse(body) || isResponsesStreamResponse(body);
});

// Deferred expensive stream parsing — runs after mount to avoid blocking the
// initial render of the details sheet.
const shouldParseStream = ref(false);

onMounted(() => {
  nextTick(() => {
    shouldParseStream.value = true;
  });
});

const EMPTY_PARSED: ParsedResponse = {
  protocol: "unknown",
  content: "",
  reasoning: "",
  toolCalls: [],
  toolResults: [],
  items: [],
  meta: {},
  images: [],
  hasData: false,
};

// Unified, protocol-agnostic parse of the response body. Non-streaming bodies
// are parsed synchronously (cheap). Streaming bodies wait for shouldParseStream
// so the sheet renders first and the parse runs off the critical path.
const parsedResponse = computed<ParsedResponse>(() => {
  if (isResponseStream.value) {
    if (!shouldParseStream.value) return EMPTY_PARSED;
    return parseLogResponse(props.log.response_body, requestType.value);
  }
  const parsed = parsedResponseBody.value;
  if (parsed === null) return EMPTY_PARSED;
  return parseLogResponse(parsed, requestType.value);
});

const isImageResponse = computed(() => parsedResponse.value.protocol === "image");

// Structured bodies without a chat timeline (e.g. `{"error": {...}}` upstream
// error payloads) are still parsed data: render the JSON tree instead of the
// "could not be parsed" notice. Plain-text error pages fall back to text.
const structuredFallbackBody = computed<Record<string, unknown> | unknown[] | null>(() => {
  const body = parsedResponseBody.value;
  if (body !== null && typeof body === "object" && !Array.isArray(body) && "raw" in body) {
    return null;
  }
  return body !== null && typeof body === "object" ? body : null;
});

const fallbackErrorSummary = computed<string | null>(() => {
  const body = parsedResponseBody.value;
  if (!body || typeof body !== "object" || !("error" in body)) return null;
  const err = (body as { error: unknown }).error;
  if (typeof err === "string") return err;
  if (err && typeof err === "object") {
    const msg = (err as { message?: unknown }).message;
    if (typeof msg === "string") return msg;
  }
  return null;
});

const plainTextFallbackBody = computed<string>(() => {
  const raw = props.log.response_body;
  if (typeof raw !== "string") return "";
  return raw.length > MAX_INLINE_BYTES ? `${raw.slice(0, MAX_INLINE_BYTES)}…` : raw;
});

// Backend sentinel on the stored body (disabled / sampled out / truncated /
// not reassembled). Distinct markers so the message explains *why*.
const responseSentinel = computed(() => bodySentinel(props.log?.response_body));
const sentinelMessage = computed(() => bodySentinelMessage(responseSentinel.value, t));

// Match tool calls with their results (by id / tool_use_id) for paired display.
const toolCallsWithResults = computed(() =>
  parsedResponse.value.toolCalls.map((call) => {
    const result = parsedResponse.value.toolResults.find(
      (r) => r.callId === call.id || r.toolUseId === call.id
    );
    return { call, result };
  })
);

function resultFor(callId: string | undefined) {
  if (!callId) return undefined;
  return parsedResponse.value.toolResults.find(
    (r) => r.callId === callId || r.toolUseId === callId
  );
}

// --- Usage --------------------------------------------------------------------
// Value resolution (flat column vs log_metadata fallback) is owned by
// logEntryAccessors so every logs surface renders identical numbers.
const logUsage = computed(() => {
  const prompt = promptTokens(props.log);
  const completion = completionTokens(props.log);
  const total = totalTokens(props.log);

  return {
    prompt_tokens: prompt,
    completion_tokens: completion,
    total_tokens: total,
    cache_read_tokens: cacheReadTokens(props.log),
    cached_prompt_tokens: cachedPromptTokens(props.log),
    cache_creation_tokens: cacheCreationTokens(props.log),
    // "Any recorded" rather than "any positive": a reported zero is a fact the
    // strip should be able to show, while an all-NULL row has no usage at all.
    has_usage: prompt != null || completion != null || total != null,
  };
});

// --- Stats strip (usage + meta as compact tags) ------------------------------
interface StatsTag {
  label: string;
  value: string;
}

// Prompt/completion/cached token totals and the requested model already sit in
// LogDetailsMetrics directly above, so keep this strip focused on response-only
// facts (finish/stop reason, cache read/creation split, resolved snapshot model,
// stream event count, response id) to avoid pushing the reply below the fold.
const statsTags = computed<StatsTag[]>(() => {
  const tags: StatsTag[] = [];
  const usage = logUsage.value;
  const meta = parsedResponse.value.meta;

  if (meta.finishReason) tags.push({ label: t("logs.finishReason"), value: meta.finishReason });
  if (meta.stopReason) tags.push({ label: t("logs.stopReason"), value: meta.stopReason });
  if (meta.stopSequence) tags.push({ label: t("logs.stopSequence"), value: meta.stopSequence });
  if (meta.status && meta.status !== "completed")
    tags.push({ label: t("logs.status"), value: meta.status });
  if (meta.model && meta.model !== props.log.model)
    tags.push({ label: t("logs.model"), value: meta.model });
  if (meta.serviceTier) tags.push({ label: t("logs.serviceTier"), value: meta.serviceTier });
  if (meta.eventCount) tags.push({ label: t("logs.streamEvents"), value: String(meta.eventCount) });

  if (usage.has_usage) {
    if ((usage.cache_read_tokens ?? 0) > 0)
      tags.push({ label: t("logs.cacheReadTokens"), value: formatTokens(usage.cache_read_tokens) });
    if ((usage.cache_creation_tokens ?? 0) > 0)
      tags.push({
        label: t("logs.cacheCreationTokens"),
        value: formatTokens(usage.cache_creation_tokens),
      });
  }

  if (meta.id) tags.push({ label: t("logs.responseId"), value: meta.id });
  return tags;
});

// --- Ordered output items --------------------------------------------------------
// Uniform collapse rule across every output item kind (reasoning, text,
// tool_call, tool_result): a single-item response opens immediately; a
// multi-item response starts with all items collapsed into a scannable
// timeline so nothing is arbitrarily half-open, and Expand/Collapse all
// controls every item uniformly.
const itemExpanded = ref<Record<number, boolean>>({});
const itemFilter = ref("");

function isCollapsibleItem(item: ResponseItem): boolean {
  return (
    item.kind === "text" ||
    item.kind === "reasoning" ||
    item.kind === "tool_call" ||
    item.kind === "tool_result"
  );
}

function initItemState() {
  const items = parsedResponse.value.items;
  const expandSingle = items.length === 1;
  const next: Record<number, boolean> = {};
  items.forEach((item, i) => {
    next[i] = isCollapsibleItem(item) ? expandSingle : true;
  });
  itemExpanded.value = next;
}

// (Re)init when the parsed response arrives/changes (deferred stream parse).
watch(() => parsedResponse.value, initItemState, { immediate: true });

function isItemExpanded(i: number): boolean {
  return itemExpanded.value[i] ?? false;
}

function setItemExpanded(i: number, expanded: boolean) {
  itemExpanded.value = { ...itemExpanded.value, [i]: expanded };
}

function toggleItem(i: number) {
  setItemExpanded(i, !isItemExpanded(i));
}

function setAllItems(expanded: boolean) {
  const next = { ...itemExpanded.value };
  parsedResponse.value.items.forEach((item, i) => {
    if (isCollapsibleItem(item)) next[i] = expanded;
  });
  itemExpanded.value = next;
}

function itemMatchesQuery(item: ResponseItem, q: string): boolean {
  if (item.kind.toLowerCase().includes(q)) return true;
  if (item.kind === "text" || item.kind === "reasoning") {
    return item.text.toLowerCase().includes(q);
  }
  if (item.kind === "tool_call") {
    const matchedResult = resultFor(item.call.id);
    return (
      (item.call.name?.toLowerCase().includes(q) ?? false) ||
      (item.call.id?.toLowerCase().includes(q) ?? false) ||
      (item.call.arguments?.toLowerCase().includes(q) ?? false) ||
      (matchedResult?.output.toLowerCase().includes(q) ?? false)
    );
  }
  if (item.kind === "tool_result") {
    return (
      (item.result.toolUseId?.toLowerCase().includes(q) ?? false) ||
      (item.result.callId?.toLowerCase().includes(q) ?? false) ||
      item.result.output.toLowerCase().includes(q)
    );
  }
  return false;
}

const showItemFilter = computed(() => parsedResponse.value.items.length > 3);

const filteredItems = computed(() => {
  const items = parsedResponse.value.items;
  const q = itemFilter.value.trim().toLowerCase();
  if (!q) return items.map((item, i) => ({ item, i }));
  return items.map((item, i) => ({ item, i })).filter(({ item }) => itemMatchesQuery(item, q));
});

// --- Helpers --------------------------------------------------------------------

/** Clamp a probability into a CSS width for the distribution bars. */
function probabilityWidth(value: number): string {
  return `${Math.max(0, Math.min(1, value)) * 100}%`;
}

const hasResponseBody = computed(() => hasPayload(props.log?.response_body));
const hasResponseHeaders = computed(() => hasPayload(props.log?.response_headers));

// Raw body accordion: a multi-MB JSON *string* would freeze vue-json-pretty,
// so oversized strings render as (sliced) text instead.
const oversizeRawBodyText = computed((): string | null =>
  isOversizedPayload(props.log.response_body) ? props.log.response_body : null
);
// isResponseStream ⇒ the body is a string (checked inside that computed).
const streamBodyText = computed((): string =>
  isResponseStream.value && typeof props.log.response_body === "string"
    ? props.log.response_body
    : ""
);
const isToolResultOversized = (output: string): boolean => output.length > MAX_INLINE_BYTES;
</script>

<template>
  <div class="space-y-4">
    <div class="flex items-center justify-between gap-3 pb-2 border-b border-border/60">
      <h3 class="font-semibold text-base text-foreground flex items-center gap-2">
        <Terminal class="size-4 text-muted-foreground" />
        <span>{{ t("logs.response") }}</span>
      </h3>
      <div class="flex items-center gap-2.5">
        <Badge
          variant="outline"
          class="text-[11px] font-medium py-0.5 rounded-full border-border/80"
          :class="
            isResponseStream
              ? 'bg-action-blue/10 border-action-blue/20 text-action-blue'
              : 'bg-status-success/15 border-status-success/30 text-status-success'
          "
        >
          {{ isResponseStream ? t("logs.streamBadge") : t("logs.jsonBadge") }}
        </Badge>
        <LogViewModeToggle v-model="viewMode" />
      </div>
    </div>

    <template v-if="viewMode === 'formatted'">
      <!-- Stats strip: token usage + response meta as compact tags -->
      <div v-if="statsTags.length > 0" class="space-y-2">
        <div class="flex items-center gap-1.5">
          <Gauge class="size-3.5 text-muted-foreground/70" />
          <span class="text-[11px] font-semibold text-muted-foreground uppercase tracking-wider">
            {{ t("logs.responseMeta") }}
          </span>
        </div>
        <div class="flex flex-wrap items-center gap-1.5">
          <LogValueChip
            v-for="tag in statsTags"
            :key="tag.label"
            :label="tag.label"
            :value="tag.value"
            :title="`${tag.label}: ${tag.value}`"
          />
        </div>
      </div>

      <!-- Response Headers (collapsed by default so headers are reachable in formatted mode) -->
      <LogHeadersRow
        v-if="hasResponseHeaders"
        :title="t('logs.responseHeaders')"
        :headers="log.response_headers"
        :reset-key="log.request_id"
      />

      <!-- Stream parsing loading state -->
      <div
        v-if="isResponseStream && !shouldParseStream"
        class="flex items-center gap-2 p-4 rounded-lg border border-border/50 bg-muted/10 text-sm text-muted-foreground"
      >
        <Loader2 class="w-4 h-4 animate-spin shrink-0" />
        <span>{{ t("logs.parsingStream") }}</span>
      </div>

      <!-- Backend stored no body: the sentinel says why (disabled / sampled
           out / truncated / not reassembled) -->
      <div
        v-else-if="responseSentinel"
        class="text-xs text-muted-foreground italic bg-muted/10 border border-dashed border-border/50 p-4 rounded-lg text-center"
      >
        {{ sentinelMessage }}
      </div>

      <!-- Image generation / image edit: dedicated preview (avoids base64 freeze) -->
      <LogImagePreview
        v-else-if="isImageResponse"
        :images="parsedResponse.images"
        :output-format="parsedResponse.images[0]?.outputFormat || undefined"
      />

      <!-- Embeddings -->
      <div
        v-else-if="parsedResponse.protocol === 'embedding' && parsedResponse.embeddings"
        class="space-y-3"
      >
        <h4
          class="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground flex items-center gap-2"
        >
          <Database class="size-3.5" />
          {{ t("logs.embeddings") }}
          <span class="text-muted-foreground font-mono normal-case tracking-normal">
            ({{ parsedResponse.embeddings.length }})
          </span>
        </h4>
        <div class="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <div
            v-for="emb in parsedResponse.embeddings"
            :key="emb.index"
            class="bg-background/45 border border-border/50 rounded-lg p-3 space-y-1.5"
          >
            <div class="flex items-center justify-between">
              <span class="text-[11px] font-mono text-muted-foreground uppercase tracking-wider">
                #{{ emb.index }}
              </span>
              <span class="text-[11px] font-mono text-muted-foreground">
                {{ t("logs.dimensions") }}: {{ emb.fullLength }}
              </span>
            </div>
            <div class="font-mono text-[11px] text-muted-foreground break-all leading-relaxed">
              [{{ emb.vectorPreview.map((v) => v.toFixed(4)).join(", ")
              }}{{ emb.fullLength > emb.vectorPreview.length ? ", …" : "" }}]
            </div>
          </div>
        </div>
      </div>

      <!-- System One evaluation: one typed answer per question id -->
      <div
        v-else-if="
          (parsedResponse.protocol === 'systemone' ||
            parsedResponse.protocol === 'openai-decisions') &&
          parsedResponse.systemOneAnswers
        "
        class="space-y-3"
      >
        <h4
          class="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground flex items-center gap-2"
        >
          <Scale class="size-3.5" />
          {{ t("logs.systemOneAnswers") }}
          <span class="text-muted-foreground font-mono normal-case tracking-normal">
            ({{ parsedResponse.systemOneAnswers.length }})
          </span>
        </h4>
        <div class="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <LogSystemOneCard
            v-for="answer in parsedResponse.systemOneAnswers"
            :key="answer.id"
            :id="answer.id"
            :type="answer.type"
          >
            <template #header-end>
              <span
                v-if="answer.confidence !== undefined"
                class="ml-auto text-[11px] font-mono tabular-nums text-muted-foreground shrink-0"
                :title="t('logs.systemOneConfidence')"
              >
                {{ formatProbability(answer.confidence) }}
              </span>
            </template>
            <div class="font-mono text-sm font-semibold text-foreground/90 break-words">
              {{ formatSystemOneAnswerValue(answer) }}
            </div>
            <div
              v-if="answer.probabilities.length > 0"
              class="space-y-1 border-t border-border/30 pt-2"
            >
              <div
                v-for="(prob, i) in answer.probabilities"
                :key="i"
                class="flex items-center gap-2"
              >
                <span
                  class="text-[11px] font-mono text-muted-foreground w-24 truncate shrink-0"
                  :title="prob.label"
                >
                  {{ prob.label }}
                </span>
                <div class="h-1.5 flex-1 rounded-full bg-muted/40 overflow-hidden">
                  <div
                    class="h-full rounded-full bg-action-violet/70"
                    :style="{ width: probabilityWidth(prob.value) }"
                  />
                </div>
                <span
                  class="text-[11px] font-mono tabular-nums text-muted-foreground w-12 text-right shrink-0"
                >
                  {{ formatProbability(prob.value) }}
                </span>
              </div>
            </div>

            <!-- fields we do not model, so nothing in the body is hidden -->
            <JsonViewer
              v-if="Object.keys(answer.extra).length > 0"
              :data="answer.extra"
              :deep="1"
              max-height="max-h-40"
            />
          </LogSystemOneCard>
        </div>
      </div>

      <!-- Audio raw bytes (speech / text-format transcription/translation) -->
      <div
        v-else-if="parsedResponse.protocol === 'audio-raw'"
        class="flex items-center gap-3 p-4 rounded-lg border border-border/50 bg-muted/10 text-sm"
      >
        <div class="icon-container icon-container-sm shrink-0 text-primary">
          <Terminal class="size-4" />
        </div>
        <div class="flex flex-col gap-0.5">
          <span class="text-xs font-semibold text-foreground/90">{{ t("logs.audioOutput") }}</span>
          <span class="text-[11px] text-muted-foreground font-mono">
            {{ t("logs.audioRawSize") }}:
            {{ formatBytes(parsedResponse.audioRaw?.size ?? 0) || "—" }}
          </span>
        </div>
      </div>

      <!-- Audio text (transcription / translation json family) -->
      <div v-else-if="parsedResponse.protocol === 'audio-text'" class="space-y-2">
        <h4
          class="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground flex items-center gap-2"
        >
          <Terminal class="size-3.5" />
          {{ t("logs.transcription") }}
        </h4>
        <div class="overflow-x-auto rounded-xl border border-code-border bg-code-bg p-4 max-h-125">
          <LogTextBlock
            :text="parsedResponse.audioText || parsedResponse.content"
            class="text-xs font-mono text-foreground/90 scrollbar-thin"
          />
        </div>
      </div>

      <!-- Ordered output timeline (chat / responses / anthropic / streams) -->
      <div v-else-if="parsedResponse.hasData && parsedResponse.items.length > 0" class="space-y-2">
        <div class="flex items-center gap-2 flex-wrap">
          <h4 class="text-[11px] font-semibold text-muted-foreground uppercase tracking-wider">
            {{ t("logs.outputItems") }}
          </h4>
          <span class="text-[11px] font-mono text-muted-foreground tabular-nums">
            ({{
              itemFilter.trim()
                ? `${filteredItems.length} / ${parsedResponse.items.length}`
                : parsedResponse.items.length
            }})
          </span>
          <div class="ml-auto flex items-center gap-1.5 flex-wrap">
            <div v-if="showItemFilter" class="relative isolate">
              <Search
                class="pointer-events-none absolute left-2 top-1/2 z-10 size-3 -translate-y-1/2 text-muted-foreground/60"
              />
              <Input
                v-model="itemFilter"
                type="text"
                :aria-label="t('logs.filterOutputItems')"
                :placeholder="t('logs.filterOutputItems')"
                class="h-7 max-sm:h-7 w-36 sm:w-44 pl-7 pr-2 text-[11px] md:text-[11px] font-mono rounded-md"
              />
            </div>
            <LogExpandControls @expand="setAllItems(true)" @collapse="setAllItems(false)" />
          </div>
        </div>

        <div
          class="divide-y divide-border/30 border-y border-border/50 max-h-[65vh] overflow-y-auto scrollbar-thin"
        >
          <template v-for="{ item, i } in filteredItems" :key="i">
            <!-- Reasoning block -->
            <LogCollapsibleRow
              v-if="item.kind === 'reasoning'"
              :open="isItemExpanded(i)"
              card-class="bg-transparent"
              button-class="w-full flex items-center gap-2 px-3 py-2.5 text-left hover:bg-muted/20 transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring/50"
              chevron-class="text-muted-foreground/60"
              content-class="px-3 pb-3 pt-1 border-t border-border/25"
              @toggle="toggleItem(i)"
            >
              <template #header>
                <span
                  class="text-[11px] font-semibold text-action-violet uppercase tracking-wider shrink-0"
                >
                  {{ t("logs.thinkingContent") }}
                </span>
                <span
                  v-if="!isItemExpanded(i) && item.text"
                  class="text-[11px] font-mono text-muted-foreground truncate min-w-0 flex-1"
                >
                  {{ firstLinePreview(item.text) }}
                </span>
                <span v-else class="flex-1" />
                <span class="text-[11px] font-mono text-muted-foreground shrink-0 tabular-nums">
                  {{ formatCharCount(item.text.length) }} · #{{ i + 1 }}
                </span>
              </template>
              <div v-if="item.redacted" class="text-xs italic text-action-violet/70">
                {{ t("logs.redactedContent") }}
              </div>
              <LogTextBlock
                v-else
                :text="item.text"
                class="text-xs font-mono text-foreground/90 max-h-96 overflow-y-auto scrollbar-thin"
              />
            </LogCollapsibleRow>

            <!-- Text block -->
            <LogCollapsibleRow
              v-else-if="item.kind === 'text'"
              :open="isItemExpanded(i)"
              card-class="bg-transparent"
              button-class="w-full flex items-center gap-2 px-3 py-2.5 text-left hover:bg-muted/20 transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring/50"
              content-class="px-3 pb-3 pt-1 border-t border-border/25"
              @toggle="toggleItem(i)"
            >
              <template #header>
                <span
                  class="text-[11px] font-semibold text-muted-foreground uppercase tracking-wider shrink-0"
                >
                  {{ t("logs.textContent") }}
                </span>
                <span
                  v-if="!isItemExpanded(i)"
                  class="text-[11px] font-mono text-muted-foreground truncate min-w-0 flex-1"
                >
                  {{ firstLinePreview(item.text) }}
                </span>
                <span v-else class="flex-1" />
                <span class="text-[11px] font-mono text-muted-foreground shrink-0 tabular-nums">
                  {{ formatCharCount(item.text.length) }} · #{{ i + 1 }}
                </span>
              </template>
              <LogTextBlock
                :text="item.text"
                class="text-xs font-mono text-foreground/90 max-h-[500px] overflow-y-auto scrollbar-thin"
              />
            </LogCollapsibleRow>

            <!-- Tool call (with matched result), controlled uniformly with the list -->
            <LogToolCallCard
              v-else-if="item.kind === 'tool_call'"
              :call="item.call"
              :result="resultFor(item.call.id)"
              :index="i"
              :expanded="isItemExpanded(i)"
              bare
              @update:expanded="setItemExpanded(i, $event)"
            />

            <!-- Tool result (collapsible, controlled uniformly with the list) -->
            <LogCollapsibleRow
              v-else-if="item.kind === 'tool_result'"
              :open="isItemExpanded(i)"
              card-class="bg-transparent"
              button-class="w-full flex items-center gap-2 px-3 py-2.5 text-left hover:bg-muted/20 transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring/50"
              chevron-class="text-muted-foreground/60"
              content-class="px-3 pb-3 pt-1 border-t border-border/25"
              @toggle="toggleItem(i)"
            >
              <template #header>
                <span
                  class="text-[11px] font-semibold text-action-blue uppercase tracking-wider shrink-0"
                >
                  {{ t("logs.toolResult") }}
                </span>
                <span
                  v-if="item.result.toolUseId || item.result.callId"
                  class="hidden sm:inline-block text-[11px] font-mono text-muted-foreground bg-muted/60 px-1.5 py-0.5 rounded-full truncate max-w-36 shrink-0"
                  :title="item.result.toolUseId || item.result.callId"
                >
                  {{ item.result.toolUseId || item.result.callId }}
                </span>
                <span
                  v-if="!isItemExpanded(i) && item.result.output"
                  class="text-[11px] font-mono text-muted-foreground truncate min-w-0 flex-1"
                >
                  {{ firstLinePreview(item.result.output) }}
                </span>
                <span v-else class="flex-1" />
                <span class="text-[11px] font-mono text-muted-foreground shrink-0 tabular-nums">
                  {{ formatCharCount(item.result.output.length) }} · #{{ i + 1 }}
                </span>
              </template>
              <!-- Oversized outputs are sliced as text (see hasData timeline above) -->
              <LogTextBlock
                v-if="isToolResultOversized(item.result.output)"
                :text="item.result.output"
                class="text-xs font-mono text-foreground/90 max-h-72 overflow-y-auto scrollbar-thin"
              />
              <JsonViewer
                v-else
                :data="parseResultOutput(item.result.output)"
                :deep="2"
                max-height="max-h-72"
                flat
              />
            </LogCollapsibleRow>

            <!-- Image block -->
            <LogImagePreview v-else-if="item.kind === 'image'" :images="[item.image]" />
          </template>
          <div
            v-if="filteredItems.length === 0"
            class="px-3 py-4 text-center text-xs text-muted-foreground italic"
          >
            {{ t("logs.noOutputItemsMatch") }}
          </div>
        </div>
      </div>

      <!-- Fallback: parsed data without ordered items (defensive) -->
      <div v-else-if="parsedResponse.hasData" class="space-y-4">
        <div v-if="parsedResponse.reasoning" class="space-y-2">
          <h4
            class="text-[11px] font-semibold uppercase tracking-wider text-action-violet flex items-center gap-2"
          >
            {{ t("logs.thinkingContent") }}
          </h4>
          <div class="overflow-x-auto rounded-xl border border-code-border bg-code-bg p-4 max-h-75">
            <LogTextBlock
              :text="parsedResponse.reasoning"
              class="text-xs font-mono text-foreground/90 scrollbar-thin"
            />
          </div>
        </div>

        <LogImagePreview
          v-if="parsedResponse.images.length > 0 && !isImageResponse"
          :images="parsedResponse.images"
        />

        <div v-if="toolCallsWithResults.length > 0" class="space-y-2.5">
          <h4
            class="text-[11px] font-semibold uppercase tracking-wider text-action-amber flex items-center gap-2"
          >
            {{ t("chat.toolCalls") }}
            <span class="text-muted-foreground font-mono normal-case tracking-normal">
              ({{ toolCallsWithResults.length }})
            </span>
          </h4>
          <div class="space-y-2.5">
            <LogToolCallCard
              v-for="(item, index) in toolCallsWithResults"
              :key="item.call.id || index"
              :call="item.call"
              :result="item.result"
              :index="index"
            />
          </div>
        </div>

        <div v-if="parsedResponse.content" class="space-y-2">
          <h4
            class="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground flex items-center gap-2"
          >
            <Code class="size-3.5" />
            {{ t("logs.reconstructedContent") }}
          </h4>
          <div
            class="overflow-x-auto rounded-xl border border-code-border bg-code-bg p-4 max-h-125"
          >
            <LogTextBlock
              :text="parsedResponse.content"
              class="text-xs font-mono text-foreground/90 scrollbar-thin"
            />
          </div>
        </div>
      </div>

      <!-- Fallback: structured JSON (e.g. an error envelope) or plain-text body -->
      <div v-else class="space-y-2">
        <h4
          class="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground flex items-center gap-2"
        >
          <Brackets class="size-3.5" />
          {{ t("logs.responseBody") }}
        </h4>
        <template v-if="structuredFallbackBody">
          <div
            v-if="fallbackErrorSummary"
            role="alert"
            class="rounded-lg border border-status-error/30 bg-status-error/10 px-3 py-2.5 text-xs text-status-error font-mono break-words"
          >
            {{ fallbackErrorSummary }}
          </div>
          <JsonViewer :data="structuredFallbackBody" :deep="3" max-height="max-h-125" flat />
        </template>
        <div
          v-else-if="plainTextFallbackBody.trim()"
          class="overflow-x-auto rounded-xl border border-code-border bg-code-bg p-4 max-h-125"
        >
          <LogTextBlock
            :text="plainTextFallbackBody"
            class="text-xs font-mono text-foreground/90 scrollbar-thin"
          />
        </div>
        <div
          v-else
          class="text-xs text-muted-foreground italic bg-muted/10 border border-dashed border-border/50 p-4 rounded-lg text-center"
        >
          {{ t("logs.noResponseBody") }}
        </div>
      </div>
    </template>

    <!-- Raw mode: headers + body/stream shown directly, no accordions -->
    <template v-else>
      <LogRawSection
        :icon="Database"
        :title="t('logs.responseHeaders')"
        :has-content="hasResponseHeaders"
      >
        <JsonViewer :data="log.response_headers" maxHeight="max-h-72" flat />
        <template #empty>{{ t("logs.noHeaders") }}</template>
      </LogRawSection>

      <LogRawSection
        :icon="Code"
        :title="isResponseStream ? t('logs.rawStream') : t('logs.responseBody')"
        :has-content="hasResponseBody"
        :padded="!(streamBodyText || oversizeRawBodyText || isImageResponse)"
      >
        <!-- Streams render as raw text (never a JSON tree) -->
        <LogTextBlock
          v-if="streamBodyText"
          :text="streamBodyText"
          class="text-[11px] font-mono text-foreground/80 max-h-[500px] overflow-y-auto p-3 scrollbar-thin"
        />
        <!-- Image responses: never feed base64 into the JSON viewer (freeze) -->
        <div v-else-if="isImageResponse" class="text-xs text-muted-foreground p-3 space-y-1">
          <p>{{ t("logs.imageRawOmitted", { count: parsedResponse.images.length }) }}</p>
          <p class="font-mono text-[11px] text-muted-foreground">
            {{ t("logs.viewImagesAbove") }}
          </p>
        </div>
        <!-- Oversized JSON strings render as sliced text instead of a full tree -->
        <LogTextBlock
          v-else-if="oversizeRawBodyText"
          :text="oversizeRawBodyText"
          class="text-[11px] font-mono text-foreground/80 max-h-[500px] overflow-y-auto p-3 scrollbar-thin"
        />
        <JsonViewer v-else :data="log.response_body" maxHeight="max-h-[500px]" flat />
        <template #empty>{{ t("logs.noResponseBody") }}</template>
      </LogRawSection>
    </template>
  </div>
</template>
