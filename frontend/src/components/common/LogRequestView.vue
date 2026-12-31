<script setup lang="ts">
/**
 * Request side of the Logs I/O view.
 *
 * Faithful structured rendering of the stored request body:
 *  - EVERY scalar parameter in a grid (labels are exact JSON keys),
 *    complex params under an "advanced" collapsible,
 *  - the offered tool definitions (LogRequestTools),
 *  - the system prompt (collapsible, char count),
 *  - the conversation messages as typed, collapsible blocks with a
 *    global expand/collapse control,
 *  - raw headers/body live behind the Formatted/Raw view-mode toggle
 *    (LogViewModeToggle), never mixed into the formatted flow.
 */
import { Braces, ChevronDown, Code, Database, Scale, Search, Settings, Shield } from "@lucide/vue";
import { computed, ref, watch } from "vue";
import { useI18n } from "vue-i18n";
import JsonViewer from "@/components/common/JsonViewer.vue";
import LogSystemOneCard from "@/components/common/LogSystemOneCard.vue";
import LogCollapsibleRow from "@/components/common/LogCollapsibleRow.vue";
import LogExpandControls from "@/components/common/LogExpandControls.vue";
import LogHeadersRow from "@/components/common/LogHeadersRow.vue";
import LogMessageItem from "@/components/common/LogMessageItem.vue";
import LogRequestTools from "@/components/common/LogRequestTools.vue";
import LogRawSection from "@/components/common/LogRawSection.vue";
import LogTextBlock from "@/components/common/LogTextBlock.vue";
import LogValueChip from "@/components/common/LogValueChip.vue";
import LogViewModeToggle from "@/components/common/LogViewModeToggle.vue";
import { Badge } from "@/components/ui/badge";
import { Input } from "@/components/ui/input";
import type { LogRead } from "@/types/schemas";
import {
  firstLinePreview,
  formatCharCount,
  bodySentinel,
  bodySentinelMessage,
  hasPayload,
  isOversizedPayload,
  isRecord,
} from "@/utils/logFormat";
import { parseLogRequest, type ParsedLogMessage } from "@/utils/logRequestParser";

const props = defineProps<{
  log: LogRead;
}>();

const { t } = useI18n();

// --- View mode -------------------------------------------------------------
// Formatted (structured rendering) and Raw (headers + body) are fully
// separate modes; raw never sits below the formatted content.
const viewMode = ref<"formatted" | "raw">("formatted");

// --- Body parsing ----------------------------------------------------------
const parsedRequestBody = computed(() => {
  const body = props.log.request_body;
  if (typeof body === "string") {
    try {
      return JSON.parse(body);
    } catch {
      return null;
    }
  }
  return body;
});

// Backend sentinel on the stored body: the operator disabled body logging, the
// request lost the sampling draw, or it exceeded the size cap. Distinct
// markers so the message explains which one.
const requestSentinel = computed(() => bodySentinel(props.log?.request_body));
const sentinelMessage = computed(() => bodySentinelMessage(requestSentinel.value, t));

// Raw log request_type (undefined when the metadata omits it). parseLogRequest
// uses it to disambiguate shapes that share fields, so the "chat" default below
// must not be passed as an authoritative type.
const rawRequestType = computed<string | undefined>(() => {
  const rt = props.log?.log_metadata?.request_type;
  return typeof rt === "string" ? rt : undefined;
});

const parsed = computed(() =>
  requestSentinel.value ? null : parseLogRequest(parsedRequestBody.value, rawRequestType.value)
);

// Image request detection (guards base64 in raw request bodies).
const requestType = computed<string>(() => rawRequestType.value ?? "chat");
const isImageRequest = computed(
  () => requestType.value === "image_generation" || requestType.value === "image_edit"
);

// Sanitize a body for image requests: replaces oversized string values (base64
// image/mask data) with a size placeholder so the JSON viewer never lays out
// megabytes of text and freezes the page.
function sanitizeLargeStrings(data: unknown, maxLen = 200): unknown {
  if (typeof data === "string") {
    return data.length > maxLen ? `[${t("logs.truncatedChars", { count: data.length })}]` : data;
  }
  if (Array.isArray(data)) return data.map((d) => sanitizeLargeStrings(d, maxLen));
  if (typeof data === "object" && data !== null) {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(data)) out[k] = sanitizeLargeStrings(v, maxLen);
    return out;
  }
  return data;
}

const safeRequestBody = computed(() =>
  isImageRequest.value ? sanitizeLargeStrings(props.log.request_body) : props.log.request_body
);

// --- Parameters ------------------------------------------------------------

// Long values (prompts, cache keys, stop sequences...) are truncated inside
// the tag; the full value is in the tooltip and the raw body accordion.
const PARAM_VALUE_TRUNCATE = 56;

function truncateParam(value: string): string {
  return value.length > PARAM_VALUE_TRUNCATE
    ? value.slice(0, PARAM_VALUE_TRUNCATE - 1) + "\u2026"
    : value;
}

const objectParamsAsRecord = computed(() => {
  const out: Record<string, unknown> = {};
  for (const p of parsed.value?.objectParams ?? []) out[p.key] = p.value;
  return out;
});

// System One evaluation payload (state + typed questions); undefined otherwise.
const systemOne = computed(() => parsed.value?.systemOne);

const showAdvancedParams = ref(false);

// --- System prompt -----------------------------------------------------------
// Always starts collapsed with a one-line preview so repeated session system
// prompts do not bury the actual conversation turns.
const systemExpanded = ref(false);

const systemCharLabel = computed(() => formatCharCount(parsed.value?.systemPrompt.length ?? 0));
const systemPreview = computed(() => firstLinePreview(parsed.value?.systemPrompt ?? ""));

// --- Messages ----------------------------------------------------------------
const messageExpanded = ref<boolean[]>([]);
const messageFilter = ref("");

/**
 * Reset every per-log collapse state (messages, system prompt, advanced
 * params, filter) when a different log is opened.
 *
 * Uniform collapse rule: a single-message request starts expanded; multi-turn
 * requests collapse every earlier turn and expand only the latest turn.
 */
function initCollapseState() {
  viewMode.value = "formatted";
  const messages = parsed.value?.messages ?? [];
  messageExpanded.value = messages.map((_, i) => i === messages.length - 1);
  systemExpanded.value = false;
  showAdvancedParams.value = false;
  messageFilter.value = "";
}

function setMessageExpanded(i: number, value: boolean) {
  messageExpanded.value[i] = value;
}

function expandAllMessages() {
  messageExpanded.value = messageExpanded.value.map(() => true);
}

function collapseAllMessages() {
  messageExpanded.value = messageExpanded.value.map(() => false);
}

// Re-init collapse state when a different log is opened.
watch(() => props.log.request_id, initCollapseState, { immediate: true });

function messageMatchesQuery(msg: ParsedLogMessage, q: string): boolean {
  if (msg.role.toLowerCase().includes(q)) return true;
  if (msg.name?.toLowerCase().includes(q)) return true;
  if (msg.toolCallId?.toLowerCase().includes(q)) return true;
  if (msg.plainText.toLowerCase().includes(q)) return true;
  return msg.blocks.some((b) => {
    if (b.kind === "text" || b.kind === "thinking") return b.text.toLowerCase().includes(q);
    if (b.kind === "tool_call") {
      return (
        b.name.toLowerCase().includes(q) ||
        (b.id?.toLowerCase().includes(q) ?? false) ||
        b.arguments.toLowerCase().includes(q)
      );
    }
    if (b.kind === "tool_result") {
      return (b.id?.toLowerCase().includes(q) ?? false) || b.output.toLowerCase().includes(q);
    }
    return false;
  });
}

const showMessageFilter = computed(() => (parsed.value?.messages.length ?? 0) > 3);

const filteredMessages = computed(() => {
  const messages = parsed.value?.messages ?? [];
  const q = messageFilter.value.trim().toLowerCase();
  if (!q) return messages.map((msg, index) => ({ msg, index }));
  return messages
    .map((msg, index) => ({ msg, index }))
    .filter(({ msg }) => messageMatchesQuery(msg, q));
});

const totalMessageChars = computed(() =>
  (parsed.value?.messages ?? []).reduce((sum, m) => sum + m.charCount, 0)
);

const totalCharsLabel = computed(() => formatCharCount(totalMessageChars.value));

// --- Raw mode payload guards -------------------------------------------------
const hasRequestHeaders = computed(() => hasPayload(props.log?.request_headers));
const hasRequestBody = computed(() => hasPayload(props.log?.request_body));

// Raw request body: multi-MB JSON strings would freeze the viewer — render
// them as (sliced) text instead.
const oversizeRequestBodyText = computed((): string | null =>
  isOversizedPayload(safeRequestBody.value) ? safeRequestBody.value : null
);
</script>

<template>
  <div class="space-y-4">
    <div class="flex items-center justify-between gap-3 pb-2 border-b border-border/60">
      <h3 class="font-semibold text-base text-foreground flex items-center gap-2">
        <Database class="size-4 text-muted-foreground" />
        <span>{{ t("logs.request") }}</span>
      </h3>
      <div class="flex items-center gap-2.5">
        <Badge
          v-if="parsed && parsed.protocol !== 'unknown'"
          variant="outline"
          class="font-mono text-[11px] uppercase font-semibold tracking-wider text-muted-foreground bg-muted/40 border-border/50 py-0.5 rounded-full"
        >
          {{ parsed.protocol }}
        </Badge>
        <LogViewModeToggle v-model="viewMode" />
      </div>
    </div>

    <template v-if="viewMode === 'formatted'">
      <!-- Parameters: every scalar param as a compact tag strip -->
      <div
        v-if="parsed && (parsed.scalarParams.length > 0 || parsed.objectParams.length > 0)"
        class="space-y-2"
      >
        <div class="flex items-center gap-1.5">
          <Settings class="size-3.5 text-muted-foreground/70" />
          <span class="text-xs text-muted-foreground font-semibold uppercase tracking-wider">
            {{ t("logs.parameters") }}
          </span>
        </div>
        <div class="flex flex-wrap gap-1.5">
          <LogValueChip
            v-for="p in parsed.scalarParams"
            :key="p.key"
            :label="p.key"
            :value="truncateParam(p.value)"
            :title="`${p.key}: ${p.value}`"
          />

          <!-- Advanced (complex) params toggle, rendered as a chip-shaped button -->
          <button
            v-if="parsed.objectParams.length > 0"
            type="button"
            class="inline-flex items-center gap-1.5 text-[11px] font-medium bg-muted/50 rounded-full px-2.5 py-1 min-h-6 text-muted-foreground hover:text-foreground hover:bg-muted/80 transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring/50"
            :aria-expanded="showAdvancedParams"
            @click="showAdvancedParams = !showAdvancedParams"
          >
            <Braces class="size-3 shrink-0" />
            <span
              >{{ t("logs.advancedParams") }}
              <span class="font-mono tabular-nums">({{ parsed.objectParams.length }})</span></span
            >
            <ChevronDown
              class="size-3 transition-transform duration-200 text-muted-foreground/60"
              :class="{ 'rotate-180': showAdvancedParams }"
            />
          </button>
        </div>
        <div v-if="showAdvancedParams && parsed.objectParams.length > 0">
          <JsonViewer :data="objectParamsAsRecord" :deep="2" max-height="max-h-80" />
        </div>
      </div>

      <!-- Request Headers (collapsed by default so headers are reachable in formatted mode) -->
      <LogHeadersRow
        v-if="hasRequestHeaders"
        :title="t('logs.requestHeaders')"
        :headers="log.request_headers"
        :reset-key="log.request_id"
      />

      <!-- Offered tools -->
      <LogRequestTools
        v-if="parsed && parsed.tools.length > 0"
        :tools="parsed.tools"
        :tool-choice="parsed.toolChoice"
      />

      <!-- System One evaluation: evaluated state + typed questions -->
      <div v-if="systemOne" class="space-y-4">
        <div class="space-y-2">
          <h4
            class="text-[11px] font-semibold text-muted-foreground uppercase tracking-wider flex items-center gap-2"
          >
            <Scale class="size-3.5" />
            {{ t("logs.systemOneState") }}
          </h4>
          <div
            v-if="typeof systemOne.state === 'string'"
            class="overflow-x-auto rounded-xl border border-code-border bg-code-bg p-4"
          >
            <LogTextBlock
              :text="systemOne.state"
              class="text-xs font-mono text-foreground/90 max-h-72 overflow-y-auto scrollbar-thin"
            />
          </div>
          <JsonViewer v-else :data="systemOne.state" :deep="2" max-height="max-h-72" />
        </div>

        <div v-if="systemOne.questions.length > 0" class="space-y-2">
          <h4
            class="text-[11px] font-semibold text-muted-foreground uppercase tracking-wider flex items-center gap-2"
          >
            {{ t("logs.systemOneQuestions") }}
            <span class="text-[11px] font-mono text-muted-foreground normal-case tracking-normal">
              ({{ systemOne.questions.length }})
            </span>
          </h4>
          <div class="grid grid-cols-1 gap-3">
            <LogSystemOneCard
              v-for="q in systemOne.questions"
              :key="q.id"
              :id="q.id"
              :type="q.type"
            >
              <p v-if="q.instructions" class="text-xs text-foreground/90 leading-relaxed">
                {{ q.instructions }}
              </p>

              <!-- score rubric: ordered levels -->
              <div v-if="Array.isArray(q.criteria)" class="flex flex-wrap gap-1">
                <span
                  v-for="(level, i) in q.criteria"
                  :key="i"
                  class="text-[11px] font-mono bg-muted/40 rounded-full px-2 py-0.5 text-muted-foreground"
                >
                  {{ i }} · {{ level }}
                </span>
              </div>

              <!-- choice / noul rubric: option map -->
              <div
                v-else-if="isRecord(q.criteria)"
                class="space-y-1 border-t border-border/30 pt-2"
              >
                <div
                  v-for="(description, key) in q.criteria as Record<string, unknown>"
                  :key="key"
                  class="flex items-start gap-2"
                >
                  <span class="text-[11px] font-mono text-action-violet shrink-0">{{ key }}</span>
                  <span class="text-[11px] text-muted-foreground leading-relaxed">
                    {{ description }}
                  </span>
                </div>
              </div>

              <!-- malformed criteria from a rejected request: show it verbatim
                   rather than dropping the field the rejection was about -->
              <JsonViewer
                v-else-if="q.criteria !== undefined"
                :data="q.criteria"
                :deep="1"
                max-height="max-h-40"
              />

              <!-- fields we do not model, so nothing in the body is hidden -->
              <JsonViewer
                v-if="Object.keys(q.extra).length > 0"
                :data="q.extra"
                :deep="1"
                max-height="max-h-40"
              />
            </LogSystemOneCard>
          </div>
        </div>
      </div>

      <!-- System prompt -->
      <LogCollapsibleRow
        v-if="parsed && parsed.systemPrompt"
        :open="systemExpanded"
        card-class="bg-transparent border-y border-border/50 rounded-none"
        button-class="w-full flex items-center gap-2 px-3 py-2.5 text-left hover:bg-muted/20 transition-colors cursor-pointer"
        chevron-class="text-muted-foreground/60"
        content-class="px-3 pb-3 pt-1 border-t border-border/25"
        @toggle="systemExpanded = !systemExpanded"
      >
        <template #header>
          <Shield class="size-3.5 text-action-amber shrink-0" />
          <span
            class="text-[11px] text-action-amber font-semibold uppercase tracking-wider shrink-0"
          >
            {{ t("logs.systemInstructions") }}
          </span>
          <span
            v-if="!systemExpanded && systemPreview"
            class="text-[11px] font-mono text-muted-foreground truncate min-w-0 flex-1"
          >
            {{ systemPreview }}
          </span>
          <span v-else class="flex-1" />
          <span class="text-[11px] font-mono text-muted-foreground shrink-0 tabular-nums">
            {{ systemCharLabel }} {{ t("logs.charsUnit") }}
          </span>
        </template>
        <LogTextBlock
          :text="parsed.systemPrompt"
          class="text-xs font-mono text-foreground/90 max-h-72 overflow-y-auto scrollbar-thin"
        />
      </LogCollapsibleRow>

      <!-- Messages -->
      <div v-if="parsed && parsed.messages.length > 0" class="space-y-2">
        <div class="flex items-center gap-2 flex-wrap">
          <h4 class="text-[11px] font-semibold text-muted-foreground uppercase tracking-wider">
            {{ t("logs.conversationMessages") }}
          </h4>
          <span class="text-[11px] font-mono text-muted-foreground tabular-nums">
            ({{
              messageFilter.trim()
                ? `${filteredMessages.length} / ${parsed.messages.length}`
                : parsed.messages.length
            }}
            · {{ totalCharsLabel }} {{ t("logs.charsUnit") }})
          </span>
          <div class="ml-auto flex items-center gap-1.5 flex-wrap">
            <div v-if="showMessageFilter" class="relative isolate">
              <Search
                class="pointer-events-none absolute left-2 top-1/2 z-10 size-3 -translate-y-1/2 text-muted-foreground/60"
              />
              <Input
                v-model="messageFilter"
                type="text"
                :aria-label="t('logs.filterMessages')"
                :placeholder="t('logs.filterMessages')"
                class="h-7 max-sm:h-7 w-36 sm:w-44 pl-7 pr-2 text-[11px] md:text-[11px] font-mono rounded-md"
              />
            </div>
            <LogExpandControls @expand="expandAllMessages" @collapse="collapseAllMessages" />
          </div>
        </div>

        <div
          class="divide-y divide-border/30 border-y border-border/50 max-h-[65vh] overflow-y-auto scrollbar-thin"
          style="contain: content"
        >
          <LogMessageItem
            v-for="{ msg, index } in filteredMessages"
            :key="index"
            :msg="msg"
            :index="index"
            :expanded="messageExpanded[index] ?? false"
            @update:expanded="setMessageExpanded(index, $event)"
          />
          <div
            v-if="filteredMessages.length === 0"
            class="px-3 py-4 text-center text-xs text-muted-foreground italic"
          >
            {{ t("logs.noMessagesMatch") }}
          </div>
        </div>
      </div>

      <!-- Non-chat-like payload note (only when nothing else was parsed) -->
      <div
        v-if="
          parsed &&
          !parsed.isChatLike &&
          !parsed.systemOne &&
          parsed.scalarParams.length === 0 &&
          parsed.objectParams.length === 0
        "
        class="text-xs italic text-muted-foreground bg-muted/10 border border-dashed border-border/50 p-4 rounded-lg text-center"
      >
        {{ t("logs.nonStandardPayload") }}
      </div>

      <!-- Body could not be parsed (or was not stored — sentinel explained) -->
      <div
        v-if="!parsed"
        class="text-xs italic text-muted-foreground bg-muted/10 border border-dashed border-border/50 p-4 rounded-lg text-center"
      >
        {{ requestSentinel ? sentinelMessage : t("logs.unparseableRequest") }}
      </div>
    </template>

    <!-- Raw mode: headers + body shown directly, no accordions -->
    <template v-else>
      <LogRawSection
        :icon="Database"
        :title="t('logs.requestHeaders')"
        :has-content="hasRequestHeaders"
      >
        <JsonViewer :data="log.request_headers" maxHeight="max-h-72" flat />
        <template #empty>{{ t("logs.noHeaders") }}</template>
      </LogRawSection>

      <LogRawSection
        :icon="Code"
        :title="t('logs.requestBody')"
        :has-content="!!oversizeRequestBodyText || hasRequestBody"
        :padded="!oversizeRequestBodyText"
      >
        <LogTextBlock
          v-if="oversizeRequestBodyText"
          :text="oversizeRequestBodyText"
          class="text-[11px] font-mono text-foreground/80 max-h-[500px] overflow-y-auto p-3 scrollbar-thin"
        />
        <JsonViewer v-else :data="safeRequestBody" maxHeight="max-h-[500px]" flat />
        <template #empty>{{ t("logs.noRequestBody") }}</template>
      </LogRawSection>
    </template>
  </div>
</template>
