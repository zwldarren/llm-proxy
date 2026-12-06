<script setup lang="ts">
/**
 * Unified tool call / tool result card for the Logs I/O view.
 *
 * Renders one tool call (name, id, arguments) and optionally its result
 * (output) using a small JSON viewer for structured arguments/output. This
 * replaces the scattered per-protocol inline <pre> blocks and gives tool
 * calls/results a consistent, parseable presentation across OpenAI Chat,
 * OpenAI Responses, and Anthropic.
 *
 * Large argument/result payloads are size-guarded: anything beyond
 * MAX_INLINE_BYTES is collapsed by default and only expanded on demand, so
 * a multi-MB tool result never freezes the page.
 *
 * Visual contract: the card uses the same flat `rounded-lg` hairline row
 * language as every other output item, and the inner JSON viewers render
 * `flat` — a bordered box inside the row would be a card-in-card.
 */
import { ArrowRight, ChevronDown, Search, Wrench } from "@lucide/vue";
import { computed, ref } from "vue";
import { useI18n } from "vue-i18n";
import JsonViewer from "@/components/common/JsonViewer.vue";
import { Badge } from "@/components/ui/badge";
import type { ToolCallInfo, ToolResultInfo } from "@/utils/logResponseParser";
import { formatBytes, MAX_INLINE_BYTES, parseToolArgs } from "@/utils/logFormat";

const props = withDefaults(
  defineProps<{
    call: ToolCallInfo;
    /** Matching result, if any (matched by call id / tool use id) */
    result?: ToolResultInfo;
    /** Sequence index for display */
    index?: number;
    /**
     * Render without the outer shell (border/radius/background) for use inside
     * the unified output-items list container, which supplies the shell and
     * hairline dividers. Default: standalone card row.
     */
    bare?: boolean;
    /** Start expanded? Default: collapsed (used when uncontrolled) */
    defaultExpanded?: boolean;
    /** Controlled expanded state from parent list (optional). */
    expanded?: boolean;
  }>(),
  { defaultExpanded: false, bare: false, expanded: undefined }
);

const emit = defineEmits<(e: "update:expanded", value: boolean) => void>();

const { t } = useI18n();

// 256 KB inline budget imported from logFormat — shared by every log view so
// oversized payloads stay collapsed and only expand on demand.

const internalExpanded = ref(props.defaultExpanded);
const isExpanded = computed(() =>
  props.expanded !== undefined ? props.expanded : internalExpanded.value
);

const kindMeta = computed(() => {
  switch (props.call.kind) {
    case "web_search":
      return { icon: Search, label: t("logs.webSearch") };
    case "tool_search":
      return { icon: Search, label: t("logs.toolKindToolSearch") };
    case "custom":
      return { icon: Wrench, label: t("logs.toolKindCustom") };
    case "server_tool_use":
      return { icon: Wrench, label: t("logs.toolKindServerTool") };
    default:
      return { icon: Wrench, label: t("logs.toolKindFunction") };
  }
});

const parsedArguments = computed(() => {
  if (props.call.parsedArguments) return props.call.parsedArguments;
  return parseToolArgs(props.call.arguments);
});

const hasArguments = computed(() => {
  const args = props.call.arguments;
  if (!args) return false;
  const parsed = parsedArguments.value;
  return Object.keys(parsed).length > 0;
});

// Size estimate for the raw arguments string
const argsByteSize = computed(() => {
  if (!props.call.arguments) return 0;
  // arguments is JSON text; approximate byte size = string length for ASCII,
  // but use a safer UTF-8 estimate via TextEncoder when available.
  try {
    return new TextEncoder().encode(props.call.arguments).length;
  } catch {
    return props.call.arguments.length;
  }
});

const isOversized = computed(() => argsByteSize.value > MAX_INLINE_BYTES);

// Result handling
const resultByteSize = computed(() => {
  if (!props.result?.output) return 0;
  try {
    return new TextEncoder().encode(props.result.output).length;
  } catch {
    return props.result.output.length;
  }
});

const resultIsOversized = computed(() => resultByteSize.value > MAX_INLINE_BYTES);

const parsedResult = computed<unknown>(() => {
  const out = props.result?.output;
  if (!out) return undefined;
  // Try to parse as JSON for structured display; fall back to raw string.
  try {
    return JSON.parse(out);
  } catch {
    return out;
  }
});

const hasResult = computed(() => Boolean(props.result && props.result.output));

function toggle() {
  const next = !isExpanded.value;
  if (props.expanded !== undefined) {
    emit("update:expanded", next);
  } else {
    internalExpanded.value = next;
  }
}

// One-line argument preview shown when the tool call row is collapsed.
const collapsedPreview = computed(() => {
  if (searchQuery.value) return `"${searchQuery.value}"`;
  const raw = props.call.arguments?.trim();
  if (!raw || raw === "{}") return "";
  return raw.replace(/\s+/g, " ").slice(0, 120);
});

// For web_search, extract query from parsed args for inline display
const searchQuery = computed(() => {
  if (props.call.kind !== "web_search") return undefined;
  const args = parsedArguments.value;
  const q = (args as Record<string, unknown>)?.query;
  return typeof q === "string" ? q : undefined;
});
</script>

<template>
  <div
    :class="
      bare
        ? undefined
        : 'rounded-lg border border-border/50 bg-background/45 overflow-hidden transition-colors'
    "
  >
    <!-- Header row -->
    <button
      type="button"
      class="w-full flex items-center gap-2 px-3 py-2.5 text-left hover:bg-muted/20 transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring/50"
      :aria-expanded="isExpanded"
      @click="toggle"
    >
      <ChevronDown
        class="size-3.5 text-muted-foreground/60 transition-transform duration-200 shrink-0"
        :class="{ 'rotate-180': isExpanded }"
      />
      <component :is="kindMeta.icon" class="size-3.5 text-action-amber shrink-0" />
      <span class="text-xs font-semibold font-mono text-action-amber shrink-0 max-w-[40%] truncate">
        {{ call.name || t("logs.unknownTool") }}
      </span>
      <span
        v-if="!isExpanded && collapsedPreview"
        class="text-[11px] font-mono text-muted-foreground truncate min-w-0 flex-1"
      >
        {{ collapsedPreview }}
      </span>
      <span v-else class="flex-1" />
      <span
        v-if="call.id"
        class="hidden sm:inline-block text-[11px] font-mono text-muted-foreground bg-muted/60 px-1.5 py-0.5 rounded-full shrink-0 max-w-36 truncate"
        :title="call.id"
      >
        {{ call.id }}
      </span>
      <Badge
        v-if="call.status && call.status !== 'completed'"
        variant="outline"
        class="text-[11px] h-4 py-0 px-1.5 shrink-0"
      >
        {{ call.status }}
      </Badge>
      <span v-if="index !== undefined" class="text-[11px] font-mono text-muted-foreground shrink-0">
        #{{ index + 1 }}
      </span>
    </button>

    <!-- Body -->
    <div v-if="isExpanded" class="px-3 pb-3 pt-1 space-y-2.5 border-t border-border/25">
      <!-- Inline search query for web_search -->
      <div v-if="searchQuery" class="text-xs font-mono text-muted-foreground/90 pt-2">
        <span class="text-muted-foreground">{{ t("logs.query") }}: </span>
        <span class="text-foreground/90">"{{ searchQuery }}"</span>
      </div>

      <!-- Arguments -->
      <div v-if="hasArguments" class="space-y-1.5">
        <div class="flex items-center justify-between">
          <span class="text-[11px] font-semibold text-muted-foreground uppercase tracking-wider">
            {{ t("logs.toolArguments") }}
          </span>
          <span v-if="isOversized" class="text-[11px] font-mono text-status-warning">
            {{ formatBytes(argsByteSize) }}
          </span>
        </div>
        <JsonViewer
          :data="parsedArguments"
          :deep="2"
          :max-height="isOversized ? 'max-h-[400px]' : 'max-h-72'"
          flat
        />
      </div>
      <div
        v-else-if="call.arguments && !hasArguments"
        class="text-[11px] text-muted-foreground italic pt-1"
      >
        {{ call.arguments || t("logs.noArguments") }}
      </div>

      <!-- Result -->
      <div v-if="hasResult && result" class="space-y-1.5 pt-2 border-t border-border/25">
        <div class="flex items-center justify-between">
          <span
            class="text-[11px] font-semibold text-muted-foreground uppercase tracking-wider flex items-center gap-1.5"
          >
            <ArrowRight class="size-3" />
            {{ t("logs.toolResult") }}
          </span>
          <div class="flex items-center gap-2">
            <Badge
              v-if="result.isError"
              variant="outline"
              class="text-[11px] h-4 py-0 px-1.5 border-status-error/30 text-status-error"
            >
              {{ t("logs.toolResultError") }}
            </Badge>
            <span v-if="resultIsOversized" class="text-[11px] font-mono text-status-warning">
              {{ formatBytes(resultByteSize) }}
            </span>
          </div>
        </div>
        <JsonViewer
          :data="parsedResult"
          :deep="2"
          :max-height="resultIsOversized ? 'max-h-[400px]' : 'max-h-72'"
          flat
        />
      </div>
    </div>
  </div>
</template>
