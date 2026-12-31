<script setup lang="ts">
/**
 * Run inspector — modal Sheet showing the exact wire payload plus real run
 * telemetry for both Chat and Images. Uses the shared Sheet primitive so
 * Escape, focus trapping and focus return behave identically everywhere.
 */
import { Activity, AlertTriangle, Check, Code2, ExternalLink, Terminal } from "@lucide/vue";
import { computed, onUnmounted, ref } from "vue";
import { useClipboard } from "@vueuse/core";
import { useI18n } from "vue-i18n";
import { RouterLink } from "vue-router";
import JsonViewer from "@/components/common/JsonViewer.vue";
import StatusBadge from "@/components/common/StatusBadge.vue";
import { Button } from "@/components/ui/button";
import { Sheet, SheetContent, SheetHeader } from "@/components/ui/sheet";
import type { RunStatus } from "@/types/runs";
import { formatClock, formatLatency } from "@/utils/runs";
import { buildCurlSnippet, buildPythonSnippet } from "@/utils/chatCodeExport";

const props = withDefaults(
  defineProps<{
    open: boolean;
    /** 1-based run position, when the caller keeps a history. */
    runNumber?: number;
    status: RunStatus;
    endpoint: string;
    model: string;
    startedAt: number;
    latencyMs?: number;
    responseChars?: number;
    errorMessage?: string;
    /** Request id from x-request-id, linking this run to console request logs. */
    requestId?: string | null;
    /** Null when the run was restored from a previous session (stubs persist
     * telemetry only, never payloads). */
    payload: Record<string, unknown> | null;
    /** Additional telemetry rows (e.g. image size / quality / count). */
    extraRows?: { label: string; value: string }[];
  }>(),
  { extraRows: () => [], requestId: null }
);

const emit = defineEmits<{
  close: [];
}>();

const { t } = useI18n();

const isOpen = computed({
  get: () => props.open,
  set: (value: boolean) => {
    if (!value) emit("close");
  },
});

/** Strip undefined-valued keys just as JSON serialization does on the wire. */
const wirePayload = computed<Record<string, unknown> | null>(() => {
  if (!props.payload) return null;
  return JSON.parse(JSON.stringify(props.payload)) as Record<string, unknown>;
});

const { copy } = useClipboard({ legacy: true });
const copiedKind = ref<"curl" | "python" | null>(null);
let copiedTimer: ReturnType<typeof setTimeout> | null = null;

onUnmounted(() => {
  if (copiedTimer) clearTimeout(copiedTimer);
});

const copySnippet = async (kind: "curl" | "python") => {
  if (!wirePayload.value) return;
  const input = {
    baseUrl: typeof window !== "undefined" ? window.location.origin : "http://localhost:9911",
    endpoint: props.endpoint,
    payload: wirePayload.value,
  };
  const text = kind === "curl" ? buildCurlSnippet(input) : buildPythonSnippet(input);
  await copy(text);
  copiedKind.value = kind;
  if (copiedTimer) clearTimeout(copiedTimer);
  copiedTimer = setTimeout(() => {
    copiedKind.value = null;
  }, 2000);
};

const statusVariant = computed(() => {
  switch (props.status) {
    case "ok":
      return "success" as const;
    case "error":
      return "error" as const;
    case "stopped":
      return "warning" as const;
    default:
      return "unknown" as const;
  }
});

const statusLabel = computed(() => {
  switch (props.status) {
    case "ok":
      return t("playground.statusOk");
    case "error":
      return t("playground.statusError");
    case "stopped":
      return t("playground.statusStopped");
    default:
      return t("playground.statusStreaming");
  }
});
</script>

<template>
  <Sheet v-model:open="isOpen">
    <SheetContent side="right" size="sm" class="run-inspector-sheet">
      <SheetHeader
        :icon="Activity"
        :title="
          runNumber !== undefined
            ? t('playground.runNumber', { n: String(runNumber).padStart(2, '0') })
            : t('playground.inspector')
        "
      >
        <template #description>
          <div class="flex flex-wrap items-center gap-2">
            <StatusBadge variant="status" :status="statusVariant" live>
              {{ statusLabel }}
            </StatusBadge>
            <span class="font-mono text-xs">{{ endpoint }}</span>
          </div>
        </template>
      </SheetHeader>

      <div class="flex-1 overflow-y-auto p-4 sm:px-6 space-y-5">
        <dl class="space-y-2.5">
          <div class="flex items-center justify-between gap-3">
            <dt class="text-xs text-muted-foreground shrink-0">
              {{ t("playground.endpoint") }}
            </dt>
            <dd class="flex items-center gap-1.5 min-w-0">
              <StatusBadge variant="http" http-method="POST">POST</StatusBadge>
              <span class="text-code-xs text-foreground truncate" :title="endpoint">
                {{ endpoint }}
              </span>
            </dd>
          </div>
          <div class="flex items-center justify-between gap-3">
            <dt class="text-xs text-muted-foreground">{{ t("playground.model") }}</dt>
            <dd class="text-code-xs text-foreground truncate" :title="model">{{ model }}</dd>
          </div>
          <div class="flex items-center justify-between gap-3">
            <dt class="text-xs text-muted-foreground">{{ t("playground.started") }}</dt>
            <dd class="text-data-xs text-foreground">{{ formatClock(startedAt) }}</dd>
          </div>
          <div class="flex items-center justify-between gap-3">
            <dt class="text-xs text-muted-foreground">{{ t("playground.duration") }}</dt>
            <dd class="text-data-xs text-foreground">{{ formatLatency(latencyMs) }}</dd>
          </div>
          <div v-if="responseChars !== undefined" class="flex items-center justify-between gap-3">
            <dt class="text-xs text-muted-foreground">{{ t("playground.responseSize") }}</dt>
            <dd class="text-data-xs text-foreground">
              {{ t("playground.chars", { n: responseChars }) }}
            </dd>
          </div>
          <div v-if="requestId" class="flex items-center justify-between gap-3">
            <dt class="text-xs text-muted-foreground shrink-0">
              {{ t("chat.requestIdLabel") }}
            </dt>
            <dd class="flex items-center gap-2 min-w-0">
              <span class="text-code-xs text-foreground truncate" :title="requestId">
                {{ requestId }}
              </span>
              <RouterLink
                :to="{ path: '/logs', query: { search: requestId } }"
                class="shrink-0 inline-flex items-center gap-1 text-xs text-primary-ink hover:underline underline-offset-2"
              >
                <ExternalLink class="size-3" aria-hidden="true" />
                {{ t("chat.viewInLogs") }}
              </RouterLink>
            </dd>
          </div>
          <div
            v-for="row in extraRows"
            :key="row.label"
            class="flex items-center justify-between gap-3"
          >
            <dt class="text-xs text-muted-foreground">{{ row.label }}</dt>
            <dd class="text-code-xs text-foreground truncate" :title="row.value">
              {{ row.value }}
            </dd>
          </div>
        </dl>

        <div
          v-if="status === 'error' && errorMessage"
          class="rounded-lg border border-status-error/30 bg-status-error/5 p-3 space-y-1.5"
          role="alert"
        >
          <div class="flex items-center gap-2 text-status-error">
            <AlertTriangle class="w-3.5 h-3.5 shrink-0" />
            <span class="text-xs font-medium">{{ t("playground.runFailed") }}</span>
          </div>
          <p class="text-code-xs text-status-error/90 break-words leading-relaxed">
            {{ errorMessage }}
          </p>
        </div>

        <div class="space-y-2">
          <span class="text-xs font-medium text-muted-foreground">
            {{ t("playground.requestPayload") }}
          </span>
          <JsonViewer v-if="wirePayload" :data="wirePayload" :deep="4" max-height="none" />
          <p v-else class="text-xs text-muted-foreground leading-relaxed">
            {{ t("playground.payloadNotRetained") }}
          </p>
        </div>

        <div v-if="wirePayload" class="space-y-2 pt-2 border-t border-border/50">
          <div class="flex flex-wrap gap-2">
            <Button
              variant="outline"
              size="sm"
              class="h-8 flex-1 text-xs"
              @click="copySnippet('curl')"
            >
              <Check v-if="copiedKind === 'curl'" class="w-3.5 h-3.5 mr-1 text-status-success" />
              <Terminal v-else class="w-3.5 h-3.5 mr-1" />
              {{ copiedKind === "curl" ? t("common.copied") : t("playground.copyCurl") }}
            </Button>
            <Button
              variant="outline"
              size="sm"
              class="h-8 flex-1 text-xs"
              @click="copySnippet('python')"
            >
              <Check v-if="copiedKind === 'python'" class="w-3.5 h-3.5 mr-1 text-status-success" />
              <Code2 v-else class="w-3.5 h-3.5 mr-1" />
              {{ copiedKind === "python" ? t("common.copied") : t("playground.copyPython") }}
            </Button>
          </div>
          <p class="text-xs text-muted-foreground leading-relaxed">
            {{ t("playground.exportKeyHint") }}
          </p>
        </div>
      </div>
    </SheetContent>
  </Sheet>
</template>
