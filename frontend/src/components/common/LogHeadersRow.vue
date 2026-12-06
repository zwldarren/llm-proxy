<script setup lang="ts">
/**
 * Collapsible HTTP headers row for the Formatted Logs I/O view.
 *
 * Surfaces request/response headers directly in formatted mode as a compact,
 * collapsed-by-default hairline row so operators do not have to switch the
 * entire column to Raw mode just to inspect headers like x-request-id,
 * content-type, or rate-limit metadata.
 */
import { Check, Copy, List } from "@lucide/vue";
import { useClipboard } from "@vueuse/core";
import { computed, ref, watch } from "vue";
import { useI18n } from "vue-i18n";
import LogCollapsibleRow from "@/components/common/LogCollapsibleRow.vue";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";

const props = defineProps<{
  title: string;
  headers: Record<string, unknown> | null | undefined;
  /** Resets open state when switching logs. */
  resetKey?: string | number;
}>();

const { t } = useI18n();
const open = ref(false);

watch(
  () => props.resetKey ?? props.headers,
  () => {
    open.value = false;
  }
);

interface HeaderEntry {
  key: string;
  value: string;
}

const entries = computed<HeaderEntry[]>(() => {
  if (!props.headers || typeof props.headers !== "object") return [];
  return Object.entries(props.headers)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([key, raw]) => ({
      key,
      value:
        typeof raw === "string"
          ? raw
          : Array.isArray(raw)
            ? raw.map((item) => (typeof item === "string" ? item : JSON.stringify(item))).join(", ")
            : raw == null
              ? ""
              : JSON.stringify(raw),
    }));
});

const { copy: copyText } = useClipboard({ legacy: true });
const copiedKey = ref<string | null>(null);
const copiedAll = ref(false);

async function copyValue(key: string, value: string) {
  try {
    await copyText(value);
    copiedKey.value = key;
    window.setTimeout(() => {
      if (copiedKey.value === key) copiedKey.value = null;
    }, 1500);
  } catch {
    // Ignore clipboard rejection in restricted contexts.
  }
}

async function copyAllHeaders() {
  if (!props.headers) return;
  try {
    await copyText(JSON.stringify(props.headers, null, 2));
    copiedAll.value = true;
    window.setTimeout(() => {
      copiedAll.value = false;
    }, 1500);
  } catch {
    // Ignore clipboard rejection in restricted contexts.
  }
}
</script>

<template>
  <LogCollapsibleRow
    v-if="entries.length > 0"
    :open="open"
    card-class="bg-transparent border-y border-border/50 rounded-none"
    button-class="w-full flex items-center gap-2 px-3 py-2 text-left hover:bg-muted/20 transition-colors cursor-pointer"
    chevron-class="text-muted-foreground/60"
    content-class="border-t border-border/25"
    @toggle="open = !open"
  >
    <template #header>
      <List class="size-3.5 text-muted-foreground shrink-0" />
      <span class="text-[11px] font-semibold text-muted-foreground uppercase tracking-wider">
        {{ title }}
      </span>
      <span class="text-[11px] font-mono text-muted-foreground tabular-nums">
        ({{ entries.length }})
      </span>
    </template>

    <div class="max-h-60 overflow-y-auto scrollbar-thin divide-y divide-border/25">
      <div class="flex items-center justify-end px-3 py-1 bg-muted/15">
        <button
          type="button"
          class="inline-flex items-center gap-1 text-[11px] font-medium text-muted-foreground hover:text-foreground transition-colors cursor-pointer rounded-sm px-1.5 py-0.5 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring/50"
          @click="copyAllHeaders"
        >
          <Check v-if="copiedAll" class="size-3 text-status-success" />
          <Copy v-else class="size-3" />
          <span>{{ copiedAll ? t("common.copied") : t("common.copy") }}</span>
        </button>
      </div>
      <div
        v-for="entry in entries"
        :key="entry.key"
        class="group/hdr flex items-start gap-3 px-3 py-1.5 text-[11px] font-mono hover:bg-muted/15 transition-colors"
      >
        <span class="text-muted-foreground font-medium shrink-0 w-36 sm:w-44 break-words">
          {{ entry.key }}
        </span>
        <span
          class="text-foreground/90 flex-1 min-w-0 break-words [overflow-wrap:anywhere] leading-relaxed"
        >
          {{ entry.value || "—" }}
        </span>
        <Tooltip>
          <TooltipTrigger as-child>
            <button
              type="button"
              class="inline-flex size-5 items-center justify-center rounded text-muted-foreground hover:text-foreground opacity-100 sm:opacity-0 sm:group-hover/hdr:opacity-100 sm:group-focus-within/hdr:opacity-100 transition-opacity shrink-0 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50"
              :aria-label="
                copiedKey === entry.key
                  ? `${entry.key}: ${t('common.copied')}`
                  : `${entry.key}: ${t('common.copy')}`
              "
              @click="copyValue(entry.key, entry.value)"
            >
              <Check v-if="copiedKey === entry.key" class="size-3 text-status-success" />
              <Copy v-else class="size-3" />
            </button>
          </TooltipTrigger>
          <TooltipContent>{{
            copiedKey === entry.key ? t("common.copied") : t("common.copy")
          }}</TooltipContent>
        </Tooltip>
      </div>
    </div>
  </LogCollapsibleRow>
</template>
