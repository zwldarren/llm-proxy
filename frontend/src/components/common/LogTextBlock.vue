/** * Long-text block for the Logs I/O views. * * Text-node layout is O(chars), and log bodies can
carry multi-MB strings — * inserting one whole into the DOM freezes scrolling for hundreds of ms. *
This block slices the text at `maxChars` before it reaches the DOM and * offers copy-all /
expand-on-demand for the tail, so the page stays * responsive by default and stays honest on demand.
* * Typography/container classes are passed through via `class`; the shared *
pre-wrap/break-all/leading behaviour is baked in. */
<script setup lang="ts">
import { Check, Copy } from "@lucide/vue";
import { useClipboard } from "@vueuse/core";
import { computed, ref } from "vue";
import { useI18n } from "vue-i18n";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { formatCharCount } from "@/utils/logFormat";

const props = withDefaults(
  defineProps<{
    text: string;
    /** Slice length before truncation kicks in. */
    maxChars?: number;
    /** Show a quick-copy button on hover/focus. */
    copyable?: boolean;
  }>(),
  { maxChars: 100_000, copyable: true }
);

const { t } = useI18n();

defineOptions({ inheritAttrs: false });

const expanded = ref(false);
const { copy, copied } = useClipboard({
  source: () => props.text,
  legacy: true,
  copiedDuring: 1500,
});

const isTruncated = computed(() => props.text.length > props.maxChars);
const shown = computed(() =>
  isTruncated.value && !expanded.value ? props.text.slice(0, props.maxChars) : props.text
);

function copyAll() {
  // A failed copy leaves the inline state untouched.
  void copy().catch(() => {});
}
</script>

<template>
  <div class="relative group/text min-w-0">
    <div
      v-bind="$attrs"
      class="whitespace-pre-wrap break-words [overflow-wrap:anywhere] leading-relaxed"
    >
      {{ shown }}
    </div>
    <div
      v-if="copyable && text.length > 0 && !isTruncated"
      class="absolute top-0.5 right-0.5 opacity-100 sm:opacity-0 sm:group-hover/text:opacity-100 sm:group-focus-within/text:opacity-100 transition-opacity"
    >
      <Tooltip>
        <TooltipTrigger as-child>
          <button
            type="button"
            class="inline-flex size-7 items-center justify-center rounded-md border border-border/60 bg-card/90 backdrop-blur-xs text-muted-foreground hover:text-foreground hover:border-border transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50"
            :aria-label="copied ? t('common.copied') : t('common.copy')"
            @click.stop="copyAll"
          >
            <Check v-if="copied" class="size-3.5 text-status-success" />
            <Copy v-else class="size-3.5" />
          </button>
        </TooltipTrigger>
        <TooltipContent>{{ copied ? t("common.copied") : t("common.copy") }}</TooltipContent>
      </Tooltip>
    </div>
    <div v-if="isTruncated" class="mt-1.5 flex items-center gap-2 flex-wrap">
      <span class="text-[11px] font-mono text-muted-foreground">
        {{
          t("logs.textTruncated", {
            shown: formatCharCount(props.maxChars),
            total: formatCharCount(props.text.length),
          })
        }}
      </span>
      <button
        v-if="!expanded"
        type="button"
        class="inline-flex min-h-6 items-center rounded-sm text-[11px] font-medium text-muted-foreground hover:text-foreground transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring/50"
        @click="expanded = true"
      >
        {{ t("logs.showAllText") }}
      </button>
      <button
        type="button"
        class="inline-flex min-h-6 items-center rounded-sm text-[11px] font-medium transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring/50"
        :class="copied ? 'text-status-success' : 'text-muted-foreground hover:text-foreground'"
        @click="copyAll"
      >
        {{ copied ? t("common.copied") : t("common.copy") }}
      </button>
    </div>
  </div>
</template>
