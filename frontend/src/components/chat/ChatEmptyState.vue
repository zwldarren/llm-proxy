<script setup lang="ts">
import { useI18n } from "vue-i18n";
import { computed } from "vue";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  ImageIcon,
  MessagesSquare,
  Terminal,
  Wrench,
} from "@lucide/vue";
import BrandMark from "@/components/common/BrandMark.vue";
import StatusBadge from "@/components/common/StatusBadge.vue";
import { getEndpointProfile } from "@/adapters/endpointProfiles";
import type { BrandIcon } from "@/utils/icons";

const { t } = useI18n();

const props = defineProps<{
  hasModel: boolean;
  /** Protocol endpoint the console will hit, e.g. "/v1/responses". */
  endpoint: string;
  /** Selected model id, shown as a brand chip beside the endpoint. */
  model?: string | null;
  /** Resolved mark for the selected model. */
  modelIcon?: BrandIcon | null;
}>();

const emit = defineEmits<{
  prompt: [text: string];
}>();

const endpointProfile = computed(() => getEndpointProfile(props.endpoint));

// Four tasks, each with its own glyph: a task console, not a grid of
// interchangeable cards. The prompt text is the product truth sent to the API.
const templates = [
  {
    key: "templateStreaming",
    descKey: "templateStreamingDesc",
    icon: Activity,
    text: "Stream a short paragraph about how proxies handle backpressure, token by token.",
  },
  {
    key: "templateToolCall",
    descKey: "templateToolCallDesc",
    icon: Wrench,
    text: "Call a function `get_weather(city)` and return the result as JSON.",
  },
  {
    key: "templateVision",
    descKey: "templateVisionDesc",
    icon: ImageIcon,
    text: "Describe the attached image and list any visible text.",
  },
  {
    key: "templateMultiTurn",
    descKey: "templateMultiTurnDesc",
    icon: MessagesSquare,
    text: "Remember my API key prefix across turns and recall it when I ask.",
  },
];
</script>

<template>
  <div class="w-full max-w-2xl mx-auto py-6 sm:py-10">
    <section class="flight-card overflow-hidden" aria-labelledby="chat-playground-heading">
      <!-- Console header: what this surface is, and what it will hit. -->
      <div class="flex flex-wrap items-center gap-x-3 gap-y-2 border-b border-border/55 px-4 py-3">
        <div class="flex min-w-0 items-center gap-2.5">
          <div class="icon-container icon-container-sm" aria-hidden="true">
            <Terminal class="w-4 h-4 text-primary" />
          </div>
          <div class="min-w-0">
            <h2 id="chat-playground-heading" class="text-sm font-semibold text-foreground">
              {{ t("chat.playground") }}
            </h2>
            <p class="text-[11px] text-muted-foreground">
              {{ t("chat.apiConsoleSubtitle") }}
            </p>
          </div>
        </div>

        <div class="ms-auto flex min-w-0 flex-wrap items-center gap-1.5">
          <span
            v-if="model"
            class="flex min-w-0 items-center gap-1.5 rounded-md border border-border/55 bg-muted/20 px-2 py-1 font-mono text-[11px] text-foreground/85"
          >
            <BrandMark size="xs" :icon="modelIcon ?? null" :label="model" />
            <span class="max-w-40 truncate">{{ model }}</span>
          </span>
          <span
            v-else
            class="flex items-center gap-1.5 rounded-md border border-status-warning/30 bg-status-warning/10 px-2 py-1 text-[11px] font-medium text-status-warning"
          >
            <AlertTriangle class="w-3 h-3 shrink-0" aria-hidden="true" />
            {{ t("chat.modelRequired") }}
          </span>

          <span class="flex min-w-0 items-center gap-1.5">
            <StatusBadge variant="http" http-method="POST" class="font-mono text-[10px]">
              POST
            </StatusBadge>
            <code
              class="max-w-44 truncate rounded-md border border-border/55 bg-muted/20 px-2 py-1 font-mono text-[11px] text-foreground/85"
              >{{ endpoint }}</code
            >
          </span>
        </div>
      </div>

      <!-- Protocol rail: how the endpoint speaks. It reads as one sentence
           and wraps at any width instead of truncating. -->
      <div
        class="border-b border-border/45 bg-muted/15 px-4 py-2 text-[11px] leading-relaxed text-muted-foreground"
      >
        <span class="font-medium text-foreground/85">{{ t(endpointProfile.labelKey) }}</span>
        <span class="mx-1 text-muted-foreground/40" aria-hidden="true">·</span>
        <span>{{ t(endpointProfile.hintKey) }}</span>
      </div>

      <!-- Task list: four concrete request shapes, one row each. -->
      <ol v-if="hasModel" class="divide-y divide-border/40">
        <li v-for="tpl in templates" :key="tpl.key">
          <button
            type="button"
            class="group/tpl flex w-full touch-target items-center gap-3 px-4 py-2.5 max-sm:min-h-11 text-left transition-colors hover:bg-muted/20 focus-visible:bg-muted/25 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring/50"
            @click="emit('prompt', tpl.text)"
          >
            <span
              class="flex size-7 shrink-0 items-center justify-center rounded-lg bg-muted/50 text-muted-foreground transition-colors group-hover/tpl:bg-primary/12 group-hover/tpl:text-primary"
              aria-hidden="true"
            >
              <component :is="tpl.icon" class="size-3.5" />
            </span>
            <span class="min-w-0 flex-1">
              <span class="block text-[13px] font-medium text-foreground">
                {{ t(`chat.${tpl.key}`) }}
              </span>
              <span class="block text-[11px] text-muted-foreground">
                {{ t(`chat.${tpl.descKey}`) }}
              </span>
            </span>
            <span
              class="flex shrink-0 items-center gap-1 text-[11px] font-medium text-muted-foreground transition-colors group-hover/tpl:text-foreground"
            >
              <span class="hidden sm:inline">{{ t("chat.runTemplate") }}</span>
              <ArrowRight
                class="size-3.5 transition-transform group-hover/tpl:translate-x-0.5"
                aria-hidden="true"
              />
            </span>
          </button>
        </li>
      </ol>

      <!-- No model selected: the console is usable, it just cannot dispatch. -->
      <div v-else class="flex items-start gap-2.5 px-4 py-4">
        <AlertTriangle class="mt-px size-4 shrink-0 text-status-warning" aria-hidden="true" />
        <div class="min-w-0">
          <p class="text-xs font-medium text-status-warning">{{ t("chat.modelRequired") }}</p>
          <p class="mt-0.5 text-[11px] leading-relaxed text-muted-foreground">
            {{ t("chat.selectModelHelp") }}
          </p>
        </div>
      </div>
    </section>
  </div>
</template>
