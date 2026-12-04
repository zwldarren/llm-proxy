<script setup lang="ts">
import {
  ArrowRight,
  Boxes,
  Check,
  Copy,
  KeyRound,
  Loader2,
  RefreshCw,
  Send,
  Server,
  Terminal,
} from "@lucide/vue";
import { useClipboard } from "@vueuse/core";
import { computed } from "vue";
import { useI18n } from "vue-i18n";
import { RouterLink } from "vue-router";
import { Button } from "@/components/ui/button";

interface Props {
  providers: number;
  models: number;
  apiKeys: number;
  /** A mapped model name for the sample request; null until one exists. */
  sampleModel: string | null;
  loading: boolean;
  error: string | null;
}

const props = defineProps<Props>();

const emit = defineEmits<{
  refresh: [];
  dismiss: [];
}>();

const { t } = useI18n();
const { copy, copied } = useClipboard({ legacy: true });

interface SetupStep {
  key: "provider" | "model" | "apiKey" | "request";
  icon: typeof Server;
  titleKey: string;
  descriptionKey: string;
  done: boolean;
  countKey?: string;
  count?: number;
  actionKey?: string;
  to?: string;
}
const apiKeyReady = computed(() => props.apiKeys > 0);
const prerequisitesDone = computed(
  () => props.providers > 0 && props.models > 0 && apiKeyReady.value
);

const steps = computed<SetupStep[]>(() => [
  {
    key: "provider",
    icon: Server,
    titleKey: "home.setup.providerTitle",
    descriptionKey: "home.setup.providerDescription",
    done: props.providers > 0,
    countKey: "home.setup.providerCount",
    count: props.providers,
    actionKey: "home.setup.providerAction",
    to: "/config/providers",
  },
  {
    key: "model",
    icon: Boxes,
    titleKey: "home.setup.modelTitle",
    descriptionKey: "home.setup.modelDescription",
    done: props.models > 0,
    countKey: "home.setup.modelCount",
    count: props.models,
    actionKey: "home.setup.modelAction",
    to: "/models",
  },
  {
    key: "apiKey",
    icon: KeyRound,
    titleKey: "home.setup.apiKeyTitle",
    descriptionKey: "home.setup.apiKeyDescription",
    done: apiKeyReady.value,
    countKey: "home.setup.apiKeyCount",
    count: props.apiKeys,
    actionKey: "home.setup.apiKeyAction",
    to: "/config/api-keys",
  },
  {
    key: "request",
    icon: Send,
    titleKey: "home.setup.requestTitle",
    descriptionKey: "home.setup.requestDescription",
    done: false,
  },
]);

const sampleRequest = computed(() => {
  const origin = typeof window === "undefined" ? "http://localhost:8080" : window.location.origin;
  const model = props.sampleModel ?? "<model>";
  return [
    `curl ${origin}/v1/chat/completions \\`,
    `  -H "Authorization: Bearer $LLM_PROXY_KEY" \\`,
    `  -H "Content-Type: application/json" \\`,
    `  -d '{"model":"${model}","messages":[{"role":"user","content":"Hello"}]}'`,
  ].join("\n");
});

async function copyRequest() {
  await copy(sampleRequest.value);
}
</script>

<template>
  <div class="config-scroll">
    <div class="mx-auto w-full max-w-3xl px-4 py-6 sm:px-6">
      <section class="flight-card overflow-hidden" :aria-label="t('home.setup.title')">
        <header class="flex items-start gap-3 border-b border-border/55 px-5 py-4">
          <div
            class="flex size-9 shrink-0 items-center justify-center rounded-lg bg-primary/12 text-primary"
            aria-hidden="true"
          >
            <Terminal class="size-4.5" />
          </div>
          <div class="min-w-0">
            <h2 class="text-sm font-semibold tracking-tight text-foreground">
              {{ t("home.setup.title") }}
            </h2>
            <p class="mt-0.5 text-xs leading-normal text-muted-foreground">
              {{ t("home.setup.description") }}
            </p>
          </div>
        </header>

        <ol class="divide-y divide-border/60">
          <li
            v-for="(step, index) in steps"
            :key="step.key"
            class="grid grid-cols-[auto_minmax(0,1fr)] gap-x-3.5 gap-y-2 px-5 py-4 sm:grid-cols-[auto_minmax(0,1fr)_auto] sm:items-start sm:gap-x-5"
          >
            <div class="col-start-1 row-start-1 shrink-0">
              <span
                class="flex size-7 items-center justify-center rounded-full border text-[11px] font-semibold font-mono tabular-nums"
                :class="
                  step.done
                    ? 'border-status-success/30 bg-status-success/15 text-status-success'
                    : 'border-border bg-muted text-muted-foreground'
                "
                aria-hidden="true"
              >
                <Check v-if="step.done" class="size-3.5" />
                <template v-else>{{ index + 1 }}</template>
              </span>
            </div>

            <div class="col-start-2 row-start-1 min-w-0">
              <p class="flex flex-wrap items-center gap-x-2 gap-y-1">
                <span class="text-sm font-semibold text-foreground">{{ t(step.titleKey) }}</span>
                <span
                  v-if="step.done && step.countKey && step.count"
                  class="text-[11px] text-muted-foreground"
                >
                  {{ t(step.countKey, { count: step.count }) }}
                </span>
                <span v-if="step.done" class="sr-only">{{ t("home.setup.done") }}</span>
              </p>
              <p class="mt-0.5 text-xs leading-normal text-muted-foreground">
                {{ t(step.descriptionKey) }}
              </p>

              <!-- The sample request only makes sense once the first three
                   steps hold, so it appears with step four. -->
              <div v-if="step.key === 'request' && prerequisitesDone" class="mt-3">
                <div class="overflow-hidden rounded-lg border border-code-border bg-code-bg">
                  <div
                    class="flex items-center justify-between border-b border-code-border bg-code-header-bg px-3 py-1.5"
                  >
                    <span
                      class="font-mono text-[10px] uppercase tracking-wider text-muted-foreground"
                      >curl</span
                    >
                    <Button
                      variant="ghost"
                      size="icon"
                      class="size-7 text-muted-foreground hover:bg-muted/50 hover:text-foreground"
                      :aria-label="copied ? t('common.copied') : t('home.setup.copyRequest')"
                      @click="copyRequest"
                    >
                      <Check v-if="copied" class="size-3.5 text-status-success" />
                      <Copy v-else class="size-3.5" />
                    </Button>
                  </div>
                  <pre
                    class="overflow-x-auto p-3 font-mono text-[11px] leading-relaxed text-foreground/90"
                    >{{ sampleRequest }}</pre>
                </div>
              </div>
            </div>

            <div class="col-start-2 row-start-2 flex items-center sm:col-start-3 sm:row-start-1">
              <Button
                v-if="step.to"
                as-child
                :variant="step.done ? 'outline' : 'default'"
                size="sm"
                class="h-8 text-xs"
              >
                <RouterLink :to="step.to">
                  {{ step.done ? t("common.manage") : t(step.actionKey ?? "") }}
                  <ArrowRight class="size-3.5" aria-hidden="true" />
                </RouterLink>
              </Button>
              <span v-else-if="!prerequisitesDone" class="text-[11px] text-muted-foreground">
                {{ t("home.setup.requestLocked") }}
              </span>
            </div>
          </li>
        </ol>

        <footer
          class="flex flex-wrap items-center justify-between gap-2 border-t border-border/55 px-5 py-3"
        >
          <Button
            variant="ghost"
            size="sm"
            class="h-8 text-xs text-muted-foreground"
            :disabled="loading"
            @click="emit('refresh')"
          >
            <Loader2 v-if="loading" class="size-3.5 animate-spin" />
            <RefreshCw v-else class="size-3.5" />
            {{ t("home.setup.checkAgain") }}
          </Button>
          <div class="flex items-center gap-3">
            <p v-if="error" role="alert" class="text-xs text-status-error">{{ error }}</p>
            <Button
              variant="ghost"
              size="sm"
              class="h-8 text-xs text-muted-foreground"
              @click="emit('dismiss')"
            >
              {{ t("home.setup.viewDashboard") }}
            </Button>
          </div>
        </footer>
      </section>
    </div>
  </div>
</template>
