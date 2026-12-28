<script setup lang="ts">
import { AlertCircle, ChevronDown, Settings2, Trash2 } from "@lucide/vue";
import { useElementSize } from "@vueuse/core";
import { computed, nextTick, onMounted, ref, watch } from "vue";
import { useI18n } from "vue-i18n";
import { useRoute, useRouter } from "vue-router";
import { toast } from "vue-sonner";
import AppLayout from "@/components/layout/AppLayout.vue";
import LoadingState from "@/components/common/LoadingState.vue";
import PageHeader from "@/components/common/PageHeader.vue";
import NumberStepper from "@/components/settings/NumberStepper.vue";
import ServerLogsSection from "@/components/settings/sections/ServerLogsSection.vue";
import WebSearchSection from "@/components/settings/sections/WebSearchSection.vue";
import RequestPolicySection from "@/components/settings/sections/RequestPolicySection.vue";
import SmartRoutingSection from "@/components/settings/sections/SmartRoutingSection.vue";
import ProviderSelectionSection from "@/components/settings/sections/ProviderSelectionSection.vue";
import ResilienceSection from "@/components/settings/sections/ResilienceSection.vue";
import SecuritySection from "@/components/settings/sections/SecuritySection.vue";
import KeepaliveSection from "@/components/settings/sections/KeepaliveSection.vue";
import RateLimitsSection from "@/components/settings/sections/RateLimitsSection.vue";
import CorsSection from "@/components/settings/sections/CorsSection.vue";
import CircuitBreakerSection from "@/components/settings/sections/CircuitBreakerSection.vue";
import McpSecuritySection from "@/components/settings/sections/McpSecuritySection.vue";
import AboutSection from "@/components/settings/sections/AboutSection.vue";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import SettingsDirectory from "@/components/settings/SettingsDirectory.vue";
import { resolveTopic, type SettingsTopic } from "@/components/settings/topics";
import { Dialog, DialogContent, DialogTitle } from "@/components/ui/dialog";
import {
  AlertDialog,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";

import { useSettingAutoSave } from "@/composables/useSettingAutoSave";
import { useSettingsStore } from "@/stores/settings";
import { logsApi, type CleanupResult } from "@/services/api/logs";
import { flashAnchorTarget } from "@/utils/scroll";
import {
  configApi,
  mcpSecurityApi,
  requestPolicyApi,
  smartRoutingApi,
  webSearchApi,
  resilienceApi,
  securityApi,
  keepaliveApi,
  providerSelectionApi,
  rateLimitsApi,
  corsApi,
  circuitBreakerApi,
} from "@/services/api/config";
import type {
  CorsConfig,
  KeepaliveConfig,
  LoggingConfig,
  McpSecurityPolicyConfig,
  RateLimitsConfig,
  RequestPolicyConfig,
  ProviderSelectionConfig,
  SecurityConfig,
  SmartRoutingConfig,
  WebSearchConfig,
  ResilienceConfig,
  CircuitBreakerListResponse,
} from "@/types/schemas";
import {
  DEFAULT_LOGGING,
  DEFAULT_WEB_SEARCH,
  DEFAULT_SMART_ROUTING,
  DEFAULT_REQUEST_POLICY,
  DEFAULT_MCP_SECURITY,
  DEFAULT_RESILIENCE,
  DEFAULT_SECURITY,
  DEFAULT_KEEPALIVE,
  DEFAULT_PROVIDER_SELECTION,
  DEFAULT_RATE_LIMITS,
  DEFAULT_CORS,
} from "@/constants/defaults";

const { t } = useI18n();
const settingsStore = useSettingsStore();
const route = useRoute();
const router = useRouter();

const workspace = ref<HTMLElement | null>(null);
const content = ref<HTMLElement | null>(null);
const { width } = useElementSize(workspace);
const wide = computed(() => width.value >= 960);
const active = computed(() => resolveTopic(route.hash, route.query.tab));
const pickerOpen = ref(false);
let selectedField: HTMLElement | undefined;
let picking = false;
let pickerTrigger: HTMLElement | null = null;

function openPicker(event: MouseEvent) {
  pickerTrigger = event.currentTarget as HTMLElement;
  pickerOpen.value = true;
}

function focusTopic() {
  const pane = content.value;
  if (!pane) return;
  const section = pane.querySelector<HTMLElement>(`#${active.value.id}`);
  let field = selectedField;
  selectedField = undefined;
  pane.scrollTop = 0;
  // Navigate to the controlling switch without enabling a feature as a side effect.
  if (field?.closest("[inert]")) {
    const previous = Array.from(
      section?.querySelectorAll<HTMLElement>("[data-setting-title]") ?? []
    );
    field = previous
      .slice(0, previous.indexOf(field))
      .reverse()
      .find((row) => !row.closest("[inert]") && row.querySelector('[role="switch"]'));
  }
  if (field && section?.contains(field)) {
    field.focus({ preventScroll: true });
    field.scrollIntoView({ block: "nearest" });
    flashAnchorTarget(field);
  } else {
    section?.querySelector("h2")?.focus({ preventScroll: true });
  }
}

watch(
  [active, content],
  ([, pane], [, previousPane]) => {
    if (pane && (previousPane || route.hash) && !picking) focusTopic();
  },
  { flush: "post" }
);

async function selectTopic(topic: SettingsTopic, field?: HTMLElement) {
  picking = true;
  selectedField = field;
  await router.push({ hash: `#${topic.id}`, query: { ...route.query, tab: undefined } });
  await nextTick();
  if (pickerOpen.value) {
    pickerOpen.value = false;
  } else {
    picking = false;
    focusTopic();
  }
}

function onPickerClose(event: Event) {
  event.preventDefault();
  // The dialog's background stays inert until Vue runs the directive's unmount hook.
  void nextTick(() => {
    if (picking) focusTopic();
    else pickerTrigger?.focus();
    picking = false;
    pickerTrigger = null;
  });
}

// Show loading spinner only when we have no cached data at all.
// A failed first load gets an explicit retry state instead of a permanent spinner.
const settingsLoadFailed = ref(false);
const showLoadingSpinner = computed(() => !settingsLoadFailed.value && !settingsStore.hasCache());

async function loadSettings() {
  settingsLoadFailed.value = false;
  try {
    await settingsStore.fetchAll();
    initializeAutoSaveFromStore();
  } catch (e) {
    console.error("Failed to fetch settings", e);
    settingsLoadFailed.value = true;
  }
}

const webSearchAutoSave = useSettingAutoSave<WebSearchConfig>(DEFAULT_WEB_SEARCH, (val) =>
  webSearchApi.updateConfig(val).then((r) => {
    settingsStore.updateWebSearchCache(r);
    return r;
  })
);

const loggingAutoSave = useSettingAutoSave<LoggingConfig>(DEFAULT_LOGGING, (val) =>
  configApi.updateLoggingConfig(val).then((r) => {
    settingsStore.updateLoggingCache(r);
    return r;
  })
);

const smartRoutingAutoSave = useSettingAutoSave<SmartRoutingConfig>(DEFAULT_SMART_ROUTING, (val) =>
  smartRoutingApi.updateConfig(val).then((r) => {
    settingsStore.updateSmartRoutingCache(r);
    return r;
  })
);

const providerSelectionAutoSave = useSettingAutoSave<ProviderSelectionConfig>(
  DEFAULT_PROVIDER_SELECTION,
  (val) =>
    providerSelectionApi.updateConfig(val).then((r) => {
      settingsStore.updateProviderSelectionCache(r);
      return r;
    })
);

const requestPolicyAutoSave = useSettingAutoSave<RequestPolicyConfig>(
  DEFAULT_REQUEST_POLICY,
  (val) =>
    requestPolicyApi.updateConfig(val).then((r) => {
      settingsStore.updateRequestPolicyCache(r);
      return r;
    })
);

const mcpSecurityAutoSave = useSettingAutoSave<McpSecurityPolicyConfig>(
  DEFAULT_MCP_SECURITY,
  (val) =>
    mcpSecurityApi.updateConfig(val).then((r) => {
      settingsStore.updateMcpSecurityCache(r);
      return r;
    })
);

const resilienceAutoSave = useSettingAutoSave<ResilienceConfig>(DEFAULT_RESILIENCE, (val) =>
  resilienceApi.updateConfig(val).then((r) => {
    settingsStore.updateResilienceCache(r);
    return r;
  })
);

const securityAutoSave = useSettingAutoSave<SecurityConfig>(DEFAULT_SECURITY, (val) =>
  securityApi.updateConfig(val).then((r) => {
    settingsStore.updateSecurityCache(r);
    return r;
  })
);

const keepaliveAutoSave = useSettingAutoSave<KeepaliveConfig>(DEFAULT_KEEPALIVE, (val) =>
  keepaliveApi.updateConfig(val).then((r) => {
    settingsStore.updateKeepaliveCache(r);
    return r;
  })
);

const rateLimitsAutoSave = useSettingAutoSave<RateLimitsConfig>(DEFAULT_RATE_LIMITS, (val) =>
  rateLimitsApi.updateConfig({ limits: val.limits }).then((r) => {
    settingsStore.updateRateLimitsCache(r);
    return r;
  })
);

const corsAutoSave = useSettingAutoSave<CorsConfig>(DEFAULT_CORS, (val) =>
  corsApi.updateConfig({ origins: val.origins }).then((r) => {
    settingsStore.updateCorsCache(r);
    return r;
  })
);

// Logging and resilience each span two topics, but the server saves one document.
const saves = [
  {
    label: "settings.serverLogs",
    related: "smartRouting.routingDiagnostics",
    draft: loggingAutoSave,
  },
  { label: "settings.webSearch", draft: webSearchAutoSave },
  { label: "mcpSecurity.title", draft: mcpSecurityAutoSave },
  { label: "requestPolicy.title", draft: requestPolicyAutoSave },
  { label: "smartRouting.title", draft: smartRoutingAutoSave },
  { label: "providerSelection.title", draft: providerSelectionAutoSave },
  { label: "resilience.title", related: "circuitBreaker.title", draft: resilienceAutoSave },
  { label: "keepalive.title", draft: keepaliveAutoSave },
  { label: "security.title", draft: securityAutoSave },
  { label: "rateLimits.title", draft: rateLimitsAutoSave },
  { label: "cors.title", draft: corsAutoSave },
];
const failures = computed(() => saves.filter(({ draft }) => draft.error.value));
const saving = computed(() =>
  saves.some(({ draft }) => draft.pending.value || (draft.dirty.value && !draft.error.value))
);
const circuitStates = ref<CircuitBreakerListResponse | null>(null);
const loadingCircuits = ref(false);
const resettingCircuits = ref(false);

async function loadCircuitStates() {
  if (loadingCircuits.value) return; // Guard against concurrent polling
  loadingCircuits.value = true;
  try {
    const statesRes = await circuitBreakerApi.listStates();
    circuitStates.value = statesRes;
    settingsStore.updateCircuitBreakerCache(statesRes);
  } catch (e) {
    console.error("Failed to load circuit breaker states:", e);
  } finally {
    loadingCircuits.value = false;
  }
}

async function resetAllCircuits() {
  resettingCircuits.value = true;
  try {
    await circuitBreakerApi.resetAll();
    toast.success(t("circuitBreaker.resetSuccess"));
    await loadCircuitStates();
  } catch (e) {
    console.error("Failed to reset circuit breakers:", e);
    toast.error(t("circuitBreaker.resetError"));
  } finally {
    resettingCircuits.value = false;
  }
}

async function resetOneCircuit(key: string) {
  try {
    await circuitBreakerApi.resetOne(key);
    toast.success(t("circuitBreaker.resetOneSuccess", { key }));
    await loadCircuitStates();
  } catch (e) {
    console.error("Failed to reset circuit breaker:", e);
    toast.error(t("circuitBreaker.resetError"));
  }
}

// ── MCP security reset ──────────────────────────────────────────────

const showMcpResetDialog = ref(false);

async function confirmMcpResetDefaults() {
  mcpSecurityAutoSave.state.value = structuredClone(DEFAULT_MCP_SECURITY);
  const saved = await mcpSecurityAutoSave.save();
  showMcpResetDialog.value = false;
  if (saved) toast.success(t("mcpSecurity.resetSuccess"));
}

// ── Cleanup dialog ─────────────────────────────────────────────────

const showCleanupDialog = ref(false);
const cleanupDays = ref<number | null>(null);
const purgeAllLogs = ref(false);
const isCleaningLogs = ref(false);
const cleanupResult = ref<CleanupResult | null>(null);

const openCleanupDialog = () => {
  cleanupDays.value = null;
  purgeAllLogs.value = false;
  cleanupResult.value = null;
  showCleanupDialog.value = true;
};

const canConfirmCleanup = computed(
  () => purgeAllLogs.value || (cleanupDays.value !== null && cleanupDays.value >= 1)
);

const confirmCleanupLogs = async () => {
  if (!canConfirmCleanup.value) return;
  isCleaningLogs.value = true;
  try {
    const response = purgeAllLogs.value
      ? await logsApi.deleteAllLogs()
      : await logsApi.deleteOldLogs(cleanupDays.value ?? 0);
    cleanupResult.value = response;
    toast.success(t("settings.logsCleaned"), {
      description: t("settings.logsCleanedCount", {
        logs: response.deleted,
        usage: response.usage_deleted,
      }),
    });
    showCleanupDialog.value = false;
  } catch (e) {
    console.error("Failed to cleanup logs", e);
    toast.error(t("common.error"), {
      description: t("settings.logsCleanupFailed"),
    });
  } finally {
    isCleaningLogs.value = false;
  }
};

// ── Fetch on mount (cache-first: show cached data immediately, refresh in background) ──

// Initialize the auto-save instances from the store's current config. Reads
// happen before any background refresh so the displayed values reflect the
// cache (or the freshly fetched data on first visit).
function initializeAutoSaveFromStore() {
  const logging = settingsStore.loggingConfig;
  const webSearch = settingsStore.webSearchConfig;
  const smartRouting = settingsStore.smartRoutingConfig;
  const providerSelection = settingsStore.providerSelectionConfig;
  const requestPolicy = settingsStore.requestPolicyConfig;
  const mcpSecurity = settingsStore.mcpSecurityConfig;
  const security = settingsStore.securityConfig;
  const keepalive = settingsStore.keepaliveConfig;
  const rateLimits = settingsStore.rateLimitsConfig;
  const cors = settingsStore.corsConfig;
  const resilience = settingsStore.resilienceConfig;

  if (logging) {
    loggingAutoSave.initialize(logging);
  }
  if (webSearch) {
    webSearchAutoSave.initialize(webSearch);
  }
  if (smartRouting) {
    smartRoutingAutoSave.initialize(smartRouting);
  }
  if (providerSelection) {
    providerSelectionAutoSave.initialize(providerSelection);
  }
  if (requestPolicy) {
    requestPolicyAutoSave.initialize(requestPolicy);
  }
  if (mcpSecurity) {
    mcpSecurityAutoSave.initialize(mcpSecurity);
  }
  if (security) {
    securityAutoSave.initialize(security);
  }
  if (keepalive) {
    keepaliveAutoSave.initialize(keepalive);
  }
  if (rateLimits) {
    rateLimitsAutoSave.initialize(rateLimits);
  }
  if (cors) {
    corsAutoSave.initialize(cors);
  }
  if (resilience) {
    resilienceAutoSave.initialize(resilience);
  }
}

watch(
  () => active.value.id === "circuitBreaker",
  (visible, _, onCleanup) => {
    if (!visible) return;
    void loadCircuitStates();
    const timer = setInterval(loadCircuitStates, 10000);
    onCleanup(() => clearInterval(timer));
  },
  { immediate: true }
);

onMounted(async () => {
  // If we have cache, initialize auto-save with cached data and skip loading spinner
  if (settingsStore.hasCache()) {
    initializeAutoSaveFromStore();
    // Background refresh - updates cache, auto-save won't trigger because we update cache
    settingsStore.fetchAll();
    return;
  }

  // First visit: show loading spinner, fetch from API
  await loadSettings();
});
</script>

<template>
  <AppLayout layoutMode="full">
    <template #header>
      <header class="config-header-bar flex items-center gap-3 py-2 md:py-4">
        <div class="sr-only md:not-sr-only md:min-w-0 md:flex-1">
          <PageHeader
            :title="t('settings.title')"
            :description="t('settings.description')"
            :icon="Settings2"
          />
        </div>
        <Button
          v-if="!wide"
          variant="ghost"
          :disabled="!content"
          class="-ml-2 min-w-0 shrink px-2 md:ml-0"
          aria-haspopup="dialog"
          :aria-expanded="pickerOpen"
          :aria-label="t('settings.sections') + ': ' + t(active.label)"
          @click="openPicker"
        >
          <span class="truncate">{{ t(active.label) }}</span>
          <ChevronDown class="size-4 shrink-0" />
        </Button>
        <span
          v-if="content"
          role="status"
          class="ml-auto max-w-[40%] shrink-0 text-right text-xs text-muted-foreground"
          :class="failures.length > 0 && 'text-status-error'"
        >
          {{
            t(
              failures.length
                ? "settings.saveFailed"
                : saving
                  ? "settings.saving"
                  : "settings.autoSave"
            )
          }}
        </span>
      </header>
      <div
        v-if="failures.length"
        class="max-h-[35dvh] overflow-auto border-b border-status-error/30 bg-status-error/10 px-4 sm:px-6"
      >
        <div
          v-for="{ label, related, draft } in failures"
          :key="label"
          class="flex max-w-5xl flex-wrap items-center gap-3 py-3 text-sm"
        >
          <div role="alert" class="min-w-0 flex-auto basis-64 wrap-anywhere">
            <p class="text-status-error">{{ t(label) }}: {{ draft.error.value }}</p>
            <p v-if="related" class="mt-1 text-xs">
              {{ t("settings.sharedRecovery", { first: t(label), second: t(related) }) }}
            </p>
          </div>
          <Button variant="outline" size="sm" @click="draft.save()">{{
            t("settings.retrySave")
          }}</Button>
          <Button variant="ghost" size="sm" @click="draft.restore()">{{
            t("settings.restoreSaved")
          }}</Button>
        </div>
      </div>
    </template>
    <div ref="workspace" class="flex min-h-0 flex-1 gap-10 px-4 sm:px-6">
      <div
        v-if="settingsLoadFailed"
        class="mx-auto flex max-w-md flex-col items-center justify-center gap-4 text-center"
        role="alert"
      >
        <AlertCircle class="size-8 text-status-error" aria-hidden="true" />
        <p class="text-sm text-muted-foreground">{{ t("settings.fetchFailed") }}</p>
        <Button variant="outline" @click="loadSettings">{{ t("common.retry") }}</Button>
      </div>
      <LoadingState v-else-if="showLoadingSpinner" :show-text="false" />
      <template v-else>
        <SettingsDirectory
          v-if="wide"
          class="order-last my-6 w-64 shrink-0 border-l border-border/70 pl-6"
          :active="active"
          :content="content"
          @select="selectTopic"
        />
        <div ref="content" class="min-w-0 max-w-5xl flex-1 overflow-y-auto py-4 pb-16 md:pt-6">
          <!-- Keep local drafts mounted when following a link or switching topics. -->
          <div v-show="active.id === 'server'" id="server">
            <ServerLogsSection
              :auto-save="loggingAutoSave"
              :is-admin="true"
              @cleanup="openCleanupDialog"
            />
          </div>

          <div v-show="active.id === 'webSearch'" id="webSearch">
            <WebSearchSection
              :auto-save="webSearchAutoSave"
              :providers="settingsStore.webSearchProviders ?? []"
            />
          </div>

          <div v-show="active.id === 'mcpSecurity'" id="mcpSecurity">
            <McpSecuritySection
              :auto-save="mcpSecurityAutoSave"
              @reset-defaults="showMcpResetDialog = true"
            />
          </div>

          <div v-show="active.id === 'about'" id="about">
            <AboutSection />
          </div>

          <div v-show="active.id === 'requestPolicy'" id="requestPolicy">
            <RequestPolicySection :auto-save="requestPolicyAutoSave" />
          </div>

          <div v-show="active.id === 'smartRouting'" id="smartRouting">
            <SmartRoutingSection
              :auto-save="smartRoutingAutoSave"
              :logging-auto-save="loggingAutoSave"
            />
          </div>

          <div v-show="active.id === 'providerSelection'" id="providerSelection">
            <ProviderSelectionSection :auto-save="providerSelectionAutoSave" />
          </div>

          <div v-show="active.id === 'retryFallback'" id="retryFallback">
            <ResilienceSection :auto-save="resilienceAutoSave" />
          </div>

          <div v-show="active.id === 'circuitBreaker'" id="circuitBreaker">
            <CircuitBreakerSection
              :auto-save="resilienceAutoSave"
              :circuit-states="circuitStates"
              :loading="loadingCircuits"
              :resetting="resettingCircuits"
              @refresh="loadCircuitStates"
              @reset-all="resetAllCircuits"
              @reset-one="resetOneCircuit"
            />
          </div>

          <div v-show="active.id === 'keepalive'" id="keepalive">
            <KeepaliveSection :auto-save="keepaliveAutoSave" />
          </div>

          <div v-show="active.id === 'security'" id="security">
            <SecuritySection :auto-save="securityAutoSave" />
          </div>

          <div v-show="active.id === 'rateLimits'" id="rateLimits">
            <RateLimitsSection :auto-save="rateLimitsAutoSave" />
          </div>

          <div v-show="active.id === 'cors'" id="cors">
            <CorsSection :auto-save="corsAutoSave" />
          </div>
        </div>
      </template>
    </div>

    <Dialog v-model:open="pickerOpen">
      <DialogContent
        size="sm"
        scroll
        :aria-describedby="undefined"
        @close-auto-focus="onPickerClose"
      >
        <DialogTitle>{{ t("settings.sections") }}</DialogTitle>
        <SettingsDirectory :active="active" :content="content" @select="selectTopic" />
      </DialogContent>
    </Dialog>

    <!-- MCP Security Reset Dialog -->
    <AlertDialog v-model:open="showMcpResetDialog">
      <AlertDialogContent class="sm:max-w-md">
        <AlertDialogHeader>
          <AlertDialogTitle>{{ t("mcpSecurity.resetDefaultsTitle") }}</AlertDialogTitle>
          <AlertDialogDescription>
            {{ t("mcpSecurity.resetDefaultsDescription") }}
          </AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel>{{ t("common.cancel") }}</AlertDialogCancel>
          <Button
            variant="destructive"
            :disabled="mcpSecurityAutoSave.pending.value"
            @click="confirmMcpResetDefaults"
          >
            {{ t("mcpSecurity.resetDefaults") }}
          </Button>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>

    <!-- Cleanup Dialog -->
    <AlertDialog v-model:open="showCleanupDialog">
      <AlertDialogContent class="sm:max-w-md">
        <AlertDialogHeader>
          <AlertDialogTitle>{{ t("settings.cleanupLogsTitle") }}</AlertDialogTitle>
          <AlertDialogDescription>
            {{
              purgeAllLogs
                ? t("settings.deleteAllLogsWarning")
                : t("settings.cleanupLogsDescription")
            }}
          </AlertDialogDescription>
        </AlertDialogHeader>

        <div class="flex flex-col gap-4 py-4">
          <div class="flex items-start justify-between gap-4">
            <div class="flex flex-col gap-1">
              <Label for="cleanup-all" class="text-sm font-medium">
                {{ t("settings.deleteAllLogs") }}
              </Label>
              <p class="text-xs text-muted-foreground">
                {{ t("settings.deleteAllLogsDescription") }}
              </p>
            </div>
            <Switch
              id="cleanup-all"
              v-model="purgeAllLogs"
              :aria-label="t('settings.deleteAllLogs')"
            />
          </div>

          <div v-if="!purgeAllLogs" class="flex flex-col gap-2">
            <Label for="cleanup-days" class="text-sm font-medium">
              {{ t("settings.deleteLogsOlderThan") }}
            </Label>
            <NumberStepper
              id="cleanup-days"
              v-model="cleanupDays"
              :min="1"
              :suffix="t('settings.days')"
              placeholder="30"
              class="w-40"
            />
          </div>

          <p v-if="cleanupResult !== null" class="text-sm text-status-success">
            {{
              t("settings.logsCleanedCount", {
                logs: cleanupResult.deleted,
                usage: cleanupResult.usage_deleted,
              })
            }}
          </p>
        </div>

        <AlertDialogFooter>
          <AlertDialogCancel>{{ t("common.cancel") }}</AlertDialogCancel>
          <Button
            variant="destructive"
            :loading="isCleaningLogs"
            :disabled="isCleaningLogs || !canConfirmCleanup"
            @click="confirmCleanupLogs"
          >
            <Trash2 data-icon="inline-start" />
            {{ t("settings.confirmCleanup") }}
          </Button>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  </AppLayout>
</template>
