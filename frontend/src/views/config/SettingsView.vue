<script setup lang="ts">
import {
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  LoaderCircle,
  Settings2,
  Trash2,
} from "@lucide/vue";
import { useElementSize } from "@vueuse/core";
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from "vue";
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
import { resolveTopic, topics, type SettingsTopic } from "@/components/settings/topics";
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
import { useAutoRefresh } from "@/composables/useAutoRefresh";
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
const activeId = ref<SettingsTopic["id"]>(resolveTopic(route.hash, route.query.tab).id);
const activeTopic = computed(
  () => topics.find((topic) => topic.id === activeId.value) ?? topics[0]
);
const pickerOpen = ref(false);
let selectedField: HTMLElement | undefined;
let selectedPickerTopic: SettingsTopic | null = null;
let picking = false;
let pickerTrigger: HTMLElement | null = null;
let internalRouteChange = false;
let initialScrollDone = false;
let programmaticScrollUntil = 0;

function prefersReducedMotion(): boolean {
  return (
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );
}

function scrollElementIntoView(target: HTMLElement, block: ScrollLogicalPosition) {
  const behavior: ScrollBehavior = prefersReducedMotion() ? "auto" : "smooth";
  try {
    target.scrollIntoView({ behavior, block });
  } catch {
    // Older test DOMs expose no scrollIntoView implementation.
  }
}

function jumpToTarget(topic: SettingsTopic, field?: HTMLElement, focus = true) {
  const pane = content.value;
  if (!pane) return;
  const section = pane.querySelector<HTMLElement>(`#${topic.id}`);
  if (!section) return;

  activeId.value = topic.id;
  programmaticScrollUntil = Date.now() + (prefersReducedMotion() ? 120 : 900);
  let targetField = field;
  // Never toggle a collapsed/inert feature on just because search matched inside it.
  if (targetField && section.contains(targetField) && targetField.closest("[inert]")) {
    const rows = Array.from(section.querySelectorAll<HTMLElement>("[data-setting-title]"));
    targetField = rows
      .slice(0, rows.indexOf(targetField))
      .reverse()
      .find((row) => !row.closest("[inert]") && row.querySelector('[role="switch"]'));
  }

  if (targetField && section.contains(targetField)) {
    scrollElementIntoView(targetField, "center");
    if (focus) targetField.focus({ preventScroll: true });
    flashAnchorTarget(targetField);
  } else {
    scrollElementIntoView(section, "start");
    if (focus) section.querySelector("h2")?.focus({ preventScroll: true });
    flashAnchorTarget(section);
  }
}

function updateActiveFromScroll() {
  const pane = content.value;
  if (!pane || Date.now() < programmaticScrollUntil) return;
  const entries = topics
    .map((topic) => ({ topic, el: pane.querySelector<HTMLElement>(`#${topic.id}`) }))
    .filter((entry): entry is { topic: SettingsTopic; el: HTMLElement } => Boolean(entry.el));
  if (!entries.length) return;

  const tops = entries.map((entry) => entry.el.getBoundingClientRect().top);
  // happy-dom reports identical zero rects for every block; keep the explicit selection.
  if (tops.every((top) => top === tops[0])) return;

  const anchorLine = pane.getBoundingClientRect().top + 96;
  let current = entries[0]!.topic;
  entries.forEach((entry, index) => {
    if (tops[index]! <= anchorLine) current = entry.topic;
  });
  if (
    pane.scrollHeight > pane.clientHeight &&
    pane.scrollTop + pane.clientHeight >= pane.scrollHeight - 4
  ) {
    current = entries[entries.length - 1]!.topic;
  }
  activeId.value = current.id;
}

function openPicker(event: MouseEvent) {
  pickerTrigger = event.currentTarget as HTMLElement;
  pickerOpen.value = true;
}

function finishPickerJump(attempts = 8) {
  if (!picking || !selectedPickerTopic) return;
  const section = content.value?.querySelector<HTMLElement>(`#${selectedPickerTopic.id}`);
  if (section?.closest("[inert]") && attempts > 0) {
    void nextTick(() => finishPickerJump(attempts - 1));
    return;
  }
  const topic = selectedPickerTopic;
  const field = selectedField;
  picking = false;
  selectedPickerTopic = null;
  selectedField = undefined;
  pickerTrigger = null;
  jumpToTarget(topic, field);
}

async function selectTopic(topic: SettingsTopic, field?: HTMLElement) {
  activeId.value = topic.id;
  picking = true;
  selectedField = field;
  selectedPickerTopic = topic;
  internalRouteChange = true;
  try {
    await router.push({ hash: `#${topic.id}`, query: { ...route.query, tab: undefined } });
  } finally {
    await nextTick();
    internalRouteChange = false;
  }
  if (pickerOpen.value) {
    pickerOpen.value = false;
  } else {
    finishPickerJump();
  }
}

function onPickerClose(event: Event) {
  event.preventDefault();
  // The dialog's background stays inert until Vue runs the directive's unmount hook.
  void nextTick(() => {
    if (picking) {
      finishPickerJump();
    } else {
      pickerTrigger?.focus();
    }
    selectedField = undefined;
    selectedPickerTopic = null;
    pickerTrigger = null;
  });
}

watch(content, (pane, previousPane) => {
  previousPane?.removeEventListener("scroll", updateActiveFromScroll);
  pane?.addEventListener("scroll", updateActiveFromScroll, { passive: true });
});

watch(
  () => [route.hash, route.query.tab] as const,
  ([hash, tab]) => {
    if (internalRouteChange || !initialScrollDone || (!hash && !tab)) return;
    const target = resolveTopic(hash, tab);
    void nextTick(() => jumpToTarget(target));
  }
);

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

function notifyProtectionWeakened(description: string, undo: () => void): boolean {
  toast.success(t("settings.protectionWeakenedSaved"), {
    description,
    duration: 10000,
    action: {
      label: t("common.undo"),
      onClick: () => undo(),
    },
  });
  return true;
}

const webSearchAutoSave = useSettingAutoSave<WebSearchConfig>(
  DEFAULT_WEB_SEARCH,
  (val) =>
    webSearchApi.updateConfig(val).then((r) => {
      settingsStore.updateWebSearchCache(r);
      return r;
    }),
  { autoSave: false }
);

const loggingAutoSave = useSettingAutoSave<LoggingConfig>(
  DEFAULT_LOGGING,
  (val) =>
    configApi.updateLoggingConfig(val).then((r) => {
      settingsStore.updateLoggingCache(r);
      return r;
    }),
  {
    onSaved: ({ previous, saved, undo }) => {
      const weakened: string[] = [];
      if (!previous.log_input_output && saved.log_input_output) {
        weakened.push(t("settings.logInputOutput"));
      }
      if (previous.mask_sensitive_data && !saved.mask_sensitive_data) {
        weakened.push(t("settings.maskSensitiveData"));
      }
      return weakened.length ? notifyProtectionWeakened(weakened.join(", "), undo) : false;
    },
  }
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
    }),
  {
    onSaved: ({ previous, saved, undo }) =>
      previous.require_key_mcp_permissions && !saved.require_key_mcp_permissions
        ? notifyProtectionWeakened(t("mcpSecurity.requireKeyMcpPermissions"), undo)
        : false,
  }
);

const resilienceAutoSave = useSettingAutoSave<ResilienceConfig>(DEFAULT_RESILIENCE, (val) =>
  resilienceApi.updateConfig(val).then((r) => {
    settingsStore.updateResilienceCache(r);
    return r;
  })
);

const securityAutoSave = useSettingAutoSave<SecurityConfig>(
  DEFAULT_SECURITY,
  (val) =>
    securityApi.updateConfig(val).then((r) => {
      settingsStore.updateSecurityCache(r);
      return r;
    }),
  {
    onSaved: ({ previous, saved, undo }) =>
      !previous.rate_limit_disabled && saved.rate_limit_disabled
        ? notifyProtectionWeakened(t("security.rateLimitDisabled"), undo)
        : false,
  }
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
// Manual-save sections (Web Search) keep dirty/error state inline instead of
// triggering the page-level autosave spinner or error banner while typing.
const saves = [
  {
    label: "settings.serverLogs",
    related: "smartRouting.routingDiagnostics",
    draft: loggingAutoSave,
  },
  { label: "settings.webSearch", draft: webSearchAutoSave, manual: true },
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
const failures = computed(() => saves.filter(({ draft, manual }) => !manual && draft.error.value));
const saving = computed(() =>
  saves.some(
    ({ draft, manual }) =>
      draft.pending.value || (!manual && draft.dirty.value && !draft.error.value)
  )
);
const hasManualUnsaved = computed(() =>
  saves.some(({ draft, manual }) => manual && draft.dirty.value && !draft.pending.value)
);
const saveStatusText = computed(() =>
  t(
    failures.value.length
      ? "settings.saveFailed"
      : saving.value
        ? "settings.saving"
        : hasManualUnsaved.value
          ? "settings.unsavedChanges"
          : "settings.autoSave"
  )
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

const { startAutoRefresh: startCircuitAutoRefresh, stopAutoRefresh: stopCircuitAutoRefresh } =
  useAutoRefresh({
    interval: 10000,
    shouldPauseRefresh: () => document.hidden,
    onRefresh: () => loadCircuitStates(),
  });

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
const cleanupDays = ref<number | null>(30);
const purgeAllLogs = ref(false);
const isCleaningLogs = ref(false);
const cleanupResult = ref<CleanupResult | null>(null);

const openCleanupDialog = () => {
  cleanupDays.value = 30;
  purgeAllLogs.value = false;
  cleanupResult.value = null;
  showCleanupDialog.value = true;
};

const canConfirmCleanup = computed(
  () => purgeAllLogs.value || (cleanupDays.value !== null && cleanupDays.value >= 1)
);
const cleanupConfirmLabel = computed(() => {
  if (purgeAllLogs.value) return t("settings.confirmCleanupAll");
  return canConfirmCleanup.value
    ? t("settings.confirmCleanupDays", { days: cleanupDays.value })
    : t("settings.confirmCleanup");
});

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
  () => activeId.value === "circuitBreaker",
  (visible) => {
    if (visible) {
      void loadCircuitStates();
      startCircuitAutoRefresh();
    } else {
      stopCircuitAutoRefresh();
    }
  },
  { immediate: true }
);

watch(
  [content, showLoadingSpinner, settingsLoadFailed],
  ([pane, loading, failed]) => {
    if (!pane || loading || failed || initialScrollDone) return;
    initialScrollDone = true;
    const target = resolveTopic(route.hash, route.query.tab);
    activeId.value = target.id;
    void nextTick(() => jumpToTarget(target, undefined, Boolean(route.hash || route.query.tab)));
  },
  { flush: "post" }
);

onUnmounted(() => {
  content.value?.removeEventListener("scroll", updateActiveFromScroll);
});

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
          :aria-label="t('settings.sections') + ': ' + t(activeTopic.label)"
          @click="openPicker"
        >
          <span class="truncate">{{ t(activeTopic.label) }}</span>
          <ChevronDown class="size-4 shrink-0" />
        </Button>
        <span
          v-if="content"
          role="status"
          :aria-label="saveStatusText"
          class="ml-auto flex shrink-0 items-center gap-1.5 text-xs text-muted-foreground"
          :class="failures.length > 0 && 'text-status-error'"
        >
          <LoaderCircle
            v-if="!failures.length && saving"
            class="size-3.5 animate-spin"
            aria-hidden="true"
          />
          <AlertCircle v-else-if="failures.length" class="size-3.5" aria-hidden="true" />
          <CheckCircle2 v-else class="size-3.5" aria-hidden="true" />
          <span class="hidden sm:inline">{{ saveStatusText }}</span>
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
        <aside v-if="wide" class="order-last w-64 shrink-0">
          <div class="sticky top-0 py-4 md:py-6">
            <SettingsDirectory
              class="border-l border-border/70 pl-4"
              :active="activeTopic"
              :content="content"
              @select="selectTopic"
            />
          </div>
        </aside>
        <div ref="content" class="min-w-0 max-w-5xl flex-1 overflow-y-auto py-4 pb-16 md:pt-6">
          <!-- All topics stay mounted so field search and deep links see one document. -->
          <div class="space-y-10">
            <div id="server" data-settings-topic="server" class="scroll-mt-4">
              <ServerLogsSection
                :auto-save="loggingAutoSave"
                :is-admin="true"
                @cleanup="openCleanupDialog"
              />
            </div>

            <div id="webSearch" data-settings-topic="webSearch" class="scroll-mt-4">
              <WebSearchSection
                :auto-save="webSearchAutoSave"
                :providers="settingsStore.webSearchProviders ?? []"
              />
            </div>

            <div id="mcpSecurity" data-settings-topic="mcpSecurity" class="scroll-mt-4">
              <McpSecuritySection
                :auto-save="mcpSecurityAutoSave"
                @reset-defaults="showMcpResetDialog = true"
              />
            </div>

            <div id="about" data-settings-topic="about" class="scroll-mt-4">
              <AboutSection />
            </div>

            <div id="requestPolicy" data-settings-topic="requestPolicy" class="scroll-mt-4">
              <RequestPolicySection :auto-save="requestPolicyAutoSave" />
            </div>

            <div id="smartRouting" data-settings-topic="smartRouting" class="scroll-mt-4">
              <SmartRoutingSection
                :auto-save="smartRoutingAutoSave"
                :logging-auto-save="loggingAutoSave"
              />
            </div>

            <div id="providerSelection" data-settings-topic="providerSelection" class="scroll-mt-4">
              <ProviderSelectionSection :auto-save="providerSelectionAutoSave" />
            </div>

            <div id="retryFallback" data-settings-topic="retryFallback" class="scroll-mt-4">
              <ResilienceSection :auto-save="resilienceAutoSave" />
            </div>

            <div id="circuitBreaker" data-settings-topic="circuitBreaker" class="scroll-mt-4">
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

            <div id="keepalive" data-settings-topic="keepalive" class="scroll-mt-4">
              <KeepaliveSection :auto-save="keepaliveAutoSave" />
            </div>

            <div id="security" data-settings-topic="security" class="scroll-mt-4">
              <SecuritySection :auto-save="securityAutoSave" />
            </div>

            <div id="rateLimits" data-settings-topic="rateLimits" class="scroll-mt-4">
              <RateLimitsSection :auto-save="rateLimitsAutoSave" />
            </div>

            <div id="cors" data-settings-topic="cors" class="scroll-mt-4">
              <CorsSection :auto-save="corsAutoSave" />
            </div>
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
        <SettingsDirectory :active="activeTopic" :content="content" @select="selectTopic" />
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
              :aria-label="t('settings.deleteLogsOlderThan')"
              class="w-40"
            />
            <p class="text-xs text-muted-foreground">{{ t("settings.cleanupDaysHint") }}</p>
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
            {{ cleanupConfirmLabel }}
          </Button>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  </AppLayout>
</template>
