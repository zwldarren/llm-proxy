<script setup lang="ts">
import { RefreshCw, RotateCcw } from "@lucide/vue";
import { computed, onMounted, ref, watch } from "vue";
import { useI18n } from "vue-i18n";
import { toast } from "vue-sonner";
import { SettingsItem } from "@/components/settings";
import CollapsiblePanel from "@/components/common/CollapsiblePanel.vue";
import NumberStepper from "@/components/settings/NumberStepper.vue";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import type { AutoSaveState } from "@/composables/useSettingAutoSave";
import { useAutoSaveRefs } from "@/composables/useAutoSaveRefs";
import { configApi, smartRoutingApi } from "@/services/api/config";
import type { SmartRoutingConfig, SmartRoutingStatusResponse } from "@/types/schemas";
import { getErrorMessage } from "@/utils/error";

const props = defineProps<{
  autoSave: AutoSaveState<SmartRoutingConfig>;
}>();

const { t } = useI18n();
const { state, pending } = useAutoSaveRefs(props.autoSave);

const semantic = computed(() => state.value.semantic_signal);
const embedding = computed(() => state.value.embedding_signal);
const cascade = computed(() => state.value.cascade);
const capabilities = computed(() => state.value.capabilities);
const implicitFeedback = computed(() => state.value.implicit_feedback);
const asyncAuditor = computed(() => state.value.async_auditor);
const privacy = computed(() => state.value.privacy);
const cacheStickiness = computed(() => state.value.cache_stickiness);
const benchmarkUrlDraft = ref(capabilities.value?.benchmark_url ?? "");
watch(
  () => capabilities.value?.benchmark_url ?? "",
  (val) => {
    benchmarkUrlDraft.value = val;
  }
);
function commitBenchmarkUrl(): void {
  if (!capabilities.value) return;
  if (benchmarkUrlDraft.value !== (capabilities.value.benchmark_url ?? "")) {
    capabilities.value.benchmark_url = benchmarkUrlDraft.value;
  }
}

const privateModelsDraft = ref((privacy.value?.private_models ?? []).join(", "));
watch(
  () => (privacy.value?.private_models ?? []).join(", "),
  (val) => {
    privateModelsDraft.value = val;
  }
);
function commitPrivateModels(): void {
  if (!privacy.value) return;
  const parsed = privateModelsDraft.value
    .split(/[,，\n]/)
    .map((item) => item.trim())
    .filter(Boolean);
  const current = privacy.value.private_models ?? [];
  if (parsed.join("\0") !== current.join("\0")) {
    privacy.value.private_models = parsed;
  }
  privateModelsDraft.value = parsed.join(", ");
}

const embeddingModels = ref<string[]>([]);
const systemOneModels = ref<string[]>([]);
const routingStatus = ref<SmartRoutingStatusResponse | null>(null);
const syncingBenchmarks = ref(false);
const resettingExperience = ref<string | null>(null);

async function loadRoutingStatus() {
  try {
    routingStatus.value = await smartRoutingApi.getStatus();
  } catch {
    // Non-blocking telemetry: settings remain editable even if status fails.
  }
}

async function handleSyncBenchmarks() {
  if (syncingBenchmarks.value) return;
  syncingBenchmarks.value = true;
  try {
    const res = await smartRoutingApi.syncBenchmarks();
    routingStatus.value = res;
    toast.success(
      t("smartRouting.benchmarkSyncSuccess", {
        matched: res.benchmarks.matched_count,
        total: res.benchmarks.total_auto_eligible,
      })
    );
  } catch (err) {
    toast.error(t("smartRouting.benchmarkSyncFailed"), {
      description: getErrorMessage(err),
    });
    await loadRoutingStatus();
  } finally {
    syncingBenchmarks.value = false;
  }
}

async function handleResetExperience(model?: string) {
  const key = model ?? "__all__";
  if (resettingExperience.value) return;
  resettingExperience.value = key;
  try {
    await smartRoutingApi.resetExperience(model ?? null);
    toast.success(t("smartRouting.experienceResetSuccess"));
    await loadRoutingStatus();
  } catch (err) {
    toast.error(t("smartRouting.experienceResetFailed"), {
      description: getErrorMessage(err),
    });
  } finally {
    resettingExperience.value = null;
  }
}

const formattedLastSynced = computed(() => {
  const ts = routingStatus.value?.benchmarks.last_synced_at;
  if (!ts) return t("smartRouting.benchmarkNeverSynced");
  return t("smartRouting.benchmarkLastSynced", {
    time: new Date(ts * 1000).toLocaleString(),
  });
});

onMounted(async () => {
  await Promise.allSettled([
    (async () => {
      try {
        const models = await configApi.getModels();
        embeddingModels.value = models.filter((m) => m.supports_embedding).map((m) => m.name);
        systemOneModels.value = models.filter((m) => m.supports_systemone).map((m) => m.name);
      } catch {
        embeddingModels.value = [];
        systemOneModels.value = [];
      }
    })(),
    loadRoutingStatus(),
  ]);
});

const embeddingOptions = computed(() => {
  const configured = embedding.value?.model;
  return configured && !embeddingModels.value.includes(configured)
    ? [configured, ...embeddingModels.value]
    : embeddingModels.value;
});

const auditorModelOptions = computed(() => {
  const configured = asyncAuditor.value?.model;
  return configured && !systemOneModels.value.includes(configured)
    ? [configured, ...systemOneModels.value]
    : systemOneModels.value;
});
</script>

<template>
  <div class="pt-5 pb-2 border-t border-border/40 bg-muted/5">
    <div class="text-sm font-semibold text-foreground">
      {{ t("smartRouting.localSignalsTitle") }}
    </div>
    <p class="text-xs text-muted-foreground mt-1 leading-normal max-w-[65ch]">
      {{ t("smartRouting.localSignalsDescription") }}
    </p>
  </div>

  <template v-if="semantic">
    <SettingsItem
      :title="t('smartRouting.semanticEnable')"
      :description="t('smartRouting.semanticEnableDescription')"
      :loading="pending"
    >
      <template #action>
        <Switch v-model="semantic.enabled" :aria-label="t('smartRouting.semanticEnable')" />
      </template>
    </SettingsItem>
    <CollapsiblePanel :open="semantic.enabled">
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.semanticWeight')"
        :description="t('smartRouting.semanticWeightDescription')"
        :loading="pending"
      >
        <template #action>
          <NumberStepper
            v-model="semantic.weight"
            :min="0.05"
            :max="2"
            :step="0.05"
            :aria-label="t('smartRouting.semanticWeight')"
          />
        </template>
      </SettingsItem>
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.semanticMinConfidence')"
        :description="t('smartRouting.semanticMinConfidenceDescription')"
        :loading="pending"
      >
        <template #action>
          <NumberStepper
            v-model="semantic.min_confidence"
            :min="0"
            :max="1"
            :step="0.05"
            :aria-label="t('smartRouting.semanticMinConfidence')"
          />
        </template>
      </SettingsItem>
    </CollapsiblePanel>
  </template>

  <template v-if="embedding">
    <SettingsItem
      :title="t('smartRouting.embeddingEnable')"
      :description="t('smartRouting.embeddingEnableDescription')"
      :loading="pending"
    >
      <template #action>
        <Switch v-model="embedding.enabled" :aria-label="t('smartRouting.embeddingEnable')" />
      </template>
    </SettingsItem>
    <CollapsiblePanel :open="embedding.enabled">
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.embeddingModel')"
        :description="t('smartRouting.embeddingModelDescription')"
        :loading="pending"
      >
        <template #action>
          <Select v-model="embedding.model">
            <SelectTrigger class="w-56" :aria-label="t('smartRouting.embeddingModel')">
              <SelectValue :placeholder="t('smartRouting.judgeModelPlaceholder')" />
            </SelectTrigger>
            <SelectContent>
              <SelectItem v-for="name in embeddingOptions" :key="name" :value="name">
                {{ name }}
              </SelectItem>
            </SelectContent>
          </Select>
        </template>
      </SettingsItem>
    </CollapsiblePanel>
  </template>

  <template v-if="capabilities">
    <SettingsItem
      :title="t('smartRouting.capabilitiesEnable')"
      :description="t('smartRouting.capabilitiesEnableDescription')"
      :loading="pending"
    >
      <template #action>
        <Switch v-model="capabilities.enabled" :aria-label="t('smartRouting.capabilitiesEnable')" />
      </template>
    </SettingsItem>
    <CollapsiblePanel :open="capabilities.enabled">
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.softLanes')"
        :description="t('smartRouting.softLanesDescription')"
        :loading="pending"
      >
        <template #action>
          <Switch v-model="capabilities.soft_lanes" :aria-label="t('smartRouting.softLanes')" />
        </template>
      </SettingsItem>
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.marginalGainPrior')"
        :description="t('smartRouting.marginalGainPriorDescription')"
        :loading="pending"
      >
        <template #action>
          <Switch
            v-model="capabilities.marginal_gain_prior"
            :aria-label="t('smartRouting.marginalGainPrior')"
          />
        </template>
      </SettingsItem>
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.taskWeight')"
        :description="t('smartRouting.taskWeightDescription')"
        :loading="pending"
      >
        <template #action>
          <NumberStepper
            v-model="capabilities.task_weight"
            :min="0"
            :max="1"
            :step="0.05"
            :aria-label="t('smartRouting.taskWeight')"
          />
        </template>
      </SettingsItem>
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.useEscalationProb')"
        :description="t('smartRouting.useEscalationProbDescription')"
        :loading="pending"
      >
        <template #action>
          <Switch
            v-model="capabilities.use_escalation_prob"
            :aria-label="t('smartRouting.useEscalationProb')"
          />
        </template>
      </SettingsItem>
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.jointEffort')"
        :description="t('smartRouting.jointEffortDescription')"
        :loading="pending"
      >
        <template #action>
          <Switch v-model="capabilities.joint_effort" :aria-label="t('smartRouting.jointEffort')" />
        </template>
      </SettingsItem>
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.stepEffortScaling')"
        :description="t('smartRouting.stepEffortScalingDescription')"
        :loading="pending"
      >
        <template #action>
          <Switch
            v-model="capabilities.step_effort_scaling"
            :aria-label="t('smartRouting.stepEffortScaling')"
          />
        </template>
      </SettingsItem>
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.autoSyncBenchmarks')"
        :description="t('smartRouting.autoSyncBenchmarksDescription')"
        :loading="pending"
      >
        <template #action>
          <Switch
            v-model="capabilities.auto_sync_benchmarks"
            :aria-label="t('smartRouting.autoSyncBenchmarks')"
          />
        </template>
      </SettingsItem>
      <CollapsiblePanel :open="capabilities.auto_sync_benchmarks">
        <SettingsItem
          variant="nested"
          :title="t('smartRouting.benchmarkRefreshInterval')"
          :description="t('smartRouting.benchmarkRefreshIntervalDescription')"
          :loading="pending"
        >
          <template #action>
            <NumberStepper
              v-model="capabilities.benchmark_refresh_interval_s"
              :min="60"
              :max="604800"
              :step="3600"
              :aria-label="t('smartRouting.benchmarkRefreshInterval')"
            />
          </template>
        </SettingsItem>
        <SettingsItem
          variant="nested"
          :title="t('smartRouting.benchmarkUrl')"
          :description="t('smartRouting.benchmarkUrlDescription')"
          :loading="pending"
        >
          <template #action>
            <Input
              v-model="benchmarkUrlDraft"
              type="url"
              class="w-72 font-mono text-xs"
              placeholder="https://openrouter.ai/api/v1/models"
              :aria-label="t('smartRouting.benchmarkUrl')"
              @blur="commitBenchmarkUrl"
              @keydown.enter="commitBenchmarkUrl"
            />
          </template>
        </SettingsItem>
        <div
          v-if="routingStatus"
          class="ml-4 my-2 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-border/50 bg-background/50 px-3.5 py-2.5"
        >
          <div class="space-y-0.5 min-w-0">
            <div class="flex flex-wrap items-center gap-2 text-xs">
              <span class="font-medium text-foreground">
                {{ t("smartRouting.benchmarkStatusLabel") }}
              </span>
              <Badge variant="outline" class="font-mono text-[11px] tabular-nums">
                {{
                  t("smartRouting.benchmarkMatchedCount", {
                    matched: routingStatus.benchmarks.matched_count,
                    total: routingStatus.benchmarks.total_auto_eligible,
                  })
                }}
              </Badge>
            </div>
            <p class="font-mono text-[11px] text-muted-foreground">
              {{ formattedLastSynced }}
            </p>
            <p
              v-if="routingStatus.benchmarks.last_error"
              class="font-mono text-[11px] text-status-error break-all"
            >
              {{ routingStatus.benchmarks.last_error }}
            </p>
          </div>
          <Button
            type="button"
            variant="outline"
            size="sm"
            class="h-8 text-xs shrink-0"
            :disabled="syncingBenchmarks"
            @click="handleSyncBenchmarks"
          >
            <RefreshCw class="size-3.5 mr-1.5" :class="{ 'animate-spin': syncingBenchmarks }" />
            {{
              syncingBenchmarks
                ? t("smartRouting.benchmarkSyncing")
                : t("smartRouting.benchmarkSyncNow")
            }}
          </Button>
        </div>
      </CollapsiblePanel>
    </CollapsiblePanel>
  </template>

  <template v-if="privacy">
    <SettingsItem
      :title="t('smartRouting.privacyEnable')"
      :description="t('smartRouting.privacyEnableDescription')"
      :loading="pending"
    >
      <template #action>
        <Switch v-model="privacy.enabled" :aria-label="t('smartRouting.privacyEnable')" />
      </template>
    </SettingsItem>
    <CollapsiblePanel :open="privacy.enabled">
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.privacyDetectEmail')"
        :description="t('smartRouting.privacyDetectEmailDescription')"
        :loading="pending"
      >
        <template #action>
          <Switch
            v-model="privacy.detect_email"
            :aria-label="t('smartRouting.privacyDetectEmail')"
          />
        </template>
      </SettingsItem>
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.privacyDetectPhone')"
        :description="t('smartRouting.privacyDetectPhoneDescription')"
        :loading="pending"
      >
        <template #action>
          <Switch
            v-model="privacy.detect_phone"
            :aria-label="t('smartRouting.privacyDetectPhone')"
          />
        </template>
      </SettingsItem>
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.privacyDetectCnIdCard')"
        :description="t('smartRouting.privacyDetectCnIdCardDescription')"
        :loading="pending"
      >
        <template #action>
          <Switch
            v-model="privacy.detect_cn_id_card"
            :aria-label="t('smartRouting.privacyDetectCnIdCard')"
          />
        </template>
      </SettingsItem>
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.privacyDetectApiKey')"
        :description="t('smartRouting.privacyDetectApiKeyDescription')"
        :loading="pending"
      >
        <template #action>
          <Switch
            v-model="privacy.detect_api_key"
            :aria-label="t('smartRouting.privacyDetectApiKey')"
          />
        </template>
      </SettingsItem>
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.privacyDetectPrivateIp')"
        :description="t('smartRouting.privacyDetectPrivateIpDescription')"
        :loading="pending"
      >
        <template #action>
          <Switch
            v-model="privacy.detect_private_ip"
            :aria-label="t('smartRouting.privacyDetectPrivateIp')"
          />
        </template>
      </SettingsItem>
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.privacyDetectCreditCard')"
        :description="t('smartRouting.privacyDetectCreditCardDescription')"
        :loading="pending"
      >
        <template #action>
          <Switch
            v-model="privacy.detect_credit_card"
            :aria-label="t('smartRouting.privacyDetectCreditCard')"
          />
        </template>
      </SettingsItem>
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.privacyPrivateModels')"
        :description="t('smartRouting.privacyPrivateModelsDescription')"
        :loading="pending"
      >
        <template #action>
          <Input
            v-model="privateModelsDraft"
            class="w-64"
            :aria-label="t('smartRouting.privacyPrivateModels')"
            :placeholder="t('smartRouting.privacyPrivateModelsPlaceholder')"
            @blur="commitPrivateModels"
            @keydown.enter="commitPrivateModels"
          />
        </template>
      </SettingsItem>
    </CollapsiblePanel>
  </template>

  <template v-if="implicitFeedback">
    <SettingsItem
      :title="t('smartRouting.implicitFeedbackEnable')"
      :description="t('smartRouting.implicitFeedbackEnableDescription')"
      :loading="pending"
    >
      <template #action>
        <Switch
          v-model="implicitFeedback.enabled"
          :aria-label="t('smartRouting.implicitFeedbackEnable')"
        />
      </template>
    </SettingsItem>
    <div
      v-if="routingStatus"
      class="ml-4 my-2 rounded-lg border border-border/50 bg-background/50 p-3.5 space-y-2.5"
    >
      <div class="flex flex-wrap items-center justify-between gap-2">
        <div class="space-y-0.5">
          <div class="text-xs font-medium text-foreground">
            {{ t("smartRouting.experienceTitle") }}
          </div>
          <p class="text-[11px] text-muted-foreground leading-normal">
            {{ t("smartRouting.experienceDescription") }}
          </p>
        </div>
        <Button
          v-if="routingStatus.experience.length > 0"
          type="button"
          variant="outline"
          size="sm"
          class="h-7 text-[11px] shrink-0"
          :disabled="resettingExperience !== null"
          @click="handleResetExperience()"
        >
          <RotateCcw class="size-3 mr-1" />
          {{ t("smartRouting.experienceResetAll") }}
        </Button>
      </div>
      <p
        v-if="routingStatus.experience.length === 0"
        class="text-[11px] text-muted-foreground italic"
      >
        {{ t("smartRouting.experienceEmpty") }}
      </p>
      <div v-else class="divide-y divide-border/50 rounded-md border border-border/50">
        <div
          v-for="row in routingStatus.experience"
          :key="row.model"
          class="flex flex-wrap items-center justify-between gap-2 px-3 py-2 text-xs"
        >
          <div class="min-w-0 space-y-0.5">
            <div class="flex flex-wrap items-center gap-2">
              <span class="font-mono font-medium text-foreground">{{ row.model }}</span>
              <span class="font-mono text-[11px] text-muted-foreground tabular-nums">
                {{ t("smartRouting.experienceReward", { score: row.reward_mean.toFixed(2) }) }}
              </span>
              <span class="font-mono text-[11px] text-muted-foreground tabular-nums">
                {{ t("smartRouting.experienceQualitySamples", { n: row.quality_samples }) }}
              </span>
            </div>
            <div v-if="row.buckets.length > 0" class="flex flex-wrap gap-1.5 pt-0.5">
              <Badge
                v-for="bucket in row.buckets"
                :key="`${bucket.scope}:${bucket.bucket}`"
                variant="outline"
                class="h-4 px-1.5 py-0 font-mono text-[11px] text-muted-foreground tabular-nums"
              >
                {{ bucket.bucket }}: {{ bucket.reward_mean.toFixed(2) }} ({{
                  bucket.quality_samples
                }})
              </Badge>
            </div>
          </div>
          <Button
            type="button"
            variant="ghost"
            size="sm"
            class="h-7 px-2 text-[11px] text-muted-foreground hover:text-foreground shrink-0"
            :disabled="resettingExperience !== null"
            @click="handleResetExperience(row.model)"
          >
            <RotateCcw class="size-3 mr-1" />
            {{ t("smartRouting.experienceResetModel") }}
          </Button>
        </div>
      </div>
    </div>
  </template>

  <template v-if="asyncAuditor">
    <SettingsItem
      :title="t('smartRouting.asyncAuditorEnable')"
      :description="t('smartRouting.asyncAuditorEnableDescription')"
      :loading="pending"
    >
      <template #action>
        <Switch v-model="asyncAuditor.enabled" :aria-label="t('smartRouting.asyncAuditorEnable')" />
      </template>
    </SettingsItem>
    <CollapsiblePanel :open="asyncAuditor.enabled">
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.asyncAuditorModel')"
        :description="t('smartRouting.asyncAuditorModelDescription')"
        :loading="pending"
      >
        <template #action>
          <Select v-model="asyncAuditor.model">
            <SelectTrigger class="w-56" :aria-label="t('smartRouting.asyncAuditorModel')">
              <SelectValue :placeholder="t('smartRouting.judgeModelPlaceholder')" />
            </SelectTrigger>
            <SelectContent>
              <SelectItem v-for="name in auditorModelOptions" :key="name" :value="name">
                {{ name }}
              </SelectItem>
            </SelectContent>
          </Select>
        </template>
      </SettingsItem>
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.asyncAuditorSampleRate')"
        :description="t('smartRouting.asyncAuditorSampleRateDescription')"
        :loading="pending"
      >
        <template #action>
          <NumberStepper
            v-model="asyncAuditor.sample_rate"
            :min="0"
            :max="1"
            :step="0.01"
            :aria-label="t('smartRouting.asyncAuditorSampleRate')"
          />
        </template>
      </SettingsItem>
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.asyncAuditorOnAnomaly')"
        :description="t('smartRouting.asyncAuditorOnAnomalyDescription')"
        :loading="pending"
      >
        <template #action>
          <Switch
            v-model="asyncAuditor.audit_on_implicit_anomaly"
            :aria-label="t('smartRouting.asyncAuditorOnAnomaly')"
          />
        </template>
      </SettingsItem>
    </CollapsiblePanel>
  </template>

  <template v-if="cacheStickiness">
    <SettingsItem
      :title="t('smartRouting.cacheStickinessEnable')"
      :description="t('smartRouting.cacheStickinessEnableDescription')"
      :loading="pending"
    >
      <template #action>
        <Switch
          v-model="cacheStickiness.enabled"
          :aria-label="t('smartRouting.cacheStickinessEnable')"
        />
      </template>
    </SettingsItem>
    <CollapsiblePanel :open="cacheStickiness.enabled">
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.cacheStickinessWritePremium')"
        :description="t('smartRouting.cacheStickinessWritePremiumDescription')"
        :loading="pending"
      >
        <template #action>
          <NumberStepper
            v-model="cacheStickiness.cache_write_premium_ratio"
            :min="1"
            :max="2"
            :step="0.05"
            :aria-label="t('smartRouting.cacheStickinessWritePremium')"
          />
        </template>
      </SettingsItem>
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.cacheStickinessRatchet')"
        :description="t('smartRouting.cacheStickinessRatchetDescription')"
        :loading="pending"
      >
        <template #action>
          <Switch
            v-model="cacheStickiness.ratchet_enabled"
            :aria-label="t('smartRouting.cacheStickinessRatchet')"
          />
        </template>
      </SettingsItem>
    </CollapsiblePanel>
  </template>

  <template v-if="cascade">
    <SettingsItem
      :title="t('smartRouting.cascadeEnable')"
      :description="t('smartRouting.cascadeEnableDescription')"
      :loading="pending"
    >
      <template #action>
        <Switch v-model="cascade.enabled" :aria-label="t('smartRouting.cascadeEnable')" />
      </template>
    </SettingsItem>
    <CollapsiblePanel :open="cascade.enabled">
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.cascadeStreaming')"
        :description="t('smartRouting.cascadeStreamingDescription')"
        :loading="pending"
      >
        <template #action>
          <Switch v-model="cascade.streaming" :aria-label="t('smartRouting.cascadeStreaming')" />
        </template>
      </SettingsItem>
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.cascadeMaxEscalations')"
        :description="t('smartRouting.cascadeMaxEscalationsDescription')"
        :loading="pending"
      >
        <template #action>
          <NumberStepper
            v-model="cascade.max_escalations"
            :min="1"
            :max="3"
            :step="1"
            :aria-label="t('smartRouting.cascadeMaxEscalations')"
          />
        </template>
      </SettingsItem>
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.cascadeOnEmpty')"
        :description="t('smartRouting.cascadeOnEmptyDescription')"
        :loading="pending"
      >
        <template #action>
          <Switch v-model="cascade.on_empty" :aria-label="t('smartRouting.cascadeOnEmpty')" />
        </template>
      </SettingsItem>
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.cascadeOnInvalidToolArgs')"
        :description="t('smartRouting.cascadeOnInvalidToolArgsDescription')"
        :loading="pending"
      >
        <template #action>
          <Switch
            v-model="cascade.on_invalid_tool_args"
            :aria-label="t('smartRouting.cascadeOnInvalidToolArgs')"
          />
        </template>
      </SettingsItem>
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.cascadeOnSchemaViolation')"
        :description="t('smartRouting.cascadeOnSchemaViolationDescription')"
        :loading="pending"
      >
        <template #action>
          <Switch
            v-model="cascade.on_schema_violation"
            :aria-label="t('smartRouting.cascadeOnSchemaViolation')"
          />
        </template>
      </SettingsItem>
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.cascadeOnTruncation')"
        :description="t('smartRouting.cascadeOnTruncationDescription')"
        :loading="pending"
      >
        <template #action>
          <Switch
            v-model="cascade.on_truncation"
            :aria-label="t('smartRouting.cascadeOnTruncation')"
          />
        </template>
      </SettingsItem>
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.cascadeEscalateOnPlainTextLength')"
        :description="t('smartRouting.cascadeEscalateOnPlainTextLengthDescription')"
        :loading="pending"
      >
        <template #action>
          <Switch
            v-model="cascade.escalate_on_plain_text_length"
            :aria-label="t('smartRouting.cascadeEscalateOnPlainTextLength')"
          />
        </template>
      </SettingsItem>
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.cascadeOnRepetition')"
        :description="t('smartRouting.cascadeOnRepetitionDescription')"
        :loading="pending"
      >
        <template #action>
          <Switch
            v-model="cascade.on_repetition"
            :aria-label="t('smartRouting.cascadeOnRepetition')"
          />
        </template>
      </SettingsItem>
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.cascadeOnRefusal')"
        :description="t('smartRouting.cascadeOnRefusalDescription')"
        :loading="pending"
      >
        <template #action>
          <Switch v-model="cascade.on_refusal" :aria-label="t('smartRouting.cascadeOnRefusal')" />
        </template>
      </SettingsItem>
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.cascadeExpectedCostGate')"
        :description="t('smartRouting.cascadeExpectedCostGateDescription')"
        :loading="pending"
      >
        <template #action>
          <Switch
            v-model="cascade.expected_cost_gate"
            :aria-label="t('smartRouting.cascadeExpectedCostGate')"
          />
        </template>
      </SettingsItem>
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.cascadeOnLowConfidence')"
        :description="t('smartRouting.cascadeOnLowConfidenceDescription')"
        :loading="pending"
      >
        <template #action>
          <Switch
            v-model="cascade.on_low_confidence"
            :aria-label="t('smartRouting.cascadeOnLowConfidence')"
          />
        </template>
      </SettingsItem>
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.cascadeMaxMeanNll')"
        :description="t('smartRouting.cascadeMaxMeanNllDescription')"
        :loading="pending"
      >
        <template #action>
          <NumberStepper
            v-model="cascade.max_mean_nll"
            :min="0"
            :max="10"
            :step="0.1"
            :aria-label="t('smartRouting.cascadeMaxMeanNll')"
          />
        </template>
      </SettingsItem>
      <SettingsItem
        variant="nested"
        :title="t('smartRouting.cascadeConformalAlpha')"
        :description="t('smartRouting.cascadeConformalAlphaDescription')"
        :loading="pending"
      >
        <template #action>
          <NumberStepper
            v-model="cascade.conformal_alpha"
            :min="0.01"
            :max="0.5"
            :step="0.01"
            :aria-label="t('smartRouting.cascadeConformalAlpha')"
          />
        </template>
      </SettingsItem>
    </CollapsiblePanel>
  </template>
</template>
