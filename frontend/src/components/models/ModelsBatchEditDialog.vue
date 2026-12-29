<script setup lang="ts">
import { Loader2, RotateCcw, SlidersHorizontal } from "@lucide/vue";
import { computed, reactive, ref, watch } from "vue";
import { useI18n } from "vue-i18n";
import { toast } from "vue-sonner";
import BrandMark from "@/components/common/BrandMark.vue";
import { FILTER_CHIP_BASE, filterChipClass } from "@/components/models/chipStyles";
import { CAPABILITY_META, INFO_CAPABILITIES } from "@/components/plaza/capabilities";
import { CATALOG_ONLY_CAPABILITIES, GATING_CAPABILITIES } from "@/composables/useModelForm";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogFooter, DialogHeader } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { NumberInput } from "@/components/ui/number-input";
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { ROUTING_MODES } from "@/constants/model";
import { useModelStore } from "@/stores/models";
import { useProviderStore } from "@/stores/providers";
import type {
  ModelBatchProviderAction,
  ModelBatchUpdateRequest,
  ModelCapability,
  ModelRead,
  ModelStatus,
} from "@/types/schemas";
import { getErrorMessage } from "@/utils/error";
import { providerIcon } from "@/utils/icons";
import { modelTierLabel } from "@/utils/modelTier";

defineOptions({ name: "ModelsBatchEditDialog" });

const props = defineProps<{
  open: boolean;
  selectedModels: ModelRead[];
}>();

const emit = defineEmits<{
  "update:open": [value: boolean];
  applied: [];
}>();

const { t } = useI18n();
const modelStore = useModelStore();
const providerStore = useProviderStore();

type TriState = "unchanged" | "on" | "off";
type OptionalFieldMode = "unchanged" | "set" | "clear";
type ProviderOpMode = "unchanged" | ModelBatchProviderAction;
type StatusChoice = "unchanged" | "clear" | ModelStatus;
type TierChoice = "unchanged" | "clear" | "ECONOMY" | "BALANCED" | "PREMIUM";

const CAPABILITY_FIELD_MAP: Record<ModelCapability, keyof ModelBatchUpdateRequest> = {
  vision: "supports_images",
  audio_input: "supports_audio_input",
  video_input: "supports_video_input",
  image_generation: "supports_image_generation",
  tts: "supports_tts",
  stt: "supports_stt",
  embedding: "supports_embedding",
  rerank: "supports_rerank",
  realtime: "supports_realtime",
  systemone: "supports_systemone",
  attachment: "attachment",
  reasoning: "reasoning",
  tool_call: "tool_call",
  structured_output: "structured_output",
  temperature: "temperature",
  experimental: "experimental",
  open_weights: "open_weights",
};

const activeTab = ref<"providers" | "capabilities" | "routing">("providers");
const isSaving = ref(false);

// ---- Provider operation state ----
const providerAction = ref<ProviderOpMode>("unchanged");
const targetProviderName = ref("");
const upstreamTemplate = ref("{name}");
const targetPriority = ref<number | undefined>(0);
const targetWeight = ref<number | undefined>(1);

// ---- Capabilities & metadata state ----
const statusChoice = ref<StatusChoice>("unchanged");
const familyMode = ref<OptionalFieldMode>("unchanged");
const familyValue = ref("");
const capabilityStates = reactive<Record<ModelCapability, TriState>>({
  vision: "unchanged",
  audio_input: "unchanged",
  video_input: "unchanged",
  image_generation: "unchanged",
  tts: "unchanged",
  stt: "unchanged",
  embedding: "unchanged",
  rerank: "unchanged",
  realtime: "unchanged",
  systemone: "unchanged",
  attachment: "unchanged",
  reasoning: "unchanged",
  tool_call: "unchanged",
  structured_output: "unchanged",
  temperature: "unchanged",
  experimental: "unchanged",
  open_weights: "unchanged",
});

// ---- Routing & policy state ----
const autoEligible = ref<TriState>("unchanged");
const qualityTier = ref<TierChoice>("unchanged");
const routingAssignmentsMode = ref<OptionalFieldMode>("unchanged");
const selectedRoutingModes = ref<string[]>([]);
const timeoutMode = ref<OptionalFieldMode>("unchanged");
const timeoutValue = ref<number | undefined>(undefined);
const maxRetriesMode = ref<OptionalFieldMode>("unchanged");
const maxRetriesValue = ref<number | undefined>(undefined);

const allProviders = computed(() => providerStore.providers);

/** Providers actually present across the selected models (for remove/update_priority). */
const usedProviderNames = computed(() => {
  const set = new Set<string>();
  for (const m of props.selectedModels) {
    for (const p of m.providers ?? []) {
      set.add(p.provider_name);
    }
  }
  return Array.from(set).sort();
});

const providerSelectOptions = computed(() => {
  if (providerAction.value === "add") {
    return allProviders.value.map((p) => ({
      name: p.name,
      icon: providerIcon({ type: p.type, name: p.name, iconUrl: p.icon_url }),
    }));
  }
  const byName = new Map(allProviders.value.map((p) => [p.name, p]));
  return usedProviderNames.value.map((name) => {
    const p = byName.get(name);
    return {
      name,
      icon: providerIcon({ type: p?.type, name, iconUrl: p?.icon_url }),
    };
  });
});

function resetForm() {
  activeTab.value = "providers";
  providerAction.value = "unchanged";
  targetProviderName.value = "";
  upstreamTemplate.value = "{name}";
  targetPriority.value = 0;
  targetWeight.value = 1;

  statusChoice.value = "unchanged";
  familyMode.value = "unchanged";
  familyValue.value = "";
  for (const key of Object.keys(capabilityStates) as ModelCapability[]) {
    capabilityStates[key] = "unchanged";
  }

  autoEligible.value = "unchanged";
  qualityTier.value = "unchanged";
  routingAssignmentsMode.value = "unchanged";
  selectedRoutingModes.value = [];
  timeoutMode.value = "unchanged";
  timeoutValue.value = undefined;
  maxRetriesMode.value = "unchanged";
  maxRetriesValue.value = undefined;
}

watch(
  () => props.open,
  (open) => {
    if (open) resetForm();
  }
);

watch(providerAction, () => {
  targetProviderName.value = "";
  if (providerAction.value === "add") {
    targetPriority.value = 0;
    targetWeight.value = 1;
    upstreamTemplate.value = "{name}";
  } else if (providerAction.value === "update_priority") {
    targetPriority.value = undefined;
    targetWeight.value = undefined;
  }
});

function toggleRoutingMode(mode: string) {
  const idx = selectedRoutingModes.value.indexOf(mode);
  if (idx >= 0) selectedRoutingModes.value.splice(idx, 1);
  else selectedRoutingModes.value.push(mode);
}

const providerChangeValid = computed(() => {
  if (providerAction.value === "unchanged") return true;
  if (!targetProviderName.value) return false;
  if (providerAction.value === "update_priority") {
    return typeof targetPriority.value === "number" || typeof targetWeight.value === "number";
  }
  return true;
});

const pendingChangeCount = computed(() => {
  let count = 0;
  if (providerAction.value !== "unchanged" && providerChangeValid.value) count += 1;
  if (statusChoice.value !== "unchanged") count += 1;
  if (familyMode.value === "clear" || (familyMode.value === "set" && familyValue.value.trim())) {
    count += 1;
  }
  for (const val of Object.values(capabilityStates)) {
    if (val !== "unchanged") count += 1;
  }
  if (autoEligible.value !== "unchanged") count += 1;
  if (qualityTier.value !== "unchanged") count += 1;
  if (
    routingAssignmentsMode.value === "clear" ||
    (routingAssignmentsMode.value === "set" && selectedRoutingModes.value.length > 0)
  ) {
    count += 1;
  }
  if (
    timeoutMode.value === "clear" ||
    (timeoutMode.value === "set" && typeof timeoutValue.value === "number")
  ) {
    count += 1;
  }
  if (
    maxRetriesMode.value === "clear" ||
    (maxRetriesMode.value === "set" && typeof maxRetriesValue.value === "number")
  ) {
    count += 1;
  }
  return count;
});

const canSubmit = computed(
  () =>
    !isSaving.value &&
    props.selectedModels.length > 0 &&
    pendingChangeCount.value > 0 &&
    providerChangeValid.value
);

const previewNames = computed(() => props.selectedModels.slice(0, 4).map((m) => m.name));
const remainingPreviewCount = computed(() => Math.max(0, props.selectedModels.length - 4));

function buildPayload(): ModelBatchUpdateRequest {
  const payload: ModelBatchUpdateRequest = {
    names: props.selectedModels.map((m) => m.name),
  };

  if (providerAction.value !== "unchanged" && targetProviderName.value) {
    payload.provider_operation = {
      action: providerAction.value,
      provider_name: targetProviderName.value,
      ...(providerAction.value === "add"
        ? {
            provider_model_name_template: upstreamTemplate.value.trim() || "{name}",
            priority: typeof targetPriority.value === "number" ? targetPriority.value : 0,
            weight: typeof targetWeight.value === "number" ? targetWeight.value : 1,
          }
        : {}),
      ...(providerAction.value === "update_priority"
        ? {
            ...(typeof targetPriority.value === "number" ? { priority: targetPriority.value } : {}),
            ...(typeof targetWeight.value === "number" ? { weight: targetWeight.value } : {}),
          }
        : {}),
    };
  }

  if (statusChoice.value === "clear") payload.status = null;
  else if (statusChoice.value !== "unchanged") payload.status = statusChoice.value;

  if (familyMode.value === "clear") payload.family = null;
  else if (familyMode.value === "set" && familyValue.value.trim()) {
    payload.family = familyValue.value.trim();
  }

  for (const [cap, state] of Object.entries(capabilityStates) as [ModelCapability, TriState][]) {
    if (state === "unchanged") continue;
    const field = CAPABILITY_FIELD_MAP[cap];
    (payload as unknown as Record<string, unknown>)[field] = state === "on";
  }

  if (autoEligible.value !== "unchanged") payload.auto_eligible = autoEligible.value === "on";
  if (qualityTier.value === "clear") payload.quality_tier = null;
  else if (qualityTier.value !== "unchanged") payload.quality_tier = qualityTier.value;

  if (routingAssignmentsMode.value === "clear") {
    payload.routing_assignments = null;
  } else if (routingAssignmentsMode.value === "set" && selectedRoutingModes.value.length > 0) {
    payload.routing_assignments = [...selectedRoutingModes.value];
  }

  if (timeoutMode.value === "clear") payload.timeout = null;
  else if (timeoutMode.value === "set" && typeof timeoutValue.value === "number") {
    payload.timeout = timeoutValue.value;
  }

  if (maxRetriesMode.value === "clear") payload.max_retries = null;
  else if (maxRetriesMode.value === "set" && typeof maxRetriesValue.value === "number") {
    payload.max_retries = maxRetriesValue.value;
  }

  return payload;
}

async function applyBatchEdit() {
  if (!canSubmit.value) return;
  isSaving.value = true;
  try {
    const res = await modelStore.batchUpdateModels(buildPayload());

    const parts: string[] = [];
    if (res.updated_count > 0) {
      parts.push(t("models.batchEdit.resultUpdated", { count: res.updated_count }));
    }
    if (res.skipped_count > 0) {
      parts.push(t("models.batchEdit.resultSkipped", { count: res.skipped_count }));
    }
    if (res.failed_count > 0) {
      parts.push(t("models.batchEdit.resultFailed", { count: res.failed_count }));
    }

    if (res.failed_count > 0 && res.updated_count === 0) {
      toast.error(t("models.batchEdit.failedTitle"), {
        description: res.failed[0]?.reason || parts.join(" · "),
      });
      return;
    }

    if (res.failed_count > 0) {
      toast.warning(t("models.batchEdit.partialSuccessTitle"), {
        description: `${parts.join(" · ")} — ${res.failed[0]?.name}: ${res.failed[0]?.reason}`,
      });
    } else {
      toast.success(t("models.batchEdit.successTitle"), {
        description: parts.join(" · "),
      });
    }

    emit("applied");
    emit("update:open", false);
  } catch (e) {
    toast.error(t("models.batchEdit.failedTitle"), {
      description: getErrorMessage(e),
    });
  } finally {
    isSaving.value = false;
  }
}

function requestOpen(value: boolean) {
  if (!value && isSaving.value) return;
  emit("update:open", value);
}
</script>

<template>
  <Dialog :open="open" @update:open="requestOpen">
    <DialogContent size="lg" layout="flush" scroll>
      <DialogHeader
        variant="band"
        :icon="SlidersHorizontal"
        :title="t('models.batchEdit.title', { count: selectedModels.length })"
        :description="t('models.batchEdit.description')"
      />

      <!-- Selected models preview strip -->
      <div
        class="flex flex-wrap items-center gap-1.5 border-b border-border/60 bg-muted/15 px-4 py-2 sm:px-6"
      >
        <span class="text-[11px] text-muted-foreground mr-1">
          {{ t("models.batchEdit.targetModels") }}:
        </span>
        <Badge
          v-for="name in previewNames"
          :key="name"
          variant="outline"
          class="font-mono text-[11px] font-normal px-2 py-0"
        >
          {{ name }}
        </Badge>
        <span
          v-if="remainingPreviewCount > 0"
          class="font-mono text-[11px] text-muted-foreground tabular-nums"
        >
          +{{ remainingPreviewCount }}
        </span>
      </div>

      <Tabs v-model="activeTab" class="flex min-h-0 flex-1 flex-col">
        <div class="shrink-0 px-4 pt-3 sm:px-6">
          <TabsList class="grid w-full grid-cols-3">
            <TabsTrigger value="providers">{{ t("models.batchEdit.tabProviders") }}</TabsTrigger>
            <TabsTrigger value="capabilities">
              {{ t("models.batchEdit.tabCapabilities") }}
            </TabsTrigger>
            <TabsTrigger value="routing">{{ t("models.batchEdit.tabRouting") }}</TabsTrigger>
          </TabsList>
        </div>

        <div class="min-h-0 flex-1 overflow-y-auto px-4 py-4 sm:px-6">
          <!-- Tab 1: Providers -->
          <TabsContent value="providers" class="mt-0 space-y-4">
            <div class="space-y-2">
              <Label class="text-xs font-medium text-muted-foreground">
                {{ t("models.batchEdit.providerActionLabel") }}
              </Label>
              <SegmentedControl size="sm" fill>
                <SegmentedControlItem
                  :active="providerAction === 'unchanged'"
                  @click="providerAction = 'unchanged'"
                >
                  {{ t("models.batchEdit.unchanged") }}
                </SegmentedControlItem>
                <SegmentedControlItem
                  :active="providerAction === 'add'"
                  @click="providerAction = 'add'"
                >
                  {{ t("models.batchEdit.providerAdd") }}
                </SegmentedControlItem>
                <SegmentedControlItem
                  :active="providerAction === 'remove'"
                  @click="providerAction = 'remove'"
                >
                  {{ t("models.batchEdit.providerRemove") }}
                </SegmentedControlItem>
                <SegmentedControlItem
                  :active="providerAction === 'update_priority'"
                  @click="providerAction = 'update_priority'"
                >
                  {{ t("models.batchEdit.providerUpdatePriority") }}
                </SegmentedControlItem>
              </SegmentedControl>
            </div>

            <div v-if="providerAction !== 'unchanged'" class="flight-card space-y-4 p-4">
              <div class="grid gap-2">
                <Label for="batch-provider-select">{{ t("models.provider") }}</Label>
                <Select v-model="targetProviderName">
                  <SelectTrigger id="batch-provider-select" class="w-full bg-background">
                    <SelectValue :placeholder="t('placeholders.selectProvider')" />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem
                      v-for="opt in providerSelectOptions"
                      :key="opt.name"
                      :value="opt.name"
                    >
                      <span class="inline-flex items-center gap-2">
                        <BrandMark :icon="opt.icon" :label="opt.name" size="xs" />
                        <span>{{ opt.name }}</span>
                      </span>
                    </SelectItem>
                  </SelectContent>
                </Select>
                <p v-if="providerAction === 'remove'" class="text-[11px] text-muted-foreground">
                  {{ t("models.batchEdit.providerRemoveHint") }}
                </p>
              </div>

              <div v-if="providerAction === 'add'" class="grid gap-2">
                <Label for="batch-upstream-template">
                  {{ t("models.batchEdit.upstreamTemplateLabel") }}
                </Label>
                <Input
                  id="batch-upstream-template"
                  v-model="upstreamTemplate"
                  class="font-mono text-xs bg-background"
                  placeholder="{name}"
                />
                <p class="text-[11px] text-muted-foreground">
                  {{ t("models.batchEdit.upstreamTemplateHint") }}
                </p>
              </div>

              <div
                v-if="providerAction === 'add' || providerAction === 'update_priority'"
                class="grid grid-cols-1 gap-4 sm:grid-cols-2"
              >
                <div class="grid gap-2">
                  <Label for="batch-priority">{{ t("models.priority") }}</Label>
                  <NumberInput
                    id="batch-priority"
                    v-model.number="targetPriority"
                    class="bg-background"
                    :placeholder="
                      providerAction === 'update_priority' ? t('models.batchEdit.unchanged') : '0'
                    "
                    min="0"
                  />
                </div>
                <div class="grid gap-2">
                  <Label for="batch-weight">{{ t("models.weight") }}</Label>
                  <NumberInput
                    id="batch-weight"
                    v-model.number="targetWeight"
                    class="bg-background"
                    :placeholder="
                      providerAction === 'update_priority' ? t('models.batchEdit.unchanged') : '1'
                    "
                    min="0"
                    step="0.5"
                  />
                </div>
              </div>
            </div>
          </TabsContent>

          <!-- Tab 2: Capabilities & Metadata -->
          <TabsContent value="capabilities" class="mt-0 space-y-5">
            <!-- Metadata -->
            <div class="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div class="space-y-2">
                <Label class="text-xs font-medium">{{ t("models.modelStatus") }}</Label>
                <Select v-model="statusChoice">
                  <SelectTrigger class="w-full bg-background">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="unchanged">{{ t("models.batchEdit.unchanged") }}</SelectItem>
                    <SelectItem value="clear">{{ t("models.batchEdit.clearValue") }}</SelectItem>
                    <SelectItem value="beta">{{ t("models.lifecycleBeta") }}</SelectItem>
                    <SelectItem value="deprecated">{{
                      t("models.lifecycleDeprecated")
                    }}</SelectItem>
                  </SelectContent>
                </Select>
              </div>

              <div class="space-y-2">
                <Label class="text-xs font-medium">{{ t("models.modelFamily") }}</Label>
                <div class="flex items-center gap-2">
                  <Select v-model="familyMode">
                    <SelectTrigger
                      class="bg-background"
                      :class="familyMode === 'set' ? 'w-32 shrink-0' : 'w-full'"
                    >
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="unchanged">
                        {{ t("models.batchEdit.unchanged") }}
                      </SelectItem>
                      <SelectItem value="set">{{ t("models.batchEdit.setValue") }}</SelectItem>
                      <SelectItem value="clear">{{ t("models.batchEdit.clearValue") }}</SelectItem>
                    </SelectContent>
                  </Select>
                  <Input
                    v-if="familyMode === 'set'"
                    v-model="familyValue"
                    :placeholder="t('models.batchEdit.familyPlaceholder')"
                    class="font-mono text-xs"
                  />
                </div>
              </div>
            </div>

            <!-- Capabilities that gate routing or endpoint requests -->
            <div class="space-y-2.5">
              <p
                class="text-[11px] font-semibold uppercase tracking-[0.05em] text-muted-foreground"
              >
                {{ t("models.capGatingHeader") }}
              </p>
              <div class="grid grid-cols-1 gap-2 sm:grid-cols-2">
                <div
                  v-for="cap in GATING_CAPABILITIES"
                  :key="cap"
                  class="flex items-center justify-between gap-2 rounded-lg border border-border/55 px-3 py-2 transition-colors"
                  :class="
                    capabilityStates[cap] !== 'unchanged'
                      ? 'border-primary/45 bg-primary/15'
                      : 'bg-muted/10'
                  "
                >
                  <span class="flex min-w-0 items-center gap-2 text-xs font-medium">
                    <component
                      :is="CAPABILITY_META[cap].icon"
                      class="size-3.5 shrink-0"
                      :class="CAPABILITY_META[cap].iconClass"
                    />
                    <span class="truncate">{{ t(CAPABILITY_META[cap].labelKey) }}</span>
                  </span>
                  <SegmentedControl size="sm" class="shrink-0">
                    <SegmentedControlItem
                      :active="capabilityStates[cap] === 'unchanged'"
                      :aria-label="t('models.batchEdit.unchanged')"
                      :title="t('models.batchEdit.unchanged')"
                      @click="capabilityStates[cap] = 'unchanged'"
                    >
                      —
                    </SegmentedControlItem>
                    <SegmentedControlItem
                      :active="capabilityStates[cap] === 'on'"
                      @click="capabilityStates[cap] = 'on'"
                    >
                      {{ t("models.batchEdit.on") }}
                    </SegmentedControlItem>
                    <SegmentedControlItem
                      :active="capabilityStates[cap] === 'off'"
                      @click="capabilityStates[cap] = 'off'"
                    >
                      {{ t("models.batchEdit.off") }}
                    </SegmentedControlItem>
                  </SegmentedControl>
                </div>
              </div>
            </div>

            <!-- Catalog-only modality flags: no endpoint is gated by these -->
            <div class="space-y-2.5">
              <p
                class="text-[11px] font-semibold uppercase tracking-[0.05em] text-muted-foreground"
              >
                {{ t("models.capCatalogOnlyHeader") }}
              </p>
              <div class="grid grid-cols-1 gap-2 sm:grid-cols-2">
                <div
                  v-for="cap in CATALOG_ONLY_CAPABILITIES"
                  :key="cap"
                  class="flex items-center justify-between gap-2 rounded-lg border border-border/55 px-3 py-2 transition-colors"
                  :class="
                    capabilityStates[cap] !== 'unchanged'
                      ? 'border-primary/45 bg-primary/15'
                      : 'bg-muted/10'
                  "
                >
                  <span class="flex min-w-0 items-center gap-2 text-xs font-medium">
                    <component
                      :is="CAPABILITY_META[cap].icon"
                      class="size-3.5 shrink-0"
                      :class="CAPABILITY_META[cap].iconClass"
                    />
                    <span class="truncate">{{ t(CAPABILITY_META[cap].labelKey) }}</span>
                  </span>
                  <SegmentedControl size="sm" class="shrink-0">
                    <SegmentedControlItem
                      :active="capabilityStates[cap] === 'unchanged'"
                      :aria-label="t('models.batchEdit.unchanged')"
                      :title="t('models.batchEdit.unchanged')"
                      @click="capabilityStates[cap] = 'unchanged'"
                    >
                      —
                    </SegmentedControlItem>
                    <SegmentedControlItem
                      :active="capabilityStates[cap] === 'on'"
                      @click="capabilityStates[cap] = 'on'"
                    >
                      {{ t("models.batchEdit.on") }}
                    </SegmentedControlItem>
                    <SegmentedControlItem
                      :active="capabilityStates[cap] === 'off'"
                      @click="capabilityStates[cap] = 'off'"
                    >
                      {{ t("models.batchEdit.off") }}
                    </SegmentedControlItem>
                  </SegmentedControl>
                </div>
              </div>
            </div>

            <!-- Informational capabilities -->
            <div class="space-y-2.5">
              <p
                class="text-[11px] font-semibold uppercase tracking-[0.05em] text-muted-foreground"
              >
                {{ t("models.capInfoHeader") }}
              </p>
              <div class="grid grid-cols-1 gap-2 sm:grid-cols-2">
                <div
                  v-for="cap in INFO_CAPABILITIES"
                  :key="cap"
                  class="flex items-center justify-between gap-2 rounded-lg border border-border/55 px-3 py-2 transition-colors"
                  :class="
                    capabilityStates[cap] !== 'unchanged'
                      ? 'border-primary/45 bg-primary/15'
                      : 'bg-muted/10'
                  "
                >
                  <span class="flex min-w-0 items-center gap-2 text-xs font-medium">
                    <component
                      :is="CAPABILITY_META[cap].icon"
                      class="size-3.5 shrink-0"
                      :class="CAPABILITY_META[cap].iconClass"
                    />
                    <span class="truncate">{{ t(CAPABILITY_META[cap].labelKey) }}</span>
                  </span>
                  <SegmentedControl size="sm" class="shrink-0">
                    <SegmentedControlItem
                      :active="capabilityStates[cap] === 'unchanged'"
                      :aria-label="t('models.batchEdit.unchanged')"
                      :title="t('models.batchEdit.unchanged')"
                      @click="capabilityStates[cap] = 'unchanged'"
                    >
                      —
                    </SegmentedControlItem>
                    <SegmentedControlItem
                      :active="capabilityStates[cap] === 'on'"
                      @click="capabilityStates[cap] = 'on'"
                    >
                      {{ t("models.batchEdit.on") }}
                    </SegmentedControlItem>
                    <SegmentedControlItem
                      :active="capabilityStates[cap] === 'off'"
                      @click="capabilityStates[cap] = 'off'"
                    >
                      {{ t("models.batchEdit.off") }}
                    </SegmentedControlItem>
                  </SegmentedControl>
                </div>
              </div>
            </div>
          </TabsContent>

          <!-- Tab 3: Routing & Policy -->
          <TabsContent value="routing" class="mt-0 space-y-4">
            <div class="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div class="space-y-2">
                <Label class="text-xs font-medium">{{ t("models.autoEligible") }}</Label>
                <SegmentedControl size="sm" fill>
                  <SegmentedControlItem
                    :active="autoEligible === 'unchanged'"
                    @click="autoEligible = 'unchanged'"
                  >
                    {{ t("models.batchEdit.unchanged") }}
                  </SegmentedControlItem>
                  <SegmentedControlItem
                    :active="autoEligible === 'on'"
                    @click="autoEligible = 'on'"
                  >
                    {{ t("models.batchEdit.on") }}
                  </SegmentedControlItem>
                  <SegmentedControlItem
                    :active="autoEligible === 'off'"
                    @click="autoEligible = 'off'"
                  >
                    {{ t("models.batchEdit.off") }}
                  </SegmentedControlItem>
                </SegmentedControl>
              </div>

              <div class="space-y-2">
                <Label class="text-xs font-medium">{{ t("models.qualityTier") }}</Label>
                <Select v-model="qualityTier">
                  <SelectTrigger class="w-full bg-background">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="unchanged">{{ t("models.batchEdit.unchanged") }}</SelectItem>
                    <SelectItem value="clear">{{
                      t("models.batchEdit.qualityTierAutoClear")
                    }}</SelectItem>
                    <SelectItem value="ECONOMY">{{ modelTierLabel(t, "ECONOMY") }}</SelectItem>
                    <SelectItem value="BALANCED">{{ modelTierLabel(t, "BALANCED") }}</SelectItem>
                    <SelectItem value="PREMIUM">{{ modelTierLabel(t, "PREMIUM") }}</SelectItem>
                  </SelectContent>
                </Select>
                <p class="text-[11px] text-muted-foreground leading-normal">
                  {{ t("models.batchEdit.qualityTierHint") }}
                </p>
              </div>
            </div>

            <div class="space-y-2">
              <Label class="text-xs font-medium">{{ t("models.routingAssignments") }}</Label>
              <div class="flex flex-wrap items-center gap-2">
                <Select v-model="routingAssignmentsMode">
                  <SelectTrigger
                    class="bg-background"
                    :class="routingAssignmentsMode === 'set' ? 'w-40 shrink-0' : 'w-full sm:w-48'"
                  >
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="unchanged">{{ t("models.batchEdit.unchanged") }}</SelectItem>
                    <SelectItem value="set">{{ t("models.batchEdit.setValue") }}</SelectItem>
                    <SelectItem value="clear">{{ t("models.batchEdit.allModesClear") }}</SelectItem>
                  </SelectContent>
                </Select>
                <div v-if="routingAssignmentsMode === 'set'" class="flex items-center gap-1.5">
                  <button
                    v-for="mode in ROUTING_MODES"
                    :key="mode"
                    type="button"
                    :class="[
                      FILTER_CHIP_BASE,
                      filterChipClass(selectedRoutingModes.includes(mode)),
                      'font-mono',
                    ]"
                    :aria-pressed="selectedRoutingModes.includes(mode)"
                    @click="toggleRoutingMode(mode)"
                  >
                    {{ mode }}
                  </button>
                </div>
              </div>
            </div>

            <div class="grid grid-cols-1 gap-4 border-t border-border/60 pt-4 sm:grid-cols-2">
              <div class="space-y-2">
                <Label class="text-xs font-medium">{{ t("models.batchEdit.timeoutLabel") }}</Label>
                <div class="flex items-center gap-2">
                  <Select v-model="timeoutMode">
                    <SelectTrigger
                      class="bg-background"
                      :class="timeoutMode === 'set' ? 'w-32 shrink-0' : 'w-full'"
                    >
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="unchanged">
                        {{ t("models.batchEdit.unchanged") }}
                      </SelectItem>
                      <SelectItem value="set">{{ t("models.batchEdit.setValue") }}</SelectItem>
                      <SelectItem value="clear">{{ t("models.batchEdit.clearValue") }}</SelectItem>
                    </SelectContent>
                  </Select>
                  <NumberInput
                    v-if="timeoutMode === 'set'"
                    v-model.number="timeoutValue"
                    min="0"
                    step="1"
                    placeholder="60"
                  />
                </div>
              </div>

              <div class="space-y-2">
                <Label class="text-xs font-medium">{{
                  t("models.batchEdit.maxRetriesLabel")
                }}</Label>
                <div class="flex items-center gap-2">
                  <Select v-model="maxRetriesMode">
                    <SelectTrigger
                      class="bg-background"
                      :class="maxRetriesMode === 'set' ? 'w-32 shrink-0' : 'w-full'"
                    >
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="unchanged">
                        {{ t("models.batchEdit.unchanged") }}
                      </SelectItem>
                      <SelectItem value="set">{{ t("models.batchEdit.setValue") }}</SelectItem>
                      <SelectItem value="clear">{{ t("models.batchEdit.clearValue") }}</SelectItem>
                    </SelectContent>
                  </Select>
                  <NumberInput
                    v-if="maxRetriesMode === 'set'"
                    v-model.number="maxRetriesValue"
                    min="0"
                    step="1"
                    placeholder="3"
                  />
                </div>
              </div>
            </div>
          </TabsContent>
        </div>
      </Tabs>

      <DialogFooter variant="bar">
        <div class="flex w-full flex-wrap items-center justify-between gap-3">
          <div class="flex items-center gap-2 text-xs text-muted-foreground tabular-nums">
            <span>
              {{
                pendingChangeCount > 0
                  ? t("models.batchEdit.changesSummary", {
                      changes: pendingChangeCount,
                      models: selectedModels.length,
                    })
                  : t("models.batchEdit.noChanges")
              }}
            </span>
            <Button
              v-if="pendingChangeCount > 0"
              variant="ghost"
              size="sm"
              class="h-7 px-2 text-xs text-muted-foreground hover:text-foreground"
              @click="resetForm"
            >
              <RotateCcw class="size-3" />
              {{ t("models.batchEdit.reset") }}
            </Button>
          </div>

          <div class="flex items-center gap-2">
            <Button variant="outline" :disabled="isSaving" @click="requestOpen(false)">
              {{ t("common.cancel") }}
            </Button>
            <Button :disabled="!canSubmit" @click="applyBatchEdit">
              <Loader2 v-if="isSaving" class="size-4 animate-spin" />
              {{
                isSaving
                  ? t("models.batchEdit.saving")
                  : t("models.batchEdit.apply", { count: selectedModels.length })
              }}
            </Button>
          </div>
        </div>
      </DialogFooter>
    </DialogContent>
  </Dialog>
</template>
