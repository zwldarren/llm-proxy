<script setup lang="ts">
import { Box, Check, ChevronDown, Pencil, Plus, Settings, TriangleAlert, X } from "@lucide/vue";
import { computed, nextTick, ref, watch } from "vue";
import { useI18n } from "vue-i18n";
import BrandMark from "@/components/common/BrandMark.vue";
import ProviderModelSelector from "@/components/common/ProviderModelSelector.vue";
import ParameterOverridesBuilder from "@/components/config/ParameterOverridesBuilder.vue";
import CapabilityToggle from "@/components/models/CapabilityToggle.vue";
import PricingTierEditor from "@/components/models/PricingTierEditor.vue";
import PricingTimeWindowEditor from "@/components/models/PricingTimeWindowEditor.vue";
import ServiceTierPricingEditor from "@/components/models/ServiceTierPricingEditor.vue";
import { filterChipClass } from "@/components/models/chipStyles";
import { CAPABILITY_META, INFO_CAPABILITIES } from "@/components/plaza/capabilities";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { NumberInput } from "@/components/ui/number-input";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Sheet, SheetContent, SheetFooter, SheetHeader } from "@/components/ui/sheet";
import { Switch } from "@/components/ui/switch";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Textarea } from "@/components/ui/textarea";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import {
  CATALOG_ONLY_CAPABILITIES,
  GATING_CAPABILITIES,
  type ModelFieldErrors,
  type ModelFormTab,
  type useModelForm,
} from "@/composables/useModelForm";
import {
  ROUTING_CAPABILITY_KEYS,
  ROUTING_EFFORT_KEYS,
  ROUTING_MODES,
  ROUTING_TIER_KEYS,
} from "@/constants/model";
import { modelIcon } from "@/utils/icons";
import { modelTierLabel } from "@/utils/modelTier";
import type { ModelRoutingProfileRead, ProviderRead } from "@/types/schemas";

const props = withDefaults(
  defineProps<{
    open: boolean;
    isEditing: boolean;
    isSaving: boolean;
    isLoading: boolean;
    providers: ProviderRead[];
    providersReady: boolean;
    modelForm: ReturnType<typeof useModelForm>;
    routingProfile?: ModelRoutingProfileRead | null;
    validationErrors?: ModelFieldErrors;
  }>(),
  { routingProfile: null, validationErrors: () => ({}) }
);

const emit = defineEmits<{
  "update:open": [value: boolean];
  close: [];
  save: [];
  "go-to-providers": [];
}>();

const { t } = useI18n();

function capabilityValue(key: string): number | null {
  const v = newModel.value.routing_capabilities?.[key];
  return typeof v === "number" ? v : null;
}

function capabilityPlaceholder(key: string): string {
  const synced = props.routingProfile?.synced_task_capabilities?.[key];
  if (typeof synced === "number") {
    return t("models.routingSyncedPlaceholder", { score: synced.toFixed(2) });
  }
  return "—";
}

const routingSourceLabel = computed(() => {
  const source = props.routingProfile?.quality_tier_source;
  if (source === "manual") return t("models.routingSourceManual");
  if (source === "benchmark") return t("models.routingSourceBenchmark");
  if (source === "price") return t("models.routingSourcePrice");
  return "";
});

function setCapabilityPrior(key: string, value: number | null) {
  const next = { ...(newModel.value.routing_capabilities ?? {}) };
  if (value === null || value === undefined || Number.isNaN(value)) {
    delete next[key];
  } else {
    next[key] = Math.max(0, Math.min(1, value));
  }
  newModel.value.routing_capabilities = Object.keys(next).length > 0 ? next : null;
}

const benchmarkPopoverOpen = ref(false);
const benchmarkTargetDraft = ref("");
const benchmarkTargetDraftError = ref("");
const benchmarkTargetInputRef = ref<InstanceType<typeof Input> | null>(null);

const benchmarkTargetHasOverride = computed(() =>
  Boolean(newModel.value.routing_benchmark_slug?.trim())
);

const benchmarkTargetLabel = computed(
  () =>
    newModel.value.routing_benchmark_slug?.trim() ||
    props.routingProfile?.matched_slug ||
    t("models.routingBenchmarkAutoLabel")
);

const benchmarkSlugOverrideUnmatched = computed(() => {
  const draft = (newModel.value.routing_benchmark_slug ?? "").trim();
  const profile = props.routingProfile;
  if (!draft || !profile) return false;
  const saved = profile.benchmark_slug_override?.trim() ?? "";
  return saved === draft && !profile.matched_slug && profile.synced_overall_prior == null;
});

watch(benchmarkTargetDraft, () => {
  benchmarkTargetDraftError.value = "";
  clearFieldError("routing_benchmark_slug");
});

function setBenchmarkPopoverOpen(open: boolean) {
  if (open && !newModel.value.auto_eligible) return;
  if (open) {
    benchmarkTargetDraft.value = newModel.value.routing_benchmark_slug ?? "";
    benchmarkTargetDraftError.value = "";
  }
  benchmarkPopoverOpen.value = open;
}

function focusBenchmarkTargetInput(event?: Event) {
  event?.preventDefault();
  void nextTick(() => {
    const input = benchmarkTargetInputRef.value?.$el;
    if (input instanceof HTMLInputElement) {
      input.focus();
      input.select();
    }
  });
}

function commitBenchmarkTargetEdit() {
  const trimmed = benchmarkTargetDraft.value.trim();
  if (trimmed && (trimmed.length > 200 || /\s/.test(trimmed))) {
    benchmarkTargetDraftError.value = t("models.routingBenchmarkSlugInvalid");
    focusBenchmarkTargetInput();
    return;
  }
  newModel.value.routing_benchmark_slug = trimmed || null;
  clearFieldError("routing_benchmark_slug");
  benchmarkPopoverOpen.value = false;
}

function clearBenchmarkTargetDraft() {
  benchmarkTargetDraft.value = "";
  focusBenchmarkTargetInput();
}

function resetBenchmarkTargetEdit() {
  newModel.value.routing_benchmark_slug = null;
  benchmarkTargetDraft.value = "";
  clearFieldError("routing_benchmark_slug");
  benchmarkPopoverOpen.value = false;
}

function effortValue(tier: string): string {
  return newModel.value.routing_effort_by_tier?.[tier] ?? "unset";
}

function setEffortForTier(tier: string, value: unknown) {
  const next = { ...(newModel.value.routing_effort_by_tier ?? {}) };
  if (!value || value === "unset") {
    delete next[tier];
  } else {
    next[tier] = String(value);
  }
  newModel.value.routing_effort_by_tier = Object.keys(next).length > 0 ? next : null;
}

const {
  form: newModel,
  parameterOverrides,
  getCapability,
  setCapability,
  addProvider,
  removeProvider,
  openProviderEditDialog,
  descriptionModel,
  statusModel,
  familyModel,
  knowledgeModel,
  releaseDateModel,
} = props.modelForm;

const AUTO_QUALITY_TIER = "auto";

const advancedOverridesOpen = ref(false);

// Select has no null-valued item, so the "auto" sentinel maps to a null
// quality_tier override and the server derives the tier from price and benchmarks.
const qualityTierModel = computed({
  get: () => newModel.value.quality_tier || AUTO_QUALITY_TIER,
  set: (value: string) => {
    newModel.value.quality_tier =
      !value || value === AUTO_QUALITY_TIER ? null : (value as "ECONOMY" | "BALANCED" | "PREMIUM");
  },
});

const hasAdvancedOverride = computed(
  () =>
    Boolean(newModel.value.quality_tier) ||
    Object.keys(newModel.value.routing_capabilities ?? {}).length > 0
);

const activeTab = ref<ModelFormTab>("general");
const fieldErrors = ref<ModelFieldErrors>({});
const formBodyRef = ref<HTMLElement | null>(null);

watch(
  () => props.open,
  (open) => {
    if (open) {
      activeTab.value = "general";
      benchmarkPopoverOpen.value = false;
      fieldErrors.value = { ...props.validationErrors };
    }
  }
);

watch(
  () => props.validationErrors,
  async (errors) => {
    fieldErrors.value = { ...errors };
    const firstEntry = Object.entries(errors)[0];
    if (!firstEntry) return;
    const [field, info] = firstEntry;
    activeTab.value = info.tab;
    if (field === "routing_capabilities") advancedOverridesOpen.value = true;
    if (field === "routing_benchmark_slug") setBenchmarkPopoverOpen(true);
    await nextTick();
    focusField(field);
  }
);

const FOCUSABLE_SELECTOR =
  'input:not([disabled]), button:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

/** Focus the input itself for section-level errors, else its first editable control. */
function focusField(field: string) {
  const root = formBodyRef.value;
  if (!root) return;
  const scope = root.querySelector<HTMLElement>(`[data-model-field="${field}"]`);
  if (!scope) return;
  const target = scope.matches(FOCUSABLE_SELECTOR)
    ? scope
    : (scope.querySelector<HTMLElement>("input:not([disabled])") ??
      scope.querySelector<HTMLElement>(FOCUSABLE_SELECTOR));
  target?.scrollIntoView?.({ block: "center" });
  target?.focus();
}

function fieldErrorText(field: string): string {
  const error = fieldErrors.value[field];
  return error ? t(error.messageKey, error.params ?? {}) : "";
}

function fieldErrorId(field: string): string {
  return `model-error-${field.replace(/[^a-zA-Z0-9_-]/g, "-")}`;
}

/** Attrs bundle shared by field inputs: invalid flag, describedby and focus hook. */
function fieldErrorAttrs(field: string, helpId?: string) {
  return {
    "data-model-field": field,
    "aria-invalid": fieldErrors.value[field] ? true : undefined,
    "aria-describedby":
      [fieldErrors.value[field] ? fieldErrorId(field) : null, helpId ?? null]
        .filter(Boolean)
        .join(" ") || undefined,
  };
}

function clearFieldError(field: string) {
  if (!fieldErrors.value[field]) return;
  const next = { ...fieldErrors.value };
  delete next[field];
  fieldErrors.value = next;
}

watch(
  () => newModel.value.providers,
  () => {
    for (const key of Object.keys(fieldErrors.value)) {
      if (key.startsWith("providers")) clearFieldError(key);
    }
  },
  { deep: true }
);
watch(
  () => newModel.value.pricing_tiers,
  () => clearFieldError("pricing_tiers"),
  { deep: true }
);
watch(
  () => newModel.value.pricing_time_windows,
  () => clearFieldError("pricing_time_windows"),
  { deep: true }
);
watch(
  () => newModel.value.routing_capabilities,
  () => clearFieldError("routing_capabilities"),
  { deep: true }
);
watch(
  () => newModel.value.routing_benchmark_slug,
  () => clearFieldError("routing_benchmark_slug")
);
watch(
  () => newModel.value.auto_eligible,
  (eligible) => {
    if (!eligible) benchmarkPopoverOpen.value = false;
  }
);
</script>

<template>
  <!-- Create/Edit Sheet (slides in from the right) -->
  <Sheet :open="open" @update:open="emit('update:open', $event)">
    <SheetContent side="right" size="xl">
      <SheetHeader
        :icon="Box"
        :title="isEditing ? t('models.editModel') : t('models.addModel')"
        :description="
          isEditing ? t('models.editModelDescription') : t('models.addModelDescription')
        "
      />

      <Tabs v-model="activeTab" class="flex-1 flex flex-col min-h-0 w-full">
        <div class="px-4 sm:px-6 pt-4 shrink-0">
          <TabsList class="grid h-auto w-full grid-cols-2 gap-1 sm:grid-cols-3 lg:grid-cols-6">
            <TabsTrigger value="general">{{ t("common.general") }}</TabsTrigger>
            <TabsTrigger value="capabilities">{{ t("common.capabilities") }}</TabsTrigger>
            <TabsTrigger value="pricing">{{ t("common.pricing") }}</TabsTrigger>
            <TabsTrigger value="routing">{{ t("common.routing") }}</TabsTrigger>
            <TabsTrigger value="overrides">{{ t("common.overrides") }}</TabsTrigger>
            <TabsTrigger value="advanced">{{ t("models.catalogTab") }}</TabsTrigger>
          </TabsList>
        </div>

        <div ref="formBodyRef" class="flex-1 overflow-y-auto px-4 sm:px-6 py-4">
          <TabsContent value="general" class="space-y-4 mt-0">
            <div class="grid gap-2">
              <Label for="modelName"
                >{{ t("models.modelName") }} <span class="text-status-error">*</span></Label
              >
              <Input
                id="modelName"
                v-model="newModel.name"
                :placeholder="t('placeholders.modelName')"
                v-bind="fieldErrorAttrs('name', 'modelNameHelp')"
                @update:model-value="clearFieldError('name')"
              />
              <p id="modelNameHelp" class="text-[11px] text-muted-foreground">
                {{ t("models.modelNameHelperText") }}
              </p>
              <p
                v-if="fieldErrors.name"
                :id="fieldErrorId('name')"
                role="alert"
                class="text-xs text-status-error"
              >
                {{ fieldErrorText("name") }}
              </p>
            </div>

            <div class="space-y-3" data-model-field="providers">
              <!-- A model without an upstream cannot route. The mapping row's
                   provider selector used to appear empty with no explanation. -->
              <div
                v-if="providersReady && providers.length === 0"
                class="flex flex-col gap-3 rounded-lg border border-border/60 bg-muted/20 p-3.5 sm:flex-row sm:items-center sm:justify-between"
              >
                <div class="min-w-0">
                  <p class="text-sm font-medium text-foreground">
                    {{ t("models.noProvidersTitle") }}
                  </p>
                  <p class="mt-0.5 text-xs leading-normal text-muted-foreground">
                    {{ t("models.noProvidersHint") }}
                  </p>
                </div>
                <Button
                  variant="outline"
                  size="sm"
                  class="shrink-0"
                  @click="emit('go-to-providers')"
                >
                  {{ t("models.configureProvider") }}
                </Button>
              </div>

              <div class="flex items-center justify-between">
                <Label class="text-sm font-medium"
                  >{{ t("models.providers") }} <span class="text-status-error">*</span></Label
                >
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  :disabled="providers.length === 0"
                  @click="addProvider"
                  class="h-7 text-[11px]"
                >
                  <Plus class="w-3 h-3 mr-1" />
                  {{ t("models.addProvider") }}
                </Button>
              </div>

              <div class="flight-card overflow-hidden">
                <div
                  v-if="newModel.providers.length > 0"
                  class="hidden gap-3 border-b border-border/60 bg-muted/30 px-3 py-2 text-[11px] font-medium uppercase tracking-wider text-muted-foreground sm:grid"
                  :class="
                    newModel.providers.length > 1
                      ? 'sm:grid-cols-[1.5fr_2fr_72px_72px_88px]'
                      : 'sm:grid-cols-[1.5fr_2fr_72px_88px]'
                  "
                >
                  <div>{{ t("models.provider") }}</div>
                  <div>{{ t("models.providerModelName") }}</div>
                  <div class="text-center">{{ t("models.priority") }}</div>
                  <div v-if="newModel.providers.length > 1" class="text-center">
                    {{ t("models.weight") }}
                  </div>
                  <div class="text-right">{{ t("common.actions") }}</div>
                </div>

                <div class="divide-y divide-border/60 border-b border-border/60">
                  <div
                    v-for="(p, index) in newModel.providers"
                    :key="index"
                    class="grid grid-cols-1 items-center gap-3 px-3 py-3 transition-colors hover:bg-muted/20"
                    :class="
                      newModel.providers.length > 1
                        ? 'sm:grid-cols-[1.5fr_2fr_72px_72px_88px]'
                        : 'sm:grid-cols-[1.5fr_2fr_72px_88px]'
                    "
                  >
                    <div class="space-y-1 sm:space-y-0">
                      <span
                        class="text-[11px] text-muted-foreground uppercase font-medium sm:hidden"
                      >
                        {{ t("models.provider") }}
                      </span>
                      <Select
                        v-model="p.provider_name"
                        @update:model-value="p.provider_model_name = ''"
                      >
                        <SelectTrigger
                          class="h-8 text-xs bg-background"
                          :aria-label="`${t('models.provider')} ${index + 1}`"
                          v-bind="fieldErrorAttrs(`providers.${index}.provider_name`)"
                        >
                          <SelectValue :placeholder="t('placeholders.selectProvider')" />
                        </SelectTrigger>
                        <SelectContent>
                          <SelectItem
                            v-for="providerOption in providers"
                            :key="providerOption.name"
                            :value="providerOption.name"
                          >
                            {{ providerOption.name }}
                          </SelectItem>
                        </SelectContent>
                      </Select>
                      <p
                        v-if="fieldErrors[`providers.${index}.provider_name`]"
                        :id="fieldErrorId(`providers.${index}.provider_name`)"
                        role="alert"
                        class="mt-1 text-xs text-status-error"
                      >
                        {{ fieldErrorText(`providers.${index}.provider_name`) }}
                      </p>
                    </div>

                    <div class="space-y-1 sm:space-y-0">
                      <span
                        class="text-[11px] text-muted-foreground uppercase font-medium sm:hidden"
                      >
                        {{ t("models.providerModelName") }}
                      </span>
                      <div
                        role="group"
                        :aria-label="`${t('models.providerModelName')} ${index + 1}`"
                        v-bind="fieldErrorAttrs(`providers.${index}.provider_model_name`)"
                      >
                        <ProviderModelSelector
                          v-model="p.provider_model_name"
                          :provider-name="p.provider_name"
                          :placeholder="t('models.selectProviderModel')"
                          :disabled="!p.provider_name"
                        />
                      </div>
                      <p
                        v-if="fieldErrors[`providers.${index}.provider_model_name`]"
                        :id="fieldErrorId(`providers.${index}.provider_model_name`)"
                        role="alert"
                        class="mt-1 text-xs text-status-error"
                      >
                        {{ fieldErrorText(`providers.${index}.provider_model_name`) }}
                      </p>
                    </div>

                    <div class="space-y-1 sm:space-y-0">
                      <span
                        class="text-[11px] text-muted-foreground uppercase font-medium sm:hidden block"
                      >
                        {{ t("models.priority") }}
                      </span>
                      <NumberInput
                        v-model.number="p.priority"
                        class="h-8 text-xs text-center"
                        :placeholder="t('placeholders.priority')"
                        :aria-label="`${t('models.priority')} ${index + 1}`"
                        min="0"
                      />
                    </div>

                    <div v-if="newModel.providers.length > 1" class="space-y-1 sm:space-y-0">
                      <span
                        class="text-[11px] text-muted-foreground uppercase font-medium sm:hidden block"
                      >
                        {{ t("models.weight") }}
                      </span>
                      <NumberInput
                        v-model.number="p.weight"
                        class="h-8 text-xs text-center"
                        :placeholder="t('placeholders.weight')"
                        :aria-label="t('models.weight')"
                        min="0"
                        step="0.5"
                      />
                    </div>

                    <div
                      class="flex items-center justify-end gap-1.5 pt-2 sm:pt-0 border-t sm:border-t-0 border-border/50"
                    >
                      <Tooltip>
                        <TooltipTrigger as-child>
                          <Button
                            type="button"
                            variant="ghost"
                            size="icon"
                            class="h-8 w-8 text-muted-foreground hover:text-foreground hover:bg-muted/80"
                            :aria-label="t('models.editProvider')"
                            @click="openProviderEditDialog(index)"
                          >
                            <Settings class="w-4 h-4" />
                          </Button>
                        </TooltipTrigger>
                        <TooltipContent>{{ t("models.editProvider") }}</TooltipContent>
                      </Tooltip>
                      <Button
                        type="button"
                        variant="ghost"
                        size="icon"
                        class="h-8 w-8 text-muted-foreground hover:text-destructive hover:bg-destructive/10"
                        :aria-label="
                          p.provider_name
                            ? t('models.removeMappingNamed', { name: p.provider_name })
                            : t('models.removeMapping')
                        "
                        @click="removeProvider(index)"
                      >
                        <X class="w-4 h-4" aria-hidden="true" />
                      </Button>
                    </div>
                  </div>
                </div>

                <div
                  v-if="newModel.providers.length === 0"
                  class="py-8 text-center text-xs text-muted-foreground"
                >
                  {{ t("models.noProvidersConfigured") }}
                </div>
              </div>
              <p
                v-if="fieldErrors.providers"
                :id="fieldErrorId('providers')"
                role="alert"
                class="text-xs text-status-error"
              >
                {{ fieldErrorText("providers") }}
              </p>
              <div class="space-y-1">
                <p class="text-[11px] text-muted-foreground">
                  {{ t("models.priorityHelp") }}
                </p>
                <p v-if="newModel.providers.length > 1" class="text-[11px] text-muted-foreground">
                  {{ t("models.weightHelp") }}
                </p>
              </div>
            </div>
          </TabsContent>

          <TabsContent value="capabilities" class="space-y-6 mt-0">
            <!-- Capabilities that filter smart routing or gate endpoints -->
            <div class="space-y-4">
              <div>
                <h2 class="text-sm font-semibold text-foreground border-b border-border/60 pb-2">
                  {{ t("models.capGatingHeader") }}
                </h2>
                <p class="text-[11px] text-muted-foreground leading-normal mt-1.5">
                  {{ t("models.capGatingHint") }}
                </p>
              </div>
              <div class="flight-card divide-y divide-border/60 px-4">
                <CapabilityToggle
                  v-for="cap in GATING_CAPABILITIES"
                  :key="cap"
                  :model-value="getCapability(cap)"
                  :label="t(CAPABILITY_META[cap].labelKey)"
                  :icon="CAPABILITY_META[cap].icon"
                  :help-text="t('models.capBoundHelp.' + cap)"
                  @update:model-value="setCapability(cap, $event)"
                />
              </div>
            </div>

            <!-- Modality labels shown in the catalog but never gated -->
            <div class="space-y-4">
              <div>
                <h2 class="text-sm font-semibold text-foreground border-b border-border/60 pb-2">
                  {{ t("models.capCatalogOnlyHeader") }}
                </h2>
                <p class="text-[11px] text-muted-foreground leading-normal mt-1.5">
                  {{ t("models.capCatalogOnlyHint") }}
                </p>
              </div>
              <div class="flight-card divide-y divide-border/60 px-4">
                <CapabilityToggle
                  v-for="cap in CATALOG_ONLY_CAPABILITIES"
                  :key="cap"
                  :model-value="getCapability(cap)"
                  :label="t(CAPABILITY_META[cap].labelKey)"
                  :icon="CAPABILITY_META[cap].icon"
                  :field="cap"
                  :help-text="t('models.capBoundHelp.' + cap)"
                  @update:model-value="setCapability(cap, $event)"
                />
              </div>
            </div>

            <!-- Informational models.dev attributes: display-only -->
            <div class="space-y-4">
              <div>
                <h2 class="text-sm font-semibold text-foreground border-b border-border/60 pb-2">
                  {{ t("models.capInfoHeader") }}
                </h2>
                <p class="text-[11px] text-muted-foreground leading-normal mt-1.5">
                  {{ t("models.capInfoHint") }}
                </p>
              </div>
              <div class="flight-card divide-y divide-border/60 px-4">
                <CapabilityToggle
                  v-for="cap in INFO_CAPABILITIES"
                  :key="cap"
                  :model-value="getCapability(cap)"
                  :label="t(CAPABILITY_META[cap].labelKey)"
                  :icon="CAPABILITY_META[cap].icon"
                  :field="cap"
                  :help-text="t('models.capInfoHelp.' + cap)"
                  @update:model-value="setCapability(cap, $event)"
                />
              </div>
            </div>
          </TabsContent>

          <TabsContent value="pricing" class="space-y-4 mt-0">
            <div class="mb-4 rounded-lg border border-border/60 bg-muted/25 px-3.5 py-2.5">
              <p class="text-xs text-muted-foreground leading-relaxed">
                {{ t("models.defaultPricingNote") }}
              </p>
            </div>
            <div class="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div class="grid gap-2">
                <Label for="inputCost">
                  {{ t("models.costDimInput") }}
                  <span class="ml-1 font-normal text-muted-foreground"
                    >· {{ t("models.perMillionTokens") }}</span
                  >
                </Label>
                <div class="relative">
                  <div
                    class="absolute inset-y-0 left-0 z-10 flex items-center pl-3 pointer-events-none"
                  >
                    <span class="text-muted-foreground sm:text-sm">$</span>
                  </div>
                  <NumberInput
                    id="inputCost"
                    v-model.number="newModel.input_cost_per_1m"
                    step="0.01"
                    placeholder="0.0"
                    class="pl-7"
                    v-bind="fieldErrorAttrs('input_cost_per_1m')"
                    @update:model-value="clearFieldError('input_cost_per_1m')"
                  />
                </div>
                <p
                  v-if="fieldErrors.input_cost_per_1m"
                  :id="fieldErrorId('input_cost_per_1m')"
                  role="alert"
                  class="text-xs text-status-error"
                >
                  {{ fieldErrorText("input_cost_per_1m") }}
                </p>
              </div>
              <div class="grid gap-2">
                <Label for="outputCost">
                  {{ t("models.costDimOutput") }}
                  <span class="ml-1 font-normal text-muted-foreground"
                    >· {{ t("models.perMillionTokens") }}</span
                  >
                </Label>
                <div class="relative">
                  <div
                    class="absolute inset-y-0 left-0 z-10 flex items-center pl-3 pointer-events-none"
                  >
                    <span class="text-muted-foreground sm:text-sm">$</span>
                  </div>
                  <NumberInput
                    id="outputCost"
                    v-model.number="newModel.output_cost_per_1m"
                    step="0.01"
                    placeholder="0.0"
                    class="pl-7"
                    v-bind="fieldErrorAttrs('output_cost_per_1m')"
                    @update:model-value="clearFieldError('output_cost_per_1m')"
                  />
                </div>
                <p
                  v-if="fieldErrors.output_cost_per_1m"
                  :id="fieldErrorId('output_cost_per_1m')"
                  role="alert"
                  class="text-xs text-status-error"
                >
                  {{ fieldErrorText("output_cost_per_1m") }}
                </p>
              </div>
              <div class="grid gap-2">
                <Label for="reasoningCost">
                  {{ t("models.costDimReasoning") }}
                  <span class="ml-1 font-normal text-muted-foreground"
                    >· {{ t("models.perMillionTokens") }}</span
                  >
                </Label>
                <div class="relative">
                  <div
                    class="absolute inset-y-0 left-0 z-10 flex items-center pl-3 pointer-events-none"
                  >
                    <span class="text-muted-foreground sm:text-sm">$</span>
                  </div>
                  <NumberInput
                    id="reasoningCost"
                    v-model.number="newModel.reasoning_cost_per_1m"
                    step="0.01"
                    placeholder="0.0"
                    class="pl-7"
                    v-bind="fieldErrorAttrs('reasoning_cost_per_1m')"
                    @update:model-value="clearFieldError('reasoning_cost_per_1m')"
                  />
                </div>
                <p
                  v-if="fieldErrors.reasoning_cost_per_1m"
                  :id="fieldErrorId('reasoning_cost_per_1m')"
                  role="alert"
                  class="text-xs text-status-error"
                >
                  {{ fieldErrorText("reasoning_cost_per_1m") }}
                </p>
              </div>
              <div class="grid gap-2">
                <Label for="cachedReadCost">
                  {{ t("models.costDimCachedRead") }}
                  <span class="ml-1 font-normal text-muted-foreground"
                    >· {{ t("models.perMillionTokens") }}</span
                  >
                </Label>
                <div class="relative">
                  <div
                    class="absolute inset-y-0 left-0 z-10 flex items-center pl-3 pointer-events-none"
                  >
                    <span class="text-muted-foreground sm:text-sm">$</span>
                  </div>
                  <NumberInput
                    id="cachedReadCost"
                    v-model.number="newModel.cached_read_cost_per_1m"
                    step="0.01"
                    placeholder="0.0"
                    class="pl-7"
                    v-bind="fieldErrorAttrs('cached_read_cost_per_1m')"
                    @update:model-value="clearFieldError('cached_read_cost_per_1m')"
                  />
                </div>
                <p
                  v-if="fieldErrors.cached_read_cost_per_1m"
                  :id="fieldErrorId('cached_read_cost_per_1m')"
                  role="alert"
                  class="text-xs text-status-error"
                >
                  {{ fieldErrorText("cached_read_cost_per_1m") }}
                </p>
              </div>
              <div class="grid gap-2">
                <Label for="cachedWriteCost">
                  {{ t("models.costDimCachedWrite") }}
                  <span class="ml-1 font-normal text-muted-foreground"
                    >· {{ t("models.perMillionTokens") }}</span
                  >
                </Label>
                <div class="relative">
                  <div
                    class="absolute inset-y-0 left-0 z-10 flex items-center pl-3 pointer-events-none"
                  >
                    <span class="text-muted-foreground sm:text-sm">$</span>
                  </div>
                  <NumberInput
                    id="cachedWriteCost"
                    v-model.number="newModel.cached_write_cost_per_1m"
                    step="0.01"
                    placeholder="0.0"
                    class="pl-7"
                    v-bind="fieldErrorAttrs('cached_write_cost_per_1m')"
                    @update:model-value="clearFieldError('cached_write_cost_per_1m')"
                  />
                </div>
                <p
                  v-if="fieldErrors.cached_write_cost_per_1m"
                  :id="fieldErrorId('cached_write_cost_per_1m')"
                  role="alert"
                  class="text-xs text-status-error"
                >
                  {{ fieldErrorText("cached_write_cost_per_1m") }}
                </p>
              </div>
              <div class="grid gap-2">
                <Label for="cachedWriteLongCost">
                  {{ t("models.costDimCachedWriteLong") }}
                  <span class="ml-1 font-normal text-muted-foreground"
                    >· {{ t("models.perMillionTokens") }}</span
                  >
                </Label>
                <div class="relative">
                  <div
                    class="absolute inset-y-0 left-0 z-10 flex items-center pl-3 pointer-events-none"
                  >
                    <span class="text-muted-foreground sm:text-sm">$</span>
                  </div>
                  <NumberInput
                    id="cachedWriteLongCost"
                    v-model.number="newModel.cached_write_long_cost_per_1m"
                    step="0.01"
                    placeholder="0.0"
                    class="pl-7"
                    v-bind="fieldErrorAttrs('cached_write_long_cost_per_1m')"
                    @update:model-value="clearFieldError('cached_write_long_cost_per_1m')"
                  />
                </div>
                <p
                  v-if="fieldErrors.cached_write_long_cost_per_1m"
                  :id="fieldErrorId('cached_write_long_cost_per_1m')"
                  role="alert"
                  class="text-xs text-status-error"
                >
                  {{ fieldErrorText("cached_write_long_cost_per_1m") }}
                </p>
              </div>
              <div class="grid gap-2">
                <Label for="audioInputCost">
                  {{ t("models.costDimAudioInput") }}
                  <span class="ml-1 font-normal text-muted-foreground"
                    >· {{ t("models.perMillionTokens") }}</span
                  >
                </Label>
                <div class="relative">
                  <div
                    class="absolute inset-y-0 left-0 z-10 flex items-center pl-3 pointer-events-none"
                  >
                    <span class="text-muted-foreground sm:text-sm">$</span>
                  </div>
                  <NumberInput
                    id="audioInputCost"
                    v-model.number="newModel.audio_input_cost_per_1m"
                    step="0.01"
                    placeholder="0.0"
                    class="pl-7"
                    v-bind="fieldErrorAttrs('audio_input_cost_per_1m')"
                    @update:model-value="clearFieldError('audio_input_cost_per_1m')"
                  />
                </div>
                <p
                  v-if="fieldErrors.audio_input_cost_per_1m"
                  :id="fieldErrorId('audio_input_cost_per_1m')"
                  role="alert"
                  class="text-xs text-status-error"
                >
                  {{ fieldErrorText("audio_input_cost_per_1m") }}
                </p>
              </div>
              <div class="grid gap-2">
                <Label for="audioOutputCost">
                  {{ t("models.costDimAudioOutput") }}
                  <span class="ml-1 font-normal text-muted-foreground"
                    >· {{ t("models.perMillionTokens") }}</span
                  >
                </Label>
                <div class="relative">
                  <div
                    class="absolute inset-y-0 left-0 z-10 flex items-center pl-3 pointer-events-none"
                  >
                    <span class="text-muted-foreground sm:text-sm">$</span>
                  </div>
                  <NumberInput
                    id="audioOutputCost"
                    v-model.number="newModel.audio_output_cost_per_1m"
                    step="0.01"
                    placeholder="0.0"
                    class="pl-7"
                    v-bind="fieldErrorAttrs('audio_output_cost_per_1m')"
                    @update:model-value="clearFieldError('audio_output_cost_per_1m')"
                  />
                </div>
                <p
                  v-if="fieldErrors.audio_output_cost_per_1m"
                  :id="fieldErrorId('audio_output_cost_per_1m')"
                  role="alert"
                  class="text-xs text-status-error"
                >
                  {{ fieldErrorText("audio_output_cost_per_1m") }}
                </p>
              </div>
            </div>

            <div class="space-y-2" data-model-field="pricing_tiers">
              <PricingTierEditor v-model="newModel.pricing_tiers" />
              <p
                v-if="fieldErrors.pricing_tiers"
                :id="fieldErrorId('pricing_tiers')"
                role="alert"
                class="text-xs text-status-error"
              >
                {{ fieldErrorText("pricing_tiers") }}
              </p>
            </div>
            <div class="space-y-2" data-model-field="pricing_time_windows">
              <PricingTimeWindowEditor v-model="newModel.pricing_time_windows" />
              <p
                v-if="fieldErrors.pricing_time_windows"
                :id="fieldErrorId('pricing_time_windows')"
                role="alert"
                class="text-xs text-status-error"
              >
                {{ fieldErrorText("pricing_time_windows") }}
              </p>
            </div>
            <ServiceTierPricingEditor v-model="newModel.service_tier_pricing" />

            <!-- Other pricing dimensions (non-token modalities) -->
            <div class="border-t border-border pt-4 mt-2">
              <div class="mb-3">
                <p class="text-sm font-medium">
                  {{ t("models.otherPricingDimensions") }}
                </p>
                <p class="text-[11px] text-muted-foreground">
                  {{ t("models.otherPricingDimensionsHelp") }}
                </p>
              </div>
              <div class="grid grid-cols-1 gap-4 sm:grid-cols-2">
                <div class="grid gap-2">
                  <Label for="imageInputCost">
                    {{ t("models.costDimImageInput") }}
                    <span class="ml-1 font-normal text-muted-foreground"
                      >· {{ t("models.perMillionTokens") }}</span
                    >
                  </Label>
                  <div class="relative">
                    <div
                      class="absolute inset-y-0 left-0 z-10 flex items-center pl-3 pointer-events-none"
                    >
                      <span class="text-muted-foreground sm:text-sm">$</span>
                    </div>
                    <NumberInput
                      id="imageInputCost"
                      v-model.number="newModel.image_input_cost_per_1m"
                      :min="0"
                      step="0.01"
                      placeholder="0.0"
                      class="pl-7"
                      v-bind="fieldErrorAttrs('image_input_cost_per_1m')"
                      @update:model-value="clearFieldError('image_input_cost_per_1m')"
                    />
                  </div>
                  <p
                    v-if="fieldErrors.image_input_cost_per_1m"
                    :id="fieldErrorId('image_input_cost_per_1m')"
                    role="alert"
                    class="text-xs text-status-error"
                  >
                    {{ fieldErrorText("image_input_cost_per_1m") }}
                  </p>
                </div>
                <div class="grid gap-2">
                  <Label for="costPerImage">
                    {{ t("models.costDimImageGen") }}
                    <span class="ml-1 font-normal text-muted-foreground"
                      >· {{ t("models.perImage") }}</span
                    >
                  </Label>
                  <div class="relative">
                    <div
                      class="absolute inset-y-0 left-0 z-10 flex items-center pl-3 pointer-events-none"
                    >
                      <span class="text-muted-foreground sm:text-sm">$</span>
                    </div>
                    <NumberInput
                      id="costPerImage"
                      v-model.number="newModel.cost_per_image"
                      :min="0"
                      step="0.01"
                      placeholder="0.0"
                      class="pl-7"
                      v-bind="fieldErrorAttrs('cost_per_image')"
                      @update:model-value="clearFieldError('cost_per_image')"
                    />
                  </div>
                  <p
                    v-if="fieldErrors.cost_per_image"
                    :id="fieldErrorId('cost_per_image')"
                    role="alert"
                    class="text-xs text-status-error"
                  >
                    {{ fieldErrorText("cost_per_image") }}
                  </p>
                </div>
                <div class="grid gap-2">
                  <Label for="audioCostPerMinute">
                    {{ t("models.costDimAudioStt") }}
                    <span class="ml-1 font-normal text-muted-foreground"
                      >· {{ t("models.perMinute") }}</span
                    >
                  </Label>
                  <div class="relative">
                    <div
                      class="absolute inset-y-0 left-0 z-10 flex items-center pl-3 pointer-events-none"
                    >
                      <span class="text-muted-foreground sm:text-sm">$</span>
                    </div>
                    <NumberInput
                      id="audioCostPerMinute"
                      v-model.number="newModel.audio_cost_per_minute"
                      :min="0"
                      step="0.01"
                      placeholder="0.0"
                      class="pl-7"
                      v-bind="fieldErrorAttrs('audio_cost_per_minute')"
                      @update:model-value="clearFieldError('audio_cost_per_minute')"
                    />
                  </div>
                  <p
                    v-if="fieldErrors.audio_cost_per_minute"
                    :id="fieldErrorId('audio_cost_per_minute')"
                    role="alert"
                    class="text-xs text-status-error"
                  >
                    {{ fieldErrorText("audio_cost_per_minute") }}
                  </p>
                </div>
                <div class="grid gap-2">
                  <Label for="ttsCostPer1mChars">
                    {{ t("models.costDimTts") }}
                    <span class="ml-1 font-normal text-muted-foreground"
                      >· {{ t("models.perMillionChars") }}</span
                    >
                  </Label>
                  <div class="relative">
                    <div
                      class="absolute inset-y-0 left-0 z-10 flex items-center pl-3 pointer-events-none"
                    >
                      <span class="text-muted-foreground sm:text-sm">$</span>
                    </div>
                    <NumberInput
                      id="ttsCostPer1mChars"
                      v-model.number="newModel.tts_cost_per_1m_chars"
                      :min="0"
                      step="0.01"
                      placeholder="0.0"
                      class="pl-7"
                      v-bind="fieldErrorAttrs('tts_cost_per_1m_chars')"
                      @update:model-value="clearFieldError('tts_cost_per_1m_chars')"
                    />
                  </div>
                  <p
                    v-if="fieldErrors.tts_cost_per_1m_chars"
                    :id="fieldErrorId('tts_cost_per_1m_chars')"
                    role="alert"
                    class="text-xs text-status-error"
                  >
                    {{ fieldErrorText("tts_cost_per_1m_chars") }}
                  </p>
                </div>
                <div class="grid gap-2">
                  <Label for="webSearchCostPer1k">
                    {{ t("models.costDimWebSearch") }}
                    <span class="ml-1 font-normal text-muted-foreground"
                      >· {{ t("models.per1kSearches") }}</span
                    >
                  </Label>
                  <div class="relative">
                    <div
                      class="absolute inset-y-0 left-0 z-10 flex items-center pl-3 pointer-events-none"
                    >
                      <span class="text-muted-foreground sm:text-sm">$</span>
                    </div>
                    <NumberInput
                      id="webSearchCostPer1k"
                      v-model.number="newModel.web_search_cost_per_1k"
                      :min="0"
                      step="0.01"
                      placeholder="0.0"
                      class="pl-7"
                      v-bind="fieldErrorAttrs('web_search_cost_per_1k')"
                      @update:model-value="clearFieldError('web_search_cost_per_1k')"
                    />
                  </div>
                  <p
                    v-if="fieldErrors.web_search_cost_per_1k"
                    :id="fieldErrorId('web_search_cost_per_1k')"
                    role="alert"
                    class="text-xs text-status-error"
                  >
                    {{ fieldErrorText("web_search_cost_per_1k") }}
                  </p>
                </div>
              </div>
            </div>
          </TabsContent>

          <TabsContent value="overrides" class="space-y-4 mt-0">
            <div class="grid gap-2">
              <Label class="text-sm font-medium">{{ t("models.parameterOverrides") }}</Label>
              <p class="text-[11px] text-muted-foreground">
                {{ t("models.parameterOverridesHelp") }}
              </p>
              <ParameterOverridesBuilder v-model="parameterOverrides" />
            </div>
          </TabsContent>

          <!-- Smart Routing -->
          <TabsContent value="routing" class="space-y-5 mt-0">
            <p class="text-xs text-muted-foreground leading-relaxed">
              {{ t("models.routingTabHelp") }}
            </p>

            <section aria-labelledby="routing-eligibility-heading" class="space-y-4">
              <h2
                id="routing-eligibility-heading"
                class="text-sm font-semibold text-foreground border-b border-border/60 pb-2"
              >
                {{ t("models.routingEligibilityHeader") }}
              </h2>

              <!-- Auto-Eligible -->
              <div class="flex items-start justify-between gap-4">
                <div class="space-y-0.5">
                  <Label class="text-sm font-medium">{{ t("models.autoEligible") }}</Label>
                  <p class="text-xs text-muted-foreground leading-relaxed">
                    {{ t("models.autoEligibleHelp") }}
                  </p>
                  <p
                    v-if="newModel.auto_eligible"
                    class="text-[11px] text-muted-foreground leading-relaxed"
                  >
                    {{ t("models.autoRoutingAutoProfileHint") }}
                  </p>
                </div>
                <Switch v-model="newModel.auto_eligible" class="mt-0.5" />
              </div>
            </section>

            <section aria-labelledby="routing-profile-heading" class="space-y-5">
              <h2
                id="routing-profile-heading"
                class="text-sm font-semibold text-foreground border-b border-border/60 pb-2 pt-1"
                :class="{ 'opacity-50': !newModel.auto_eligible }"
              >
                {{ t("models.routingProfileHeader") }}
              </h2>

              <!-- Routing Assignments -->
              <div class="grid gap-2" :class="{ 'opacity-50': !newModel.auto_eligible }">
                <Label id="routing-assignments-label">{{ t("models.routingAssignments") }}</Label>
                <p class="text-xs text-muted-foreground leading-relaxed">
                  {{ t("models.routingAssignmentsHelp") }}
                </p>
                <div
                  class="flex flex-wrap gap-2 pt-0.5"
                  role="group"
                  aria-labelledby="routing-assignments-label"
                >
                  <button
                    type="button"
                    v-for="mode in ROUTING_MODES"
                    :key="mode"
                    :disabled="!newModel.auto_eligible"
                    :aria-pressed="!!newModel.routing_assignments?.includes(mode)"
                    :class="[
                      'inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1.5 text-xs font-medium transition-colors cursor-pointer touch-target max-sm:min-h-11 focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50',
                      filterChipClass(!!newModel.routing_assignments?.includes(mode)),
                      !newModel.auto_eligible
                        ? 'opacity-50 cursor-not-allowed pointer-events-none'
                        : '',
                    ]"
                    @click="
                      newModel.routing_assignments = (newModel.routing_assignments || []).includes(
                        mode
                      )
                        ? (newModel.routing_assignments || []).filter((m) => m !== mode)
                        : [...(newModel.routing_assignments || []), mode]
                    "
                  >
                    <Check
                      v-if="newModel.routing_assignments?.includes(mode)"
                      class="size-3"
                      aria-hidden="true"
                    />
                    {{
                      {
                        fast: t("smartRouting.modeFast"),
                        auto: t("smartRouting.modeAuto"),
                        best: t("smartRouting.modeBest"),
                      }[mode]
                    }}
                  </button>
                </div>
              </div>

              <!-- Per-tier reasoning effort mapping -->
              <div class="grid gap-3 pt-2" :class="{ 'opacity-50': !newModel.auto_eligible }">
                <div class="space-y-0.5">
                  <Label>{{ t("models.routingEffortByTier") }}</Label>
                  <p id="routing-effort-help" class="text-xs text-muted-foreground leading-relaxed">
                    {{ t("models.routingEffortByTierHelp") }}
                  </p>
                  <p
                    id="routing-effort-unset-help"
                    class="text-[11px] text-muted-foreground leading-relaxed"
                  >
                    {{ t("models.routingEffortUnsetHelp") }}
                  </p>
                </div>
                <div class="grid grid-cols-3 gap-3">
                  <div v-for="tier in ROUTING_TIER_KEYS" :key="tier" class="grid gap-1.5">
                    <Label class="font-mono text-xs text-muted-foreground">
                      {{ t(`models.routingTierLabel.${tier}`) }}
                    </Label>
                    <Select
                      :model-value="effortValue(tier)"
                      :disabled="!newModel.auto_eligible"
                      @update:model-value="setEffortForTier(tier, $event)"
                    >
                      <SelectTrigger
                        :aria-label="`${t('models.routingEffortByTier')} · ${t(`models.routingTierLabel.${tier}`)}`"
                        aria-describedby="routing-effort-help routing-effort-unset-help"
                        class="h-9"
                      >
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="unset">{{ t("models.effortUnset") }}</SelectItem>
                        <SelectItem v-for="eff in ROUTING_EFFORT_KEYS" :key="eff" :value="eff">
                          {{ t(`models.routingEffortLabel.${eff}`) }}
                        </SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                </div>
              </div>

              <!-- Derived runtime routing profile summary -->
              <div
                v-if="newModel.auto_eligible && routingProfile"
                class="rounded-lg border border-border/60 bg-background/50 px-3 py-2 text-xs"
              >
                <div class="flex flex-wrap items-center justify-between gap-2">
                  <div class="flex flex-wrap items-center gap-2 min-w-0">
                    <span class="text-muted-foreground">
                      {{ t("models.routingDerivedTierLabel") }}:
                    </span>
                    <Badge variant="outline" class="font-mono text-[11px]">
                      {{ modelTierLabel(t, routingProfile.effective_quality_tier) }}
                    </Badge>
                    <span
                      v-if="
                        routingSourceLabel &&
                        (routingProfile.quality_tier_source !== 'benchmark' ||
                          routingProfile.synced_overall_prior == null)
                      "
                      class="text-[11px] text-muted-foreground"
                    >
                      {{ routingSourceLabel }}
                    </span>
                    <Tooltip>
                      <TooltipTrigger as-child>
                        <Badge
                          v-if="routingProfile.synced_overall_prior != null"
                          variant="outline"
                          tabindex="0"
                          class="cursor-default font-mono text-[11px] text-foreground tabular-nums"
                        >
                          {{
                            t("models.routingArtificialAnalysisScore", {
                              score: routingProfile.synced_overall_prior.toFixed(2),
                            })
                          }}
                        </Badge>
                      </TooltipTrigger>
                      <TooltipContent class="max-w-xs">
                        {{ t("models.routingArtificialAnalysisScoreHelp") }}
                      </TooltipContent>
                    </Tooltip>
                  </div>
                  <Popover :open="benchmarkPopoverOpen" @update:open="setBenchmarkPopoverOpen">
                    <PopoverTrigger as-child>
                      <button
                        type="button"
                        :disabled="!newModel.auto_eligible"
                        data-model-field="routing_benchmark_slug"
                        class="group inline-flex h-7 max-w-full cursor-pointer items-center gap-1.5 rounded-md border px-2 font-mono text-[11px] transition-colors focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50 disabled:cursor-not-allowed disabled:opacity-50"
                        :class="
                          benchmarkTargetHasOverride
                            ? 'border-primary/35 bg-primary/10 text-primary-ink hover:bg-primary/15'
                            : 'border-border/60 bg-background/60 text-foreground hover:border-primary/35 hover:bg-accent/60'
                        "
                        :title="t('models.routingBenchmarkClickHint')"
                        :aria-label="t('models.routingBenchmarkSlug')"
                      >
                        <span class="font-sans text-[11px] font-medium text-muted-foreground">
                          {{ t("models.routingBenchmarkChipLabel") }}
                        </span>
                        <span class="h-3 w-px shrink-0 bg-border" aria-hidden="true" />
                        <span class="max-w-52 truncate">{{ benchmarkTargetLabel }}</span>
                        <Pencil
                          class="size-3 shrink-0 text-muted-foreground transition-colors group-hover:text-foreground"
                          aria-hidden="true"
                        />
                      </button>
                    </PopoverTrigger>
                    <PopoverContent
                      side="top"
                      align="end"
                      :side-offset="6"
                      :collision-padding="16"
                      class="w-[min(92vw,360px)] rounded-lg p-0"
                      @open-auto-focus="focusBenchmarkTargetInput"
                    >
                      <div class="border-b border-border/60 px-3.5 py-2.5">
                        <p class="text-xs font-semibold text-foreground">
                          {{ t("models.routingBenchmarkSlug") }}
                        </p>
                      </div>

                      <div class="space-y-2 px-3.5 py-3">
                        <div class="relative">
                          <Input
                            id="routingBenchmarkSlug"
                            ref="benchmarkTargetInputRef"
                            v-model="benchmarkTargetDraft"
                            placeholder="deepseek/deepseek-v4.1-flash-1214"
                            autocomplete="off"
                            spellcheck="false"
                            class="h-9 pr-8 font-mono text-xs"
                            :aria-label="t('models.routingBenchmarkSlug')"
                            v-bind="fieldErrorAttrs('routing_benchmark_slug')"
                            :aria-invalid="
                              benchmarkTargetDraftError || fieldErrors.routing_benchmark_slug
                                ? true
                                : undefined
                            "
                            @keydown.enter.prevent="commitBenchmarkTargetEdit"
                            @keydown.esc.stop.prevent="setBenchmarkPopoverOpen(false)"
                          />
                          <button
                            v-if="benchmarkTargetDraft"
                            type="button"
                            class="absolute top-1/2 right-2 flex size-6 -translate-y-1/2 cursor-pointer items-center justify-center rounded text-muted-foreground transition-colors hover:bg-accent hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50"
                            :aria-label="t('models.routingBenchmarkClearDraft')"
                            @click="clearBenchmarkTargetDraft"
                          >
                            <X class="size-3.5" aria-hidden="true" />
                          </button>
                        </div>

                        <div
                          v-if="routingProfile?.matched_slug"
                          class="flex items-center justify-between gap-3 rounded-md bg-muted/40 px-2.5 py-1.5 text-[11px]"
                        >
                          <span class="shrink-0 text-muted-foreground">
                            {{ t("models.routingBenchmarkAutoMatchLabel") }}
                          </span>
                          <span class="truncate font-mono text-foreground">
                            {{ routingProfile.matched_slug }}
                          </span>
                        </div>
                        <p class="text-[11px] leading-relaxed text-muted-foreground">
                          {{ t("models.routingBenchmarkSlugHelp") }}
                        </p>
                        <p
                          v-if="benchmarkTargetDraftError"
                          role="alert"
                          class="text-xs text-status-error"
                        >
                          {{ benchmarkTargetDraftError }}
                        </p>

                        <div class="flex flex-wrap items-center justify-between gap-2 pt-1">
                          <Button
                            v-if="benchmarkTargetHasOverride"
                            variant="ghost"
                            size="sm"
                            class="h-8 px-2 text-[11px] text-muted-foreground"
                            @click="resetBenchmarkTargetEdit"
                          >
                            {{ t("models.routingBenchmarkResetAuto") }}
                          </Button>
                          <div class="ml-auto flex items-center gap-2">
                            <Button
                              variant="ghost"
                              size="sm"
                              class="h-8 px-2.5 text-xs"
                              @click="setBenchmarkPopoverOpen(false)"
                            >
                              {{ t("common.cancel") }}
                            </Button>
                            <Button
                              size="sm"
                              class="h-8 px-3 text-xs"
                              @click="commitBenchmarkTargetEdit"
                            >
                              {{ t("models.routingBenchmarkApply") }}
                            </Button>
                          </div>
                        </div>
                      </div>
                    </PopoverContent>
                  </Popover>
                </div>

                <p
                  v-if="benchmarkSlugOverrideUnmatched"
                  role="status"
                  class="mt-2 flex items-start gap-1.5 border-t border-border/40 pt-2 text-[11px] leading-relaxed text-status-warning"
                >
                  <TriangleAlert class="mt-0.5 size-3.5 shrink-0" aria-hidden="true" />
                  <span>{{ t("models.routingBenchmarkSlugUnmatched") }}</span>
                </p>
                <p
                  v-if="fieldErrors.routing_benchmark_slug"
                  :id="fieldErrorId('routing_benchmark_slug')"
                  role="alert"
                  class="mt-2 text-xs text-status-error"
                >
                  {{ fieldErrorText("routing_benchmark_slug") }}
                </p>
              </div>

              <!-- Optional manual overrides on top of the server's automatic priors -->
              <Collapsible
                v-model:open="advancedOverridesOpen"
                class="rounded-lg border border-border/60 bg-muted/20"
                :class="{ 'opacity-50': !newModel.auto_eligible }"
              >
                <CollapsibleTrigger
                  class="flex w-full cursor-pointer items-center justify-between gap-3 rounded-lg px-3 py-2.5 text-left transition-colors hover:bg-muted/30 focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
                >
                  <span class="flex min-w-0 flex-col gap-0.5">
                    <span class="flex items-center gap-2 text-xs font-medium text-foreground">
                      {{ t("models.advancedRoutingOverrides") }}
                      <Badge
                        v-if="hasAdvancedOverride"
                        variant="outline"
                        class="h-4 rounded px-1.5 py-0 text-[11px] font-medium text-muted-foreground"
                      >
                        {{ t("models.advancedOverridesCustom") }}
                      </Badge>
                    </span>
                    <span
                      v-if="!hasAdvancedOverride"
                      class="text-[11px] text-muted-foreground leading-normal"
                    >
                      {{ t("models.advancedOverridesAuto") }}
                    </span>
                  </span>
                  <ChevronDown
                    class="size-3.5 shrink-0 text-muted-foreground transition-transform"
                    :class="{ 'rotate-180': advancedOverridesOpen }"
                    aria-hidden="true"
                  />
                </CollapsibleTrigger>
                <CollapsibleContent>
                  <div class="space-y-4 border-t border-border/60 px-3 py-3">
                    <!-- Quality Tier (optional override) -->
                    <div class="grid gap-2">
                      <Label for="qualityTier">
                        {{ t("models.qualityTier") }}
                      </Label>
                      <Select v-model="qualityTierModel" :disabled="!newModel.auto_eligible">
                        <SelectTrigger id="qualityTier" class="h-9 w-full sm:max-w-sm">
                          <SelectValue :placeholder="t('models.qualityTierAuto')" />
                        </SelectTrigger>
                        <SelectContent>
                          <SelectItem value="auto">{{ t("models.qualityTierAuto") }}</SelectItem>
                          <SelectItem value="ECONOMY">{{
                            t("models.qualityTierEconomy")
                          }}</SelectItem>
                          <SelectItem value="BALANCED">{{
                            t("models.qualityTierBalanced")
                          }}</SelectItem>
                          <SelectItem value="PREMIUM">{{
                            t("models.qualityTierPremium")
                          }}</SelectItem>
                        </SelectContent>
                      </Select>
                      <p class="text-xs text-muted-foreground leading-relaxed">
                        {{ t("models.qualityTierHelp") }}
                      </p>
                    </div>

                    <!-- Task capability priors (per-domain IRT priors) -->
                    <div class="grid gap-3" data-model-field="routing_capabilities">
                      <div class="space-y-0.5">
                        <Label>{{ t("models.routingCapabilities") }}</Label>
                        <p class="text-xs text-muted-foreground leading-relaxed">
                          {{ t("models.routingCapabilitiesHelp") }}
                        </p>
                      </div>
                      <div class="grid grid-cols-1 gap-x-6 gap-y-1 sm:grid-cols-2">
                        <div
                          v-for="key in ROUTING_CAPABILITY_KEYS"
                          :key="key"
                          class="flex items-center justify-between gap-3 rounded-md px-1.5 py-1.5"
                        >
                          <Label
                            :for="`cap-${key}`"
                            class="min-w-0 shrink-0 whitespace-nowrap text-xs font-normal text-foreground"
                          >
                            {{ t(`models.routingCapabilityLabel.${key}`) }}
                          </Label>
                          <!-- Width goes on the wrapper so NumberInput's absolute steppers stay attached. -->
                          <div class="w-28 shrink-0">
                            <NumberInput
                              :id="`cap-${key}`"
                              class="h-8 pr-7 pl-2.5 font-mono text-xs tabular-nums"
                              :model-value="capabilityValue(key)"
                              :min="0"
                              :max="1"
                              :step="0.05"
                              :disabled="!newModel.auto_eligible"
                              :placeholder="capabilityPlaceholder(key)"
                              @update:model-value="setCapabilityPrior(key, $event)"
                            />
                          </div>
                        </div>
                      </div>
                      <p
                        v-if="fieldErrors.routing_capabilities"
                        :id="fieldErrorId('routing_capabilities')"
                        role="alert"
                        class="text-xs text-status-error"
                      >
                        {{ fieldErrorText("routing_capabilities") }}
                      </p>
                    </div>
                  </div>
                </CollapsibleContent>
              </Collapsible>
            </section>
          </TabsContent>

          <TabsContent value="advanced" class="space-y-6 mt-0">
            <!-- Section 1: Model Profile (description, links) -->
            <div class="flight-card space-y-4 p-4">
              <h2 class="text-sm font-semibold text-foreground border-b border-border/60 pb-2">
                {{ t("models.tabProfileHeader") }}
              </h2>

              <!-- Description -->
              <div class="grid gap-2">
                <Label for="modelDescription" class="text-xs font-medium text-foreground">
                  {{ t("models.modelDescription") }}
                </Label>
                <Textarea
                  id="modelDescription"
                  v-model="descriptionModel"
                  :placeholder="t('models.descriptionPlaceholder')"
                  rows="3"
                  class="resize-y text-sm"
                />
                <p class="text-[11px] text-muted-foreground leading-normal">
                  {{ t("models.descriptionHelp") }}
                </p>
              </div>

              <!-- Homepage URL -->
              <div class="grid gap-2">
                <Label for="modelHomepageUrl" class="text-xs font-medium text-foreground">
                  {{ t("models.homepageUrl") }}
                </Label>
                <Input
                  id="modelHomepageUrl"
                  v-model="newModel.homepage_url"
                  :placeholder="t('models.homepageUrlPlaceholder')"
                  class="h-9"
                  v-bind="fieldErrorAttrs('homepage_url')"
                  @update:model-value="clearFieldError('homepage_url')"
                />
                <p class="text-[11px] text-muted-foreground leading-normal">
                  {{ t("models.homepageUrlHelp") }}
                </p>
                <p
                  v-if="fieldErrors.homepage_url"
                  :id="fieldErrorId('homepage_url')"
                  role="alert"
                  class="text-xs text-status-error"
                >
                  {{ fieldErrorText("homepage_url") }}
                </p>
              </div>
            </div>

            <!-- Section 2: Limits (models.dev limit.*) -->
            <div class="flight-card space-y-4 p-4">
              <div>
                <h2 class="text-sm font-semibold text-foreground border-b border-border/60 pb-2">
                  {{ t("models.limitsHeader") }}
                </h2>
                <p class="text-[11px] text-muted-foreground leading-normal mt-1.5">
                  {{ t("models.limitsHint") }}
                </p>
              </div>
              <div class="grid gap-4 sm:grid-cols-2 items-start">
                <div class="grid gap-2">
                  <Label for="modelContextLength" class="text-xs font-medium text-foreground">
                    {{ t("models.contextLength") }}
                  </Label>
                  <NumberInput
                    id="modelContextLength"
                    v-model.number="newModel.context_length"
                    :placeholder="t('models.contextLengthPlaceholder')"
                    :min="0"
                    class="h-9"
                    v-bind="fieldErrorAttrs('context_length')"
                    @update:model-value="clearFieldError('context_length')"
                  />
                  <p class="text-[11px] text-muted-foreground leading-normal">
                    {{ t("models.contextLengthHelp") }}
                  </p>
                  <p
                    v-if="fieldErrors.context_length"
                    :id="fieldErrorId('context_length')"
                    role="alert"
                    class="text-xs text-status-error"
                  >
                    {{ fieldErrorText("context_length") }}
                  </p>
                </div>
                <div class="grid gap-2">
                  <Label for="modelMaxOutputTokens" class="text-xs font-medium text-foreground">
                    {{ t("models.maxOutputTokens") }}
                  </Label>
                  <NumberInput
                    id="modelMaxOutputTokens"
                    v-model.number="newModel.max_output_tokens"
                    :placeholder="t('models.maxOutputTokensPlaceholder')"
                    :min="0"
                    class="h-9"
                    v-bind="fieldErrorAttrs('max_output_tokens')"
                    @update:model-value="clearFieldError('max_output_tokens')"
                  />
                  <p class="text-[11px] text-muted-foreground leading-normal">
                    {{ t("models.maxOutputTokensHelp") }}
                  </p>
                  <p
                    v-if="fieldErrors.max_output_tokens"
                    :id="fieldErrorId('max_output_tokens')"
                    role="alert"
                    class="text-xs text-status-error"
                  >
                    {{ fieldErrorText("max_output_tokens") }}
                  </p>
                </div>
              </div>
            </div>

            <!-- Section 3: Classification (models.dev metadata) -->
            <div class="flight-card space-y-4 p-4">
              <div>
                <h2 class="text-sm font-semibold text-foreground border-b border-border/60 pb-2">
                  {{ t("models.classificationHeader") }}
                </h2>
                <p class="text-[11px] text-muted-foreground leading-normal mt-1.5">
                  {{ t("models.classificationHint") }}
                </p>
              </div>
              <div class="grid gap-4 sm:grid-cols-2 items-start">
                <div class="grid gap-2">
                  <Label for="modelStatus" class="text-xs font-medium text-foreground">
                    {{ t("models.modelStatus") }}
                  </Label>
                  <Select v-model="statusModel">
                    <SelectTrigger id="modelStatus" class="h-9 bg-background">
                      <SelectValue :placeholder="t('models.modelStatusNone')" />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="none">{{ t("models.modelStatusNone") }}</SelectItem>
                      <SelectItem value="beta">{{ t("models.lifecycleBeta") }}</SelectItem>
                      <SelectItem value="deprecated">{{
                        t("models.lifecycleDeprecated")
                      }}</SelectItem>
                    </SelectContent>
                  </Select>
                  <p class="text-[11px] text-muted-foreground leading-normal">
                    {{ t("models.modelStatusHelp") }}
                  </p>
                </div>
                <div class="grid gap-2">
                  <Label for="modelFamily" class="text-xs font-medium text-foreground">
                    {{ t("models.modelFamily") }}
                  </Label>
                  <Input
                    id="modelFamily"
                    v-model="familyModel"
                    placeholder="claude-sonnet"
                    class="h-9"
                  />
                  <p class="text-[11px] text-muted-foreground leading-normal">
                    {{ t("models.modelFamilyHelp") }}
                  </p>
                </div>
                <div class="grid gap-2">
                  <Label for="modelKnowledge" class="text-xs font-medium text-foreground">
                    {{ t("models.knowledgeCutoff") }}
                  </Label>
                  <Input id="modelKnowledge" v-model="knowledgeModel" type="date" class="h-9" />
                  <p class="text-[11px] text-muted-foreground leading-normal">
                    {{ t("models.knowledgeHelp") }}
                  </p>
                </div>
                <div class="grid gap-2">
                  <Label for="modelReleaseDate" class="text-xs font-medium text-foreground">
                    {{ t("models.releaseDate") }}
                  </Label>
                  <Input id="modelReleaseDate" v-model="releaseDateModel" type="date" class="h-9" />
                  <p class="text-[11px] text-muted-foreground leading-normal">
                    {{ t("models.releaseDateHelp") }}
                  </p>
                </div>
              </div>
            </div>

            <!-- Section 4: Visual Settings -->
            <div class="flight-card space-y-4 p-4">
              <h2 class="text-sm font-semibold text-foreground border-b border-border/60 pb-2">
                {{ t("models.tabVisualsHeader") }}
              </h2>

              <div class="flex items-start gap-4">
                <!-- Icon Preview -->
                <div class="flex flex-col items-center gap-1.5 shrink-0">
                  <span class="text-xs text-muted-foreground">{{ t("models.iconPreview") }}</span>
                  <BrandMark
                    :icon="
                      modelIcon({
                        name: newModel.name,
                        provider: newModel.providers?.[0]?.provider_name,
                        iconUrl: newModel.icon_url,
                      })
                    "
                    :label="newModel.name"
                    size="xl"
                    :decorative="!newModel.name"
                  />
                </div>

                <!-- Icon URL Input -->
                <div class="grid gap-2 flex-1">
                  <Label for="modelIconUrl" class="text-xs font-medium text-foreground">
                    {{ t("models.iconUrl") }}
                  </Label>
                  <Input
                    id="modelIconUrl"
                    v-model="newModel.icon_url"
                    :placeholder="t('models.iconUrlPlaceholder')"
                    class="h-9"
                  />
                  <p class="text-[11px] text-muted-foreground leading-normal">
                    {{ t("models.iconUrlHelp") }}
                  </p>
                </div>
              </div>
            </div>
          </TabsContent>
        </div>
      </Tabs>

      <SheetFooter>
        <Button variant="outline" @click="emit('close')">{{ t("common.cancel") }}</Button>
        <Button @click="emit('save')" :disabled="isSaving || isLoading">{{
          t("common.save")
        }}</Button>
      </SheetFooter>
    </SheetContent>
  </Sheet>
</template>
