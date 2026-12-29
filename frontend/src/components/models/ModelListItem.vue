<script setup lang="ts">
import { Check, Edit, Trash2 } from "@lucide/vue";
import { computed, ref } from "vue";
import { useI18n } from "vue-i18n";
import CapabilityIcons from "@/components/plaza/CapabilityIcons.vue";
import { CAPABILITY_META, CAPABILITY_ORDER } from "@/components/plaza/capabilities";
import ModelContextCell from "@/components/models/ModelContextCell.vue";
import ModelIcon from "@/components/models/ModelIcon.vue";
import ModelProviderList from "@/components/models/ModelProviderList.vue";
import ModelStatusChip from "@/components/models/ModelStatusChip.vue";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import ModelPricingCell from "@/components/models/ModelPricingCell.vue";
import { formatContextLength } from "@/utils/format";
import { modelTierLabel } from "@/utils/modelTier";
import type { ModelRead, ModelRoutingProfileRead } from "@/types/schemas";

interface Props {
  model: ModelRead;
  routingProfile?: ModelRoutingProfileRead | null;
  isLoading?: boolean;
  selectable?: boolean;
  selected?: boolean;
}

const props = withDefaults(defineProps<Props>(), {
  routingProfile: null,
  isLoading: false,
  selectable: false,
  selected: false,
});

const emit = defineEmits<{
  edit: [];
  delete: [];
  filterProvider: [provider: string];
  toggleSelect: [shiftKey: boolean];
}>();

const { t } = useI18n();
const pendingShift = ref(false);

function handleCheckboxChange() {
  const shift = pendingShift.value;
  pendingShift.value = false;
  emit("toggleSelect", shift);
}

const providers = computed(() => props.model.providers ?? []);
const hasRoutingInfo = computed(() => Boolean(props.model.auto_eligible));
const effectiveTier = computed(
  () => props.model.quality_tier || props.routingProfile?.effective_quality_tier || null
);
const isAutoDerivedTier = computed(
  () => !props.model.quality_tier && Boolean(props.routingProfile?.effective_quality_tier)
);
const routingBadgeTooltip = computed(() => {
  const profile = props.routingProfile;
  if (!profile) return t("models.autoEligible");
  const sourceLabel =
    profile.quality_tier_source === "manual"
      ? t("models.routingSourceManual")
      : profile.quality_tier_source === "benchmark"
        ? t("models.routingSourceBenchmark")
        : t("models.routingSourcePrice");
  if (profile.synced_overall_prior != null) {
    const score = profile.synced_overall_prior.toFixed(2);
    return `${t("models.autoEligible")} · ${sourceLabel} (${score})`;
  }
  return `${t("models.autoEligible")} · ${sourceLabel}`;
});
// Word labels stay in the sans voice even when the surrounding meta line is mono.
const routingBadgeClass =
  "shrink-0 items-center gap-1 rounded-full border border-status-success/30 bg-status-success/10 px-1.5 py-px font-sans text-[11px] font-medium text-status-success";
// Fixed display order so icons don't shuffle between rows.
const capabilities = computed(() =>
  CAPABILITY_ORDER.filter((cap) => props.model.capabilities?.includes(cap))
);
// Spelled out once per row for screen readers; the glyph tiles are decorative.
const capabilitySummary = computed(() =>
  t("models.capabilitiesSummary", {
    list: capabilities.value.map((cap) => t(CAPABILITY_META[cap].labelKey)).join(", "),
  })
);
</script>

<template>
  <article
    class="group border-b border-border transition-colors duration-150"
    :class="selected ? 'bg-primary/[0.06] hover:bg-primary/[0.09]' : 'hover:bg-muted/50'"
  >
    <div class="flex items-center gap-3 px-4 py-2.5 sm:px-6">
      <div
        v-if="selectable"
        class="flex shrink-0 items-center"
        @pointerdown="pendingShift = $event.shiftKey"
        @click.stop
      >
        <Checkbox
          :model-value="selected"
          :aria-label="t('models.batch.selectModel', { name: model.name })"
          @update:model-value="handleCheckboxChange"
        />
      </div>
      <ModelIcon
        :name="model.name"
        :provider="model.providers?.[0]?.provider_name"
        :icon-url="model.icon_url"
        :decorative="false"
      />

      <!-- Name block: identifier line (name + chips) over the meta line -->
      <div class="min-w-0 flex-1">
        <div class="flex min-w-0 items-center gap-1.5">
          <Tooltip>
            <TooltipTrigger as-child>
              <h2 class="min-w-0 truncate font-mono text-[13px] font-medium text-foreground">
                {{ model.name }}
              </h2>
            </TooltipTrigger>
            <TooltipContent>{{ model.name }}</TooltipContent>
          </Tooltip>
          <!-- The chips carry their own display class, so hiding them on a
               phone needs a wrapper: a `hidden` on the component itself
               loses to the `inline-flex` the component sets on its root. -->
          <span v-if="model.status" class="hidden sm:inline-flex">
            <ModelStatusChip :status="model.status" />
          </span>
          <span v-if="capabilities.length" class="hidden sm:inline-flex" aria-hidden="true">
            <CapabilityIcons :capabilities="capabilities" />
          </span>
          <span v-if="capabilities.length" class="sr-only">{{ capabilitySummary }}</span>
          <!-- Smart-routing chip: kept apart from the plain data, on the
               identifier line where it qualifies the model itself -->
          <template v-if="hasRoutingInfo">
            <Tooltip>
              <TooltipTrigger as-child>
                <span
                  :class="[
                    'hidden sm:inline-flex',
                    routingBadgeClass,
                    isAutoDerivedTier ? 'border-dashed' : '',
                  ]"
                >
                  <Check class="size-2.5" aria-hidden="true" />
                  <span v-if="effectiveTier">
                    <template v-if="isAutoDerivedTier"
                      >{{ t("models.routingTierAutoPrefix") }} · </template
                    >{{ modelTierLabel(t, effectiveTier) }}
                  </span>
                  <span v-else>{{ t("common.routing") }}</span>
                </span>
              </TooltipTrigger>
              <TooltipContent>{{ routingBadgeTooltip }}</TooltipContent>
            </Tooltip>
            <span
              v-if="model.routing_assignments?.length"
              class="hidden font-mono text-[11px] text-muted-foreground sm:inline"
            >
              {{ model.routing_assignments.join(", ") }}
            </span>
          </template>
        </div>
        <!-- Meta line: providers · context (inline below lg; a column ≥lg) · description.
             Providers keep their natural width; the description absorbs the shrink.
             Chips that crowd the name on a phone move here, where they wrap instead
             of squeezing the identifier down to one character. -->
        <div
          class="mt-0.5 flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1 font-mono text-[11px] text-muted-foreground"
        >
          <span v-if="model.status" class="inline-flex font-sans sm:hidden">
            <ModelStatusChip :status="model.status" />
          </span>
          <span
            v-if="capabilities.length"
            class="inline-flex font-sans sm:hidden"
            aria-hidden="true"
          >
            <CapabilityIcons :capabilities="capabilities" />
          </span>
          <span
            v-if="hasRoutingInfo"
            :class="[
              'inline-flex sm:hidden',
              routingBadgeClass,
              isAutoDerivedTier ? 'border-dashed' : '',
            ]"
          >
            <Check class="size-2.5" aria-hidden="true" />
            <template v-if="effectiveTier">
              <template v-if="isAutoDerivedTier"
                >{{ t("models.routingTierAutoPrefix") }} · </template
              >{{ modelTierLabel(t, effectiveTier) }}
            </template>
            <template v-else>{{ t("common.routing") }}</template>
          </span>
          <!-- Providers keep their natural width; the description absorbs the shrink. -->
          <div class="shrink-0 overflow-hidden">
            <ModelProviderList
              nowrap
              :providers="providers"
              @filter="emit('filterProvider', $event)"
            />
          </div>
          <!-- Separator and value travel together: as siblings they wrapped
               independently, leaving a "·" dangling at the end of the previous
               line on a phone. -->
          <template v-if="model.context_length">
            <span class="inline-flex shrink-0 items-center gap-2 whitespace-nowrap lg:hidden">
              <span class="text-border" aria-hidden="true">·</span>
              <span class="tabular-nums">
                {{ formatContextLength(model.context_length) }}
                <span class="font-sans lowercase tracking-wide">{{
                  t("models.contextShort")
                }}</span>
              </span>
            </span>
          </template>
          <template v-if="model.description">
            <span class="inline-flex min-w-0 items-center gap-2">
              <span class="text-border" aria-hidden="true">·</span>
              <!-- Prose, not an identifier: the row sets font-mono text-[11px]
                   for the data around it, which made the description the
                   smallest text in the line it dominates. -->
              <span class="min-w-0 truncate font-sans text-xs">{{ model.description }}</span>
            </span>
          </template>
        </div>
      </div>

      <!-- Data columns: fixed widths shared with ModelListHead so every row
           aligns like the table. The full grammar shows at lg; between sm and
           lg only IN/OUT stay (CACHED is one tap away in either's popover);
           below sm the meta line above carries the context value. -->
      <div class="model-col-ctx hidden justify-end lg:flex">
        <ModelContextCell :context-length="model.context_length" />
      </div>
      <div class="model-col-price hidden justify-end sm:flex">
        <ModelPricingCell :model="model" field="input" />
      </div>
      <div class="model-col-price hidden justify-end sm:flex">
        <ModelPricingCell :model="model" field="output" />
      </div>
      <div class="model-col-price hidden justify-end lg:flex">
        <ModelPricingCell :model="model" field="cached" />
      </div>

      <!-- Actions -->
      <div
        class="model-col-actions flex items-center justify-end gap-1 opacity-100 transition-opacity [@media(hover:hover)]:opacity-0 [@media(hover:hover)]:group-hover:opacity-100 [@media(hover:hover)]:group-focus-within:opacity-100"
      >
        <Button
          variant="ghost"
          size="icon"
          class="h-9 w-9"
          :disabled="isLoading"
          :aria-label="t('common.editNamed', { name: model.name })"
          @click.stop="emit('edit')"
        >
          <Edit class="w-4 h-4" />
        </Button>
        <Button
          variant="ghost"
          size="icon"
          class="h-9 w-9 text-muted-foreground hover:text-destructive hover:bg-destructive/10"
          :disabled="isLoading"
          :aria-label="t('common.deleteNamed', { name: model.name })"
          @click.stop="emit('delete')"
        >
          <Trash2 class="w-4 h-4" />
        </Button>
      </div>
    </div>
  </article>
</template>
