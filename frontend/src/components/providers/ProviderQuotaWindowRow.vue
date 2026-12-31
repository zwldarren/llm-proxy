<script setup lang="ts">
import { ChevronDown, ChevronRight, Info, OctagonAlert, TriangleAlert } from "@lucide/vue";
import { computed, ref } from "vue";
import { useI18n } from "vue-i18n";
import BudgetMeter from "@/components/common/BudgetMeter.vue";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import type {
  ProviderBalanceItem,
  ProviderQuotaEstimateWindow,
  ProviderQuotaModelEquivalent,
  ProviderQuotaWindow,
} from "@/types/schemas";
import { formatDate } from "@/utils/format";
import { useProviderQuotaStore, type QuotaDisplayMode } from "@/stores/providerQuota";
import {
  estimateBasisHint,
  estimateCostLabel,
  estimateModelLabel,
  formatPercentBurnPerDay,
  formatQuotaMoney,
  windowLabel,
  windowPace,
  windowPaceMarkerRatio,
  windowRemainingPercent,
  windowShortName,
  windowStatusInfo,
  windowUsedPercent,
} from "./providerQuota";

const props = withDefaults(
  defineProps<{
    providerName: string;
    window: ProviderQuotaWindow;
    estimate?: ProviderQuotaEstimateWindow | null;
    /** Matching upstream balance (e.g. OpenRouter `key_limit`), for exact dollar amounts. */
    balance?: ProviderBalanceItem | null;
    displayMode?: QuotaDisplayMode;
  }>(),
  { estimate: null, balance: null, displayMode: undefined }
);

const { t } = useI18n();
const quotaStore = useProviderQuotaStore();

const effectiveMode = computed<QuotaDisplayMode>(() => props.displayMode ?? quotaStore.displayMode);

const title = computed(() => windowLabel(props.window, t));
const shortTitle = computed(() => windowShortName(props.window, t));
const usedValue = computed(() => windowUsedPercent(props.window));
const remainingValue = computed(() => windowRemainingPercent(props.window));
const displayValue = computed(() =>
  effectiveMode.value === "used" ? usedValue.value : remainingValue.value
);
const percentText = computed(() =>
  displayValue.value === null ? "—" : `${Math.round(displayValue.value)}%`
);
const barRatio = computed(() => (displayValue.value === null ? null : displayValue.value / 100));

const pace = computed(() => windowPace(props.window));
const statusInfo = computed(() =>
  windowStatusInfo(props.window, props.estimate ?? null, t, Date.now())
);
const markerRatio = computed(() => windowPaceMarkerRatio(props.window, effectiveMode.value));

const barAriaValue = computed(() =>
  usedValue.value !== null && remainingValue.value !== null
    ? t("providers.quotaBarAriaValue", {
        used: Math.round(usedValue.value),
        remaining: Math.round(remainingValue.value),
      })
    : percentText.value
);
const meterLabel = computed(() => `${title.value} · ${barAriaValue.value}`);
const rowAriaLabel = computed(() => `${meterLabel.value} · ${statusInfo.value.text}`);

const statusTextClass = computed(() => {
  switch (statusInfo.value.tone) {
    case "error":
      return "text-status-error font-medium";
    case "warning":
      return "text-status-warning font-medium";
    case "muted":
      return "text-muted-foreground/70";
    default:
      return "text-muted-foreground";
  }
});

const estimateItem = computed(() => props.estimate ?? null);

const fullWindowLimit = computed(() => {
  const limit = estimateItem.value?.estimated_limit_usd;
  return limit === null || limit === undefined ? null : formatQuotaMoney(limit, "USD");
});

const windowSpend = computed(() =>
  estimateItem.value ? estimateCostLabel(estimateItem.value.usage, t) : null
);

const unpricedCount = computed(() => estimateItem.value?.usage.unpriced_requests ?? 0);

const percentBurn = computed(() =>
  estimateItem.value?.percent_burn_per_day !== null &&
  estimateItem.value?.percent_burn_per_day !== undefined
    ? formatPercentBurnPerDay(estimateItem.value.percent_burn_per_day, t)
    : null
);

const balanceLine = computed(() => {
  const b = props.balance;
  if (!b) return "";
  const parts: string[] = [];
  if (b.used !== null && b.used !== undefined) {
    parts.push(`${t("providers.quotaUsedTotal")} ${formatQuotaMoney(b.used, b.currency)}`);
  }
  if (b.limit !== null && b.limit !== undefined && b.limit > 0) {
    parts.push(t("providers.quotaLimitShort", { limit: formatQuotaMoney(b.limit, b.currency) }));
  }
  return parts.join(" · ");
});

const models = computed(() => estimateItem.value?.models ?? []);
const hasPriorModels = computed(() => models.value.some((m) => !m.calibrated));
const expanded = ref(false);

function modelRateHint(model: ProviderQuotaModelEquivalent): string {
  if (model.calibrated) {
    return t("providers.quotaEstimateCalibratedHint", {
      count: estimateItem.value?.calibration_pairs ?? 0,
    });
  }
  return t("providers.quotaEstimatePriorHint");
}
</script>

<template>
  <div class="@container/window py-3 first:pt-1 last:pb-1" :data-quota-window="window.id">
    <Tooltip>
      <TooltipTrigger as-child>
        <div
          class="rounded-md outline-none focus-visible:ring-2 focus-visible:ring-ring"
          tabindex="0"
          :aria-label="rowAriaLabel"
        >
          <div
            class="grid grid-cols-[3.75rem_minmax(0,1fr)_3.25rem] items-center gap-x-2.5 @sm/window:grid-cols-[3.75rem_minmax(0,1fr)_3.5rem_minmax(0,11.5rem)] @sm/window:gap-x-3"
          >
            <span
              class="truncate text-xs font-medium text-muted-foreground"
              :title="title"
              :data-mode="effectiveMode"
            >
              {{ shortTitle }}
            </span>

            <BudgetMeter
              class="h-2"
              :ratio="barRatio"
              :label="meterLabel"
              :value-text="barAriaValue"
              :mode="effectiveMode"
              :bar-class="statusInfo.barClass"
              :marker-ratio="markerRatio"
            />

            <span
              class="text-right font-mono text-base font-semibold tabular-nums text-foreground"
              :data-quota-percent="window.id"
            >
              {{ percentText }}
            </span>

            <div
              class="col-span-2 col-start-2 mt-1.5 flex min-w-0 items-center gap-1 text-xs tabular-nums @sm/window:col-span-1 @sm/window:col-start-auto @sm/window:mt-0"
            >
              <TriangleAlert
                v-if="statusInfo.tone === 'warning'"
                class="size-3 shrink-0 text-status-warning"
                aria-hidden="true"
              />
              <OctagonAlert
                v-else-if="statusInfo.tone === 'error'"
                class="size-3 shrink-0 text-status-error"
                aria-hidden="true"
              />
              <span
                class="truncate"
                :class="statusTextClass"
                :data-window-projection="statusInfo.fromProjection ? window.id : undefined"
                :data-window-status="statusInfo.tone"
              >
                {{ statusInfo.text }}
              </span>
            </div>
          </div>
        </div>
      </TooltipTrigger>
      <TooltipContent class="max-w-xs text-xs leading-relaxed">
        <p class="font-medium text-foreground">{{ title }}</p>
        <p
          v-if="usedValue !== null && remainingValue !== null"
          class="mt-1 font-mono tabular-nums text-foreground"
        >
          {{
            t("providers.quotaBarAriaValue", {
              used: Math.round(usedValue),
              remaining: Math.round(remainingValue),
            })
          }}
        </p>
        <p v-if="pace" class="mt-1 font-mono tabular-nums text-muted-foreground">
          {{
            t("providers.quotaTimeElapsedLabel", { percent: Math.round(pace.elapsedRatio * 100) })
          }}
        </p>
        <p v-if="window.resets_at" class="mt-0.5 text-muted-foreground">
          {{ t("providers.quotaResetAtLabel", { time: formatDate(window.resets_at) }) }}
        </p>
        <p v-if="statusInfo.detailText" class="mt-1" :class="statusTextClass">
          {{ statusInfo.detailText }}
        </p>
        <p class="mt-1.5 border-t border-border/50 pt-1.5 text-[11px] text-muted-foreground">
          {{ t("providers.quotaPaceTickHint") }}
        </p>
      </TooltipContent>
    </Tooltip>

    <!-- Quiet secondary line aligned to the bar's left edge -->
    <div
      v-if="estimateItem || balanceLine || models.length > 0"
      class="mt-1.5 flex flex-wrap items-center gap-x-3 gap-y-1 pl-[4.375rem] text-[11px] text-muted-foreground @sm/window:pl-[4.5rem]"
    >
      <span v-if="balanceLine" class="font-mono tabular-nums">{{ balanceLine }}</span>
      <template v-if="estimateItem">
        <span
          class="inline-flex flex-wrap items-center gap-x-2 gap-y-0.5"
          :data-window-spend="window.id"
        >
          <Tooltip>
            <TooltipTrigger as-child>
              <button
                type="button"
                class="inline-flex cursor-pointer items-center gap-1 rounded whitespace-nowrap transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                :aria-label="`${t('providers.quotaEstimateWindowSpend')} ${windowSpend} — ${t('providers.quotaEstimateWindowMetaTooltipTitle')}`"
              >
                <span>{{ t("providers.quotaEstimateWindowSpend") }}</span>
                <span class="font-mono font-medium tabular-nums text-foreground">{{
                  windowSpend
                }}</span>
                <Info class="size-2.5 shrink-0 text-muted-foreground/60" aria-hidden="true" />
              </button>
            </TooltipTrigger>
            <TooltipContent class="max-w-xs text-xs leading-relaxed">
              <p class="font-medium text-foreground">
                {{ t("providers.quotaEstimateWindowMetaTooltipTitle") }}
              </p>
              <p class="mt-1">{{ estimateBasisHint(estimateItem, t) }}</p>
              <p v-if="percentBurn" class="mt-1 text-muted-foreground">
                {{ t("providers.quotaEstimateBurnLabel") }}:
                <span class="font-mono text-foreground">{{ percentBurn }}</span>
              </p>
            </TooltipContent>
          </Tooltip>
          <span
            v-if="fullWindowLimit"
            class="whitespace-nowrap tabular-nums text-muted-foreground/80"
          >
            {{ t("providers.quotaEstimateFullWindow") }}
            <span class="ml-0.5 font-mono text-foreground">{{ fullWindowLimit }}</span>
          </span>
        </span>
        <span
          v-if="unpricedCount > 0"
          class="text-status-warning"
          :title="t('providers.quotaEstimateUnpricedNote', { count: unpricedCount })"
        >
          ({{ t("providers.quotaEstimateUnpricedInline", { count: unpricedCount }) }})
        </span>
      </template>

      <button
        v-if="models.length > 0"
        type="button"
        class="ml-auto inline-flex cursor-pointer items-center gap-1 rounded py-0.5 font-medium text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring max-sm:min-h-11"
        :aria-expanded="expanded"
        :aria-controls="`quota-models-${providerName}-${window.id}`"
        @click="expanded = !expanded"
      >
        <ChevronRight v-if="!expanded" class="size-3" aria-hidden="true" />
        <ChevronDown v-else class="size-3" aria-hidden="true" />
        {{ t("providers.quotaModelEstimatesToggle", { count: models.length }) }}
      </button>
    </div>

    <!-- Expanded per-model equivalent breakdown -->
    <div v-if="models.length > 0 && expanded" class="mt-1.5 pl-[4.375rem] @sm/window:pl-[4.5rem]">
      <div :id="`quota-models-${providerName}-${window.id}`" class="space-y-1.5">
        <div class="overflow-x-auto">
          <table class="w-full text-left text-xs">
            <thead>
              <tr class="border-b border-border/50 text-[11px] font-normal text-muted-foreground">
                <th scope="col" class="py-1.5 pr-2 font-normal">{{ t("logs.model") }}</th>
                <th scope="col" class="px-2 py-1.5 text-right font-normal whitespace-nowrap">
                  {{ t("providers.quotaEstimateModelUsageHeader") }}
                </th>
                <th scope="col" class="px-2 py-1.5 text-right font-normal whitespace-nowrap">
                  {{ t("providers.quotaEstimateRemainingHeader") }}
                </th>
                <th scope="col" class="py-1.5 pl-2 text-right font-normal whitespace-nowrap">
                  {{ t("providers.quotaEstimateAllowanceHeader") }}
                </th>
              </tr>
            </thead>
            <tbody class="divide-y divide-border/30">
              <tr
                v-for="(model, mIndex) in models"
                :key="model.model ?? `unattributed-${mIndex}`"
                :data-estimate-model="model.model ?? undefined"
              >
                <td
                  class="max-w-[14rem] truncate py-1.5 pr-2 font-mono text-xs whitespace-nowrap text-foreground"
                  :title="estimateModelLabel(model.model, t)"
                >
                  {{ estimateModelLabel(model.model, t) }}
                </td>
                <td
                  class="px-2 py-1.5 text-right font-mono text-xs whitespace-nowrap tabular-nums text-muted-foreground"
                >
                  {{
                    model.usage_cost_usd !== null
                      ? formatQuotaMoney(model.usage_cost_usd, "USD")
                      : "—"
                  }}
                </td>
                <td
                  class="px-2 py-1.5 text-right font-mono text-xs whitespace-nowrap tabular-nums text-foreground"
                >
                  <Tooltip>
                    <TooltipTrigger as-child>
                      <span
                        class="cursor-help border-b border-dotted border-border underline-offset-2"
                        :data-estimate-model-remaining="model.model ?? undefined"
                      >
                        {{
                          model.estimated_remaining_usd !== null
                            ? formatQuotaMoney(model.estimated_remaining_usd, "USD")
                            : "—"
                        }}<sup
                          v-if="!model.calibrated"
                          class="ml-0.5 font-sans text-[11px] text-muted-foreground"
                          :title="t('providers.quotaEstimatePriorHint')"
                        >
                          *
                        </sup>
                      </span>
                    </TooltipTrigger>
                    <TooltipContent class="max-w-xs text-xs">
                      <p>{{ modelRateHint(model) }}</p>
                      <p
                        v-if="model.quota_percent_per_usd !== null"
                        class="mt-0.5 font-mono tabular-nums text-muted-foreground"
                      >
                        {{
                          t("providers.quotaEstimateModelRowHint", {
                            rate: model.quota_percent_per_usd,
                          })
                        }}
                      </p>
                    </TooltipContent>
                  </Tooltip>
                </td>
                <td
                  class="py-1.5 pl-2 text-right font-mono text-xs whitespace-nowrap tabular-nums text-foreground"
                >
                  {{
                    model.estimated_limit_usd !== null
                      ? formatQuotaMoney(model.estimated_limit_usd, "USD")
                      : "—"
                  }}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
        <p v-if="hasPriorModels" class="text-[11px] text-muted-foreground">
          {{ t("providers.quotaEstimatePriorLegend") }}
        </p>
      </div>
    </div>
  </div>
</template>
