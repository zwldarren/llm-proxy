<script setup lang="ts">
import { ChevronDown, ChevronRight, Info } from "@lucide/vue";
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
import {
  estimateBasisHint,
  estimateCostLabel,
  estimateModelLabel,
  estimateProjectionTiming,
  formatPercentBurnPerDay,
  formatQuotaMoney,
  formatWindowResetLabel,
  quotaBarClass,
  windowLabel,
  windowRemainingPercent,
  windowTone,
} from "./providerQuota";

const props = defineProps<{
  providerName: string;
  window: ProviderQuotaWindow;
  estimate?: ProviderQuotaEstimateWindow | null;
  /** Matching upstream balance (e.g. OpenRouter `key_limit`), for exact dollar amounts. */
  balance?: ProviderBalanceItem | null;
}>();

const { t } = useI18n();

const title = computed(() => windowLabel(props.window, t));
const remaining = computed(() => windowRemainingPercent(props.window));
const tone = computed(() => windowTone(props.window));
const barRatio = computed(() => (remaining.value === null ? null : remaining.value / 100));
const barClass = computed(() =>
  quotaBarClass(remaining.value === null ? props.window.used_percent : 100 - remaining.value)
);
const resetLabel = computed(() => formatWindowResetLabel(props.window, t));

const remainingLabel = computed(() =>
  remaining.value === null
    ? "—"
    : t("providers.quotaRemainingPercent", { percent: Math.round(remaining.value) })
);

const meterLabel = computed(() => `${title.value} — ${remainingLabel.value}`);

const estimateItem = computed(() => props.estimate ?? null);

// Only surface a projection once upstream/local data yields an exhaustion time;
// "no estimate yet" repeated under every window is noise next to the reset clock.
const projection = computed(() =>
  estimateItem.value?.estimated_exhausted_at
    ? estimateProjectionTiming(estimateItem.value, t, Date.now())
    : null
);

const projectionTextClass = computed(() => {
  switch (projection.value?.tone) {
    case "error":
      return "text-status-error";
    case "warning":
      return "text-status-warning";
    case "muted":
      return "text-muted-foreground";
    default:
      return "text-foreground";
  }
});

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

const leftMetaParts = computed(() => {
  const parts: { key: string; text: string; title?: string; isProjection?: boolean }[] = [];
  if (balanceLine.value) parts.push({ key: "balance", text: balanceLine.value });
  if (projection.value) {
    parts.push({ key: "projection", text: projection.value.text, isProjection: true });
  }
  if (resetLabel.value) {
    parts.push({
      key: "reset",
      text: resetLabel.value,
      title: props.window.resets_at ? formatDate(props.window.resets_at) : undefined,
    });
  }
  return parts;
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
  <div class="space-y-2 py-3 first:pt-0 last:pb-0" :data-quota-window="window.id">
    <div class="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-0.5">
      <div class="flex items-center gap-2">
        <span class="text-xs font-semibold text-foreground">{{ title }}</span>
        <span
          v-if="tone !== 'normal'"
          class="text-[11px] font-medium"
          :class="tone === 'error' ? 'text-status-error' : 'text-status-warning'"
        >
          {{
            window.status === "rate-limited"
              ? t("providers.quotaRateLimited")
              : t("providers.quotaNearLimit")
          }}
        </span>
      </div>
      <span
        class="font-mono text-[13px] font-semibold tabular-nums whitespace-nowrap"
        :class="
          tone === 'normal'
            ? 'text-foreground'
            : tone === 'error'
              ? 'text-status-error'
              : tone === 'warning'
                ? 'text-status-warning'
                : 'text-muted-foreground'
        "
      >
        {{ remainingLabel }}
      </span>
    </div>

    <BudgetMeter
      :ratio="barRatio"
      :label="meterLabel"
      :value-text="remainingLabel"
      mode="remaining"
      :bar-class="barClass"
    />

    <div
      v-if="leftMetaParts.length > 0 || estimateItem"
      class="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 text-[11px]"
    >
      <div
        class="flex flex-wrap items-center gap-x-1.5 gap-y-0.5 tabular-nums text-muted-foreground"
      >
        <template v-for="(part, index) in leftMetaParts" :key="part.key">
          <span v-if="index > 0" aria-hidden="true" class="text-muted-foreground/50">·</span>
          <span
            :class="part.isProjection ? `font-medium ${projectionTextClass}` : 'tabular-nums'"
            :title="part.title"
            :data-window-projection="part.isProjection ? window.id : undefined"
          >
            {{ part.text }}
          </span>
        </template>
      </div>

      <div
        v-if="estimateItem"
        class="flex flex-wrap items-center justify-end gap-x-4 gap-y-1 text-muted-foreground"
        :data-window-spend="window.id"
      >
        <span v-if="fullWindowLimit" class="whitespace-nowrap tabular-nums">
          {{ t("providers.quotaEstimateFullWindow") }}
          <span class="ml-1 font-mono text-foreground/90">{{ fullWindowLimit }}</span>
        </span>
        <Tooltip>
          <TooltipTrigger as-child>
            <button
              type="button"
              class="relative inline-flex items-center gap-1.5 whitespace-nowrap rounded transition-colors after:absolute after:-inset-x-1 after:-inset-y-2.5 hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              :aria-label="`${t('providers.quotaEstimateWindowSpend')} ${windowSpend} — ${t('providers.quotaEstimateWindowMetaTooltipTitle')}`"
            >
              <Info class="size-3 shrink-0 text-muted-foreground/70" aria-hidden="true" />
              <span>{{ t("providers.quotaEstimateWindowSpend") }}</span>
              <span class="font-mono tabular-nums text-foreground/90">{{ windowSpend }}</span>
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
          v-if="unpricedCount > 0"
          class="ml-1.5 text-status-warning"
          :title="t('providers.quotaEstimateUnpricedNote', { count: unpricedCount })"
        >
          ({{ t("providers.quotaEstimateUnpricedInline", { count: unpricedCount }) }})
        </span>
      </div>
    </div>

    <!-- Collapsible per-model equivalent breakdown: hidden until asked for -->
    <div v-if="models.length > 0" class="pt-0.5">
      <button
        type="button"
        class="inline-flex items-center gap-1 rounded py-0.5 text-[11px] font-medium text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring max-sm:min-h-11"
        :aria-expanded="expanded"
        :aria-controls="`quota-models-${providerName}-${window.id}`"
        @click="expanded = !expanded"
      >
        <ChevronRight v-if="!expanded" class="size-3" aria-hidden="true" />
        <ChevronDown v-else class="size-3" aria-hidden="true" />
        {{ t("providers.quotaModelEstimatesToggle", { count: models.length }) }}
      </button>

      <div
        v-if="expanded"
        :id="`quota-models-${providerName}-${window.id}`"
        class="mt-2 space-y-1.5"
      >
        <div class="overflow-x-auto">
          <table class="w-full text-left text-xs">
            <thead>
              <tr class="border-b border-border/40 text-[11px] font-normal text-muted-foreground">
                <th scope="col" class="py-1 pr-1.5 font-normal">{{ t("logs.model") }}</th>
                <th scope="col" class="px-1.5 py-1 text-right font-normal whitespace-nowrap">
                  {{ t("providers.quotaEstimateModelUsageHeader") }}
                </th>
                <th scope="col" class="px-1.5 py-1 text-right font-normal whitespace-nowrap">
                  {{ t("providers.quotaEstimateRemainingHeader") }}
                </th>
                <th scope="col" class="py-1 pl-1.5 text-right font-normal whitespace-nowrap">
                  {{ t("providers.quotaEstimateAllowanceHeader") }}
                </th>
              </tr>
            </thead>
            <tbody class="divide-y divide-border/25">
              <tr
                v-for="(model, mIndex) in models"
                :key="model.model ?? `unattributed-${mIndex}`"
                :data-estimate-model="model.model ?? undefined"
              >
                <td
                  class="max-w-[8.5rem] truncate py-1.5 pr-1.5 font-mono text-xs whitespace-nowrap text-foreground"
                  :title="estimateModelLabel(model.model, t)"
                >
                  {{ estimateModelLabel(model.model, t) }}
                </td>
                <td
                  class="px-1.5 py-1.5 text-right font-mono tabular-nums text-xs whitespace-nowrap text-muted-foreground"
                >
                  {{
                    model.usage_cost_usd !== null
                      ? formatQuotaMoney(model.usage_cost_usd, "USD")
                      : "—"
                  }}
                </td>
                <td
                  class="px-1.5 py-1.5 text-right font-mono tabular-nums text-xs whitespace-nowrap text-foreground"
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
                  class="py-1.5 pl-1.5 text-right font-mono tabular-nums text-xs whitespace-nowrap text-foreground"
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
