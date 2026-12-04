<script setup lang="ts">
import { computed } from "vue";
import { useI18n } from "vue-i18n";
import { Wallet } from "@lucide/vue";
import { formatBudgetAmount, useBudgetDisplay } from "@/composables/useBudgetDisplay";
import type { MeBudget } from "@/services/api/me";
import BudgetMeter from "@/components/common/BudgetMeter.vue";

interface Props {
  budget: MeBudget;
}

const props = defineProps<Props>();

const { t, locale } = useI18n();

const { isBudgetExceeded, budgetRatio, budgetPeriodLabel, spendTitle, barClass } = useBudgetDisplay(
  {
    budgetUsd: computed(() => props.budget.budget_usd),
    budgetPeriod: computed(() => props.budget.budget_period),
    budgetResetDay: computed(() => props.budget.budget_reset_day),
    periodSpendUsd: computed(() => props.budget.period_spend_usd),
  },
  t
);
</script>

<template>
  <!-- Account-level budget envelope (admin-set): caps total spend across all
       of the user's keys. Only rendered when a budget is configured. -->
  <div
    v-if="budget.budget_usd !== null"
    class="flex items-center gap-3 rounded-lg border px-4 py-3"
    :class="
      isBudgetExceeded ? 'border-status-error/50 bg-status-error/5' : 'border-border/60 bg-muted/20'
    "
    :title="t('apiKeys.accountBudgetHelp')"
  >
    <Wallet class="h-4 w-4 shrink-0 text-muted-foreground" />
    <div class="min-w-0 flex-1">
      <div class="flex flex-wrap items-baseline gap-x-2 gap-y-0.5">
        <span class="text-xs font-medium">{{ t("apiKeys.accountBudget") }}</span>
        <span class="text-data text-muted-foreground" :title="spendTitle">
          <span :class="{ 'text-status-error font-medium': isBudgetExceeded }">
            {{ formatBudgetAmount(budget.period_spend_usd, locale) }}
          </span>
          / {{ formatBudgetAmount(budget.budget_usd, locale) }}
        </span>
        <span class="text-[10px] text-muted-foreground">{{ budgetPeriodLabel }}</span>
      </div>
      <BudgetMeter
        class="mt-1.5 max-w-48"
        :ratio="budgetRatio"
        :label="spendTitle"
        :bar-class="barClass"
      />
    </div>
  </div>
</template>
