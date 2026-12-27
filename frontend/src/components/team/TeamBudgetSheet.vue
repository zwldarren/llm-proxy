<script setup lang="ts">
import { Loader2, RotateCcw, Wallet } from "@lucide/vue";
import { useI18n } from "vue-i18n";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Sheet, SheetContent, SheetFooter, SheetHeader } from "@/components/ui/sheet";
import { formatBudgetAmount } from "@/composables/useBudgetDisplay";
import type { TeamBudgetPeriod, TeamMember } from "@/services/api/team";

type BudgetPeriodChoice = TeamBudgetPeriod | "none";

const open = defineModel<boolean>("open", { required: true });
const budgetUsd = defineModel<number | string | null>("budgetUsd", { required: true });
const budgetPeriod = defineModel<BudgetPeriodChoice>("budgetPeriod", { required: true });
const budgetResetDay = defineModel<number>("budgetResetDay", { required: true });

defineProps<{
  member: TeamMember | null;
  normalizedBudgetUsd: number | null;
  isSaving: boolean;
  isResetting: boolean;
}>();

const emit = defineEmits<{
  save: [];
  reset: [];
}>();

const { t, locale } = useI18n();
</script>

<template>
  <Sheet v-model:open="open">
    <SheetContent side="right" size="sm">
      <SheetHeader :icon="Wallet" :title="t('team.manageBudget')">
        <template #description>
          {{ t("team.manageBudgetDescription") }} —
          <span class="font-medium">{{ member?.username }}</span>
        </template>
      </SheetHeader>
      <div class="flex-1 overflow-y-auto px-4 sm:px-6 py-4 space-y-4">
        <div class="space-y-2">
          <Label for="member-budget-usd">{{ t("apiKeys.budget") }}</Label>
          <div class="flex items-center gap-2">
            <div class="relative flex-1">
              <span
                class="absolute left-3 top-1/2 -translate-y-1/2 text-sm text-muted-foreground pointer-events-none"
                aria-hidden="true"
                >$</span
              >
              <Input
                id="member-budget-usd"
                v-model.number="budgetUsd"
                type="number"
                min="0"
                step="any"
                :placeholder="t('apiKeys.budgetPlaceholder')"
                class="pl-7"
                :disabled="isSaving"
              />
            </div>
            <Select v-model="budgetPeriod" :disabled="normalizedBudgetUsd === null">
              <SelectTrigger class="w-32" :aria-label="t('team.budget')">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="none">{{ t("apiKeys.periodNone") }}</SelectItem>
                <SelectItem value="daily">{{ t("apiKeys.periodDaily") }}</SelectItem>
                <SelectItem value="weekly">{{ t("apiKeys.periodWeekly") }}</SelectItem>
                <SelectItem value="monthly">{{ t("apiKeys.periodMonthly") }}</SelectItem>
              </SelectContent>
            </Select>
          </div>
          <!-- Monthly reset day -->
          <div
            v-if="budgetPeriod === 'monthly' && normalizedBudgetUsd !== null"
            class="flex items-center gap-2 text-xs text-muted-foreground"
          >
            <span>{{ t("apiKeys.resetDayPrefix") }}</span>
            <Select v-model="budgetResetDay">
              <SelectTrigger class="w-18 h-8 text-xs" :aria-label="t('apiKeys.resetDayPrefix')">
                <SelectValue />
              </SelectTrigger>
              <SelectContent class="max-h-56">
                <SelectItem v-for="day in 31" :key="day" :value="day">{{ day }}</SelectItem>
              </SelectContent>
            </Select>
            <span>{{ t("apiKeys.resetDaySuffix") }}</span>
          </div>
          <p class="text-xs text-muted-foreground">
            {{ budgetPeriod === "none" ? t("team.budgetHelpNone") : t("team.budgetHelp") }}
          </p>
          <p class="text-xs text-muted-foreground">{{ t("team.budgetEmptyHint") }}</p>
        </div>

        <!-- Current window spend + manual reset (only when a budget exists) -->
        <div
          v-if="member?.budget_usd != null"
          class="flex items-center justify-between rounded-lg border border-border/50 bg-muted/15 px-3 py-2.5"
        >
          <span class="text-xs text-muted-foreground">
            {{ t("team.currentWindowSpend") }}:
            <span class="font-medium text-foreground">
              {{ formatBudgetAmount(member.budget_spend_usd, locale) }}
            </span>
            — {{ t("team.resetSpendHint") }}
          </span>
          <Button
            variant="outline"
            size="sm"
            :disabled="isSaving || isResetting"
            @click="emit('reset')"
          >
            <Loader2 v-if="isResetting" class="h-3.5 w-3.5 mr-1.5 animate-spin" />
            <RotateCcw v-else class="w-3.5 h-3.5 mr-1.5" />
            {{ t("team.resetSpend") }}
          </Button>
        </div>
      </div>
      <SheetFooter>
        <Button variant="outline" :disabled="isSaving" @click="open = false">
          {{ t("common.cancel") }}
        </Button>
        <Button :disabled="isSaving" @click="emit('save')">
          <Loader2 v-if="isSaving" class="h-4 w-4 animate-spin" />
          {{ t("common.save") }}
        </Button>
      </SheetFooter>
    </SheetContent>
  </Sheet>
</template>
