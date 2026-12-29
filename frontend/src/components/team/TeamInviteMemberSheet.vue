<script setup lang="ts">
import { Loader2, Mail } from "@lucide/vue";
import { useI18n } from "vue-i18n";
import AccessScopePicker, { type AccessScopeItem } from "@/components/common/AccessScopePicker.vue";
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
import type { TeamBudgetPeriod, TeamRole } from "@/services/api/team";
import { nextTick, watch } from "vue";

type BudgetPeriodChoice = TeamBudgetPeriod | "none";

const open = defineModel<boolean>("open", { required: true });
const email = defineModel<string>("email", { required: true });
const role = defineModel<TeamRole>("role", { required: true });
const models = defineModel<string[] | null>("models", { required: true });
const budgetUsd = defineModel<number | string | null>("budgetUsd", { required: true });
const budgetPeriod = defineModel<BudgetPeriodChoice>("budgetPeriod", { required: true });
const budgetResetDay = defineModel<number>("budgetResetDay", { required: true });

const props = defineProps<{
  roleOptions: readonly TeamRole[];
  roleLabel: (role: TeamRole) => string;
  availableModels: AccessScopeItem[];
  normalizedBudget: number | null;
  inviteUrl: string;
  error: string | null;
  emailError?: string | null;
  isInviting: boolean;
}>();

const emit = defineEmits<{
  submit: [];
  copy: [];
}>();

const { t } = useI18n();

watch(
  () => props.emailError,
  (error) => {
    if (error) void nextTick(() => document.getElementById("invite-email")?.focus());
  }
);
</script>

<template>
  <Sheet v-model:open="open">
    <SheetContent side="right" size="sm">
      <SheetHeader
        :icon="Mail"
        :title="t('team.inviteMember')"
        :description="t('team.inviteDescription')"
      />
      <div class="flex-1 overflow-y-auto px-4 sm:px-6 py-4 space-y-4">
        <div class="space-y-2">
          <Label for="invite-email"
            >{{ t("team.inviteEmail") }} <span class="text-status-error">*</span></Label
          >
          <Input
            id="invite-email"
            v-model="email"
            type="email"
            :disabled="isInviting || !!inviteUrl"
            :aria-invalid="!!error || !!emailError"
            :aria-describedby="
              emailError ? 'invite-email-error' : error ? 'invite-server-error' : undefined
            "
            @keydown.enter="emit('submit')"
          />
          <p
            v-if="emailError"
            id="invite-email-error"
            role="alert"
            class="text-status-error text-xs"
          >
            {{ emailError }}
          </p>
        </div>
        <div class="space-y-2">
          <Label for="invite-role"
            >{{ t("team.role") }} <span class="text-status-error">*</span></Label
          >
          <Select v-model="role" :disabled="isInviting || !!inviteUrl">
            <SelectTrigger id="invite-role">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem v-for="option in roleOptions" :key="option" :value="option">
                {{ roleLabel(option) }}
              </SelectItem>
            </SelectContent>
          </Select>
        </div>
        <div class="space-y-2">
          <Label>{{ t("team.allowedModels") }}</Label>
          <AccessScopePicker
            v-model="models"
            :items="availableModels"
            :all-label="t('team.allModels')"
            :all-help-text="t('team.allowAllModelsHelp')"
            :search-placeholder="t('team.searchModels')"
            :empty-available-text="t('team.noModelsAvailable')"
            :empty-search-text="t('team.noModelsFound')"
            :empty-text="t('team.denyAllWarning')"
            empty-meaning="deny"
            :disabled="isInviting || !!inviteUrl"
            mono
          />
        </div>
        <div class="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <div class="space-y-2">
            <Label for="invite-budget">{{ t("team.budget") }}</Label>
            <Input
              id="invite-budget"
              v-model="budgetUsd"
              type="number"
              min="0"
              step="0.01"
              :placeholder="t('team.budgetEmptyHint')"
              :disabled="isInviting || !!inviteUrl"
            />
          </div>
          <div class="space-y-2">
            <Label for="invite-budget-period">{{ t("team.budgetPeriod") }}</Label>
            <Select
              v-model="budgetPeriod"
              :disabled="isInviting || !!inviteUrl || normalizedBudget === null"
            >
              <SelectTrigger id="invite-budget-period">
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
        </div>
        <!-- Monthly reset day: the invite preset otherwise always resets on the 1st. -->
        <div
          v-if="budgetPeriod === 'monthly' && normalizedBudget !== null"
          class="flex items-center gap-2 text-xs text-muted-foreground"
        >
          <span>{{ t("apiKeys.resetDayPrefix") }}</span>
          <Select v-model="budgetResetDay" :disabled="isInviting || !!inviteUrl">
            <SelectTrigger class="w-18 h-8 text-xs" :aria-label="t('apiKeys.resetDayPrefix')">
              <SelectValue />
            </SelectTrigger>
            <SelectContent class="max-h-56">
              <SelectItem v-for="day in 31" :key="day" :value="day">{{ day }}</SelectItem>
            </SelectContent>
          </Select>
          <span>{{ t("apiKeys.resetDaySuffix") }}</span>
        </div>
        <p class="text-xs text-muted-foreground">{{ t("team.invitePresetsHelp") }}</p>
        <div v-if="inviteUrl" class="space-y-2">
          <Label>{{ t("team.inviteLink") }}</Label>
          <div class="flex gap-2">
            <Input :model-value="inviteUrl" readonly class="font-mono text-xs" />
            <Button variant="outline" class="shrink-0" @click="emit('copy')">
              {{ t("team.inviteCopy") }}
            </Button>
          </div>
          <p class="text-xs text-muted-foreground">{{ t("team.inviteLinkHelp") }}</p>
        </div>
      </div>
      <SheetFooter class="flex-col sm:flex-col items-stretch gap-2">
        <p
          v-if="error && !emailError"
          id="invite-server-error"
          role="alert"
          class="rounded-lg border border-status-error/30 bg-status-error/10 px-3 py-2 text-xs text-status-error"
        >
          {{ error }}
        </p>
        <div class="flex flex-col-reverse gap-2 sm:flex-row sm:justify-end">
          <Button variant="outline" :disabled="isInviting" @click="open = false">
            {{ t("common.cancel") }}
          </Button>
          <Button v-if="!inviteUrl" :disabled="isInviting" @click="emit('submit')">
            <Loader2 v-if="isInviting" class="h-4 w-4 animate-spin" />
            {{ t("team.inviteCreate") }}
          </Button>
        </div>
      </SheetFooter>
    </SheetContent>
  </Sheet>
</template>
