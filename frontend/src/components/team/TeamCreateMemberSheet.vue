<script setup lang="ts">
import { nextTick, watch } from "vue";
import { Loader2, Users } from "@lucide/vue";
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
import { passwordRequirementsText } from "@/utils/password";

export type CreateFieldErrors = Partial<
  Record<"username" | "password" | "confirm" | "budget" | "rateLimit", string>
>;
type BudgetPeriodChoice = TeamBudgetPeriod | "none";

const open = defineModel<boolean>("open", { required: true });
const username = defineModel<string>("username", { required: true });
const password = defineModel<string>("password", { required: true });
const confirmPassword = defineModel<string>("confirmPassword", { required: true });
const role = defineModel<TeamRole>("role", { required: true });
const models = defineModel<string[] | null>("models", { required: true });
const budgetUsd = defineModel<number | string | null>("budgetUsd", { default: null });
const budgetPeriod = defineModel<BudgetPeriodChoice>("budgetPeriod", { default: "none" });
const budgetResetDay = defineModel<number>("budgetResetDay", { default: 1 });
const rateLimitRpm = defineModel<number | string | null>("rateLimitRpm", { default: null });

const props = withDefaults(
  defineProps<{
    roleOptions: readonly TeamRole[];
    roleLabel: (role: TeamRole) => string;
    availableModels: AccessScopeItem[];
    normalizedBudget?: number | null;
    fieldErrors?: CreateFieldErrors;
    serverError?: string | null;
    isCreating: boolean;
  }>(),
  {
    normalizedBudget: null,
    fieldErrors: () => ({}),
    serverError: null,
  }
);

const emit = defineEmits<{
  submit: [];
}>();

const { t } = useI18n();

// Move focus to the first invalid field when a submit fails validation.
watch(
  () => props.fieldErrors,
  (errors) => {
    const target = errors.username
      ? "create-username"
      : errors.password
        ? "create-password"
        : errors.confirm
          ? "create-confirm-password"
          : errors.budget
            ? "create-budget"
            : errors.rateLimit
              ? "create-rate-limit"
              : null;
    if (target) void nextTick(() => document.getElementById(target)?.focus());
  }
);
</script>

<template>
  <Sheet v-model:open="open">
    <SheetContent side="right" size="lg">
      <SheetHeader
        :icon="Users"
        :title="t('team.createMember')"
        :description="t('team.description')"
      />
      <div class="flex-1 overflow-y-auto px-4 sm:px-6 py-4 space-y-4">
        <div class="space-y-2">
          <Label for="create-username"
            >{{ t("team.username") }} <span class="text-status-error">*</span></Label
          >
          <Input
            id="create-username"
            v-model="username"
            :placeholder="t('auth.username')"
            :disabled="isCreating"
            :aria-invalid="!!fieldErrors.username"
            :aria-describedby="fieldErrors.username ? 'create-username-error' : undefined"
            @keydown.enter="emit('submit')"
          />
          <p
            v-if="fieldErrors.username"
            id="create-username-error"
            role="alert"
            class="text-status-error text-xs"
          >
            {{ fieldErrors.username }}
          </p>
        </div>
        <div class="space-y-2">
          <Label for="create-password"
            >{{ t("team.password") }} <span class="text-status-error">*</span></Label
          >
          <Input
            id="create-password"
            v-model="password"
            type="password"
            :disabled="isCreating"
            :aria-invalid="!!fieldErrors.password"
            :aria-describedby="
              fieldErrors.password ? 'create-password-error' : 'create-password-help'
            "
            @keydown.enter="emit('submit')"
          />
          <p
            v-if="fieldErrors.password"
            id="create-password-error"
            role="alert"
            class="text-status-error text-xs"
          >
            {{ fieldErrors.password }}
          </p>
          <p v-else id="create-password-help" class="text-xs text-muted-foreground">
            {{ password ? passwordRequirementsText() : t("auth.passwordTooShort") }}
          </p>
        </div>
        <div class="space-y-2">
          <Label for="create-confirm-password"
            >{{ t("team.confirmPassword") }} <span class="text-status-error">*</span></Label
          >
          <Input
            id="create-confirm-password"
            v-model="confirmPassword"
            type="password"
            :disabled="isCreating"
            :aria-invalid="!!fieldErrors.confirm"
            :aria-describedby="fieldErrors.confirm ? 'create-confirm-error' : undefined"
            @keydown.enter="emit('submit')"
          />
          <p
            v-if="fieldErrors.confirm"
            id="create-confirm-error"
            role="alert"
            class="text-status-error text-xs"
          >
            {{ fieldErrors.confirm }}
          </p>
        </div>
        <div class="space-y-2">
          <Label for="create-role"
            >{{ t("team.role") }} <span class="text-status-error">*</span></Label
          >
          <Select v-model="role" :disabled="isCreating">
            <SelectTrigger id="create-role">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem v-for="option in roleOptions" :key="option" :value="option">
                {{ roleLabel(option) }}
              </SelectItem>
            </SelectContent>
          </Select>
          <p class="text-xs text-muted-foreground">
            {{ t(role === "admin" ? "team.roleHelpAdmin" : "team.roleHelpViewer") }}
          </p>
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
            :disabled="isCreating"
            mono
          />
        </div>

        <!-- Optional limits configured up front so a new teammate needs no
             follow-up budget / rate-limit round-trips. -->
        <section
          class="space-y-3 border-t border-border/60 pt-4"
          aria-labelledby="create-budget-heading"
        >
          <h3
            id="create-budget-heading"
            class="text-xs font-medium uppercase tracking-wide text-muted-foreground"
          >
            {{ t("team.budget") }}
          </h3>
          <div class="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div class="space-y-2">
              <Label for="create-budget">{{ t("apiKeys.budget") }}</Label>
              <Input
                id="create-budget"
                v-model="budgetUsd"
                type="number"
                min="0"
                step="0.01"
                :placeholder="t('team.budgetEmptyHint')"
                :disabled="isCreating"
                :aria-invalid="!!fieldErrors.budget"
                :aria-describedby="fieldErrors.budget ? 'create-budget-error' : undefined"
              />
            </div>
            <div class="space-y-2">
              <Label for="create-budget-period">{{ t("team.budgetPeriod") }}</Label>
              <Select v-model="budgetPeriod" :disabled="isCreating || normalizedBudget === null">
                <SelectTrigger id="create-budget-period">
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
          <div
            v-if="budgetPeriod === 'monthly' && normalizedBudget !== null"
            class="flex items-center gap-2 text-xs text-muted-foreground"
          >
            <span>{{ t("apiKeys.resetDayPrefix") }}</span>
            <Select v-model="budgetResetDay" :disabled="isCreating">
              <SelectTrigger class="w-18 h-8 text-xs" :aria-label="t('apiKeys.resetDayPrefix')">
                <SelectValue />
              </SelectTrigger>
              <SelectContent class="max-h-56">
                <SelectItem v-for="day in 31" :key="day" :value="day">{{ day }}</SelectItem>
              </SelectContent>
            </Select>
            <span>{{ t("apiKeys.resetDaySuffix") }}</span>
          </div>
          <p
            v-if="fieldErrors.budget"
            id="create-budget-error"
            role="alert"
            class="text-xs text-status-error"
          >
            {{ fieldErrors.budget }}
          </p>
        </section>

        <section
          class="space-y-3 border-t border-border/60 pt-4"
          aria-labelledby="create-rate-limit-heading"
        >
          <h3
            id="create-rate-limit-heading"
            class="text-xs font-medium uppercase tracking-wide text-muted-foreground"
          >
            {{ t("team.rateLimit") }}
          </h3>
          <div class="space-y-2">
            <Label for="create-rate-limit">{{ t("team.rateLimit") }}</Label>
            <Input
              id="create-rate-limit"
              v-model="rateLimitRpm"
              type="number"
              min="1"
              step="1"
              :placeholder="t('team.rateLimitEmptyHint')"
              :disabled="isCreating"
              :aria-invalid="!!fieldErrors.rateLimit"
              :aria-describedby="fieldErrors.rateLimit ? 'create-rate-limit-error' : undefined"
            />
          </div>
          <p
            v-if="fieldErrors.rateLimit"
            id="create-rate-limit-error"
            role="alert"
            class="text-xs text-status-error"
          >
            {{ fieldErrors.rateLimit }}
          </p>
        </section>
      </div>
      <SheetFooter class="flex-col sm:flex-col items-stretch gap-2">
        <p
          v-if="serverError"
          role="alert"
          class="rounded-lg border border-status-error/30 bg-status-error/10 px-3 py-2 text-xs text-status-error"
        >
          {{ serverError }}
        </p>
        <div class="flex flex-col-reverse gap-2 sm:flex-row sm:justify-end">
          <Button variant="outline" :disabled="isCreating" @click="open = false">
            {{ t("common.cancel") }}
          </Button>
          <Button :disabled="isCreating" @click="emit('submit')">
            <Loader2 v-if="isCreating" class="h-4 w-4 animate-spin" />
            {{ t("team.addMember") }}
          </Button>
        </div>
      </SheetFooter>
    </SheetContent>
  </Sheet>
</template>
