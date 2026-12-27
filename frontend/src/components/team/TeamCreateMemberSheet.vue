<script setup lang="ts">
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
import type { TeamRole } from "@/services/api/team";
import { passwordRequirementsText } from "@/utils/password";

const open = defineModel<boolean>("open", { required: true });
const username = defineModel<string>("username", { required: true });
const password = defineModel<string>("password", { required: true });
const confirmPassword = defineModel<string>("confirmPassword", { required: true });
const role = defineModel<TeamRole>("role", { required: true });
const models = defineModel<string[] | null>("models", { required: true });

defineProps<{
  roleOptions: readonly TeamRole[];
  roleLabel: (role: TeamRole) => string;
  availableModels: AccessScopeItem[];
  error: string | null;
  isCreating: boolean;
}>();

const emit = defineEmits<{
  submit: [];
}>();

const { t } = useI18n();
</script>

<template>
  <Sheet v-model:open="open">
    <SheetContent side="right" size="sm">
      <SheetHeader
        :icon="Users"
        :title="t('team.createMember')"
        :description="t('team.description')"
      />
      <div class="flex-1 overflow-y-auto px-4 sm:px-6 py-4 space-y-4">
        <div class="space-y-2">
          <Label for="create-username">{{ t("team.username") }}</Label>
          <Input
            id="create-username"
            v-model="username"
            :placeholder="t('auth.username')"
            :disabled="isCreating"
            :aria-invalid="!!error"
            :aria-describedby="error ? 'create-error' : undefined"
            @keydown.enter="emit('submit')"
          />
        </div>
        <div class="space-y-2">
          <Label for="create-password">{{ t("team.password") }}</Label>
          <Input
            id="create-password"
            v-model="password"
            type="password"
            :disabled="isCreating"
            :aria-invalid="!!error"
            :aria-describedby="error ? 'create-error' : undefined"
            @keydown.enter="emit('submit')"
          />
          <p v-if="error" id="create-error" role="alert" class="text-status-error text-xs">
            {{ error }}
          </p>
          <p v-else-if="password" class="text-xs text-muted-foreground">
            {{ passwordRequirementsText() }}
          </p>
        </div>
        <div class="space-y-2">
          <Label for="create-confirm-password">{{ t("team.confirmPassword") }}</Label>
          <Input
            id="create-confirm-password"
            v-model="confirmPassword"
            type="password"
            :disabled="isCreating"
            @keydown.enter="emit('submit')"
          />
        </div>
        <div class="space-y-2">
          <Label for="create-role">{{ t("team.role") }}</Label>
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
      </div>
      <SheetFooter>
        <Button variant="outline" :disabled="isCreating" @click="open = false">
          {{ t("common.cancel") }}
        </Button>
        <Button :disabled="isCreating" @click="emit('submit')">
          <Loader2 v-if="isCreating" class="h-4 w-4 animate-spin" />
          {{ t("team.addMember") }}
        </Button>
      </SheetFooter>
    </SheetContent>
  </Sheet>
</template>
