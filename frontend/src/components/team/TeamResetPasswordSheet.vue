<script setup lang="ts">
import { KeyRound, Loader2 } from "@lucide/vue";
import { useI18n } from "vue-i18n";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Sheet, SheetContent, SheetFooter, SheetHeader } from "@/components/ui/sheet";
import type { TeamMember } from "@/services/api/team";
import { passwordRequirementsText } from "@/utils/password";

const open = defineModel<boolean>("open", { required: true });
const password = defineModel<string>("password", { required: true });
const confirmPassword = defineModel<string>("confirmPassword", { required: true });

defineProps<{
  member: TeamMember | null;
  error: string | null;
  isSaving: boolean;
}>();

const emit = defineEmits<{
  save: [];
}>();

const { t } = useI18n();
</script>

<template>
  <Sheet v-model:open="open">
    <SheetContent side="right" size="sm">
      <SheetHeader :icon="KeyRound" :title="t('team.resetPassword')">
        <template #description>
          {{ t("team.resetPassword") }} —
          <span class="font-medium">{{ member?.username }}</span>
        </template>
      </SheetHeader>
      <div class="flex-1 overflow-y-auto px-4 sm:px-6 py-4 space-y-4">
        <div class="space-y-2">
          <Label for="reset-password"
            >{{ t("team.newPassword") }} <span class="text-status-error">*</span></Label
          >
          <Input
            id="reset-password"
            v-model="password"
            type="password"
            :disabled="isSaving"
            :aria-invalid="!!error"
            :aria-describedby="error ? 'reset-error' : undefined"
            @keydown.enter="emit('save')"
          />
          <p v-if="error" id="reset-error" role="alert" class="text-status-error text-xs">
            {{ error }}
          </p>
          <p v-else-if="password" class="text-xs text-muted-foreground">
            {{ passwordRequirementsText() }}
          </p>
        </div>
        <div class="space-y-2">
          <Label for="reset-confirm-password"
            >{{ t("team.confirmPassword") }} <span class="text-status-error">*</span></Label
          >
          <Input
            id="reset-confirm-password"
            v-model="confirmPassword"
            type="password"
            :disabled="isSaving"
            @keydown.enter="emit('save')"
          />
        </div>
      </div>
      <SheetFooter>
        <Button variant="outline" :disabled="isSaving" @click="open = false">
          {{ t("common.cancel") }}
        </Button>
        <Button :disabled="isSaving" @click="emit('save')">
          <Loader2 v-if="isSaving" class="h-4 w-4 animate-spin" />
          {{ t("team.resetPassword") }}
        </Button>
      </SheetFooter>
    </SheetContent>
  </Sheet>
</template>
