<script setup lang="ts">
import { Loader2, Mail } from "@lucide/vue";
import { useI18n } from "vue-i18n";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Sheet, SheetContent, SheetFooter, SheetHeader } from "@/components/ui/sheet";
import type { TeamMember } from "@/services/api/team";

const open = defineModel<boolean>("open", { required: true });
const email = defineModel<string>("email", { required: true });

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
      <SheetHeader :icon="Mail" :title="t('team.setEmail')">
        <template #description>
          {{ t("team.setEmailDescription") }} —
          <span class="font-medium">{{ member?.username }}</span>
        </template>
      </SheetHeader>
      <div class="flex-1 overflow-y-auto px-4 sm:px-6 py-4 space-y-4">
        <div class="space-y-2">
          <Label for="member-email"
            >{{ t("accountSecurity.email") }} <span class="text-status-error">*</span></Label
          >
          <Input
            id="member-email"
            v-model="email"
            type="email"
            :disabled="isSaving"
            :aria-invalid="!!error"
            :aria-describedby="error ? 'member-email-error' : 'member-email-help'"
            @keydown.enter="emit('save')"
          />
          <p v-if="error" id="member-email-error" role="alert" class="text-status-error text-xs">
            {{ error }}
          </p>
          <p v-else id="member-email-help" class="text-xs text-muted-foreground">
            {{ t("team.setEmailHelp") }}
          </p>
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
