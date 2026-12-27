<script setup lang="ts">
import { Boxes, Loader2 } from "@lucide/vue";
import { useI18n } from "vue-i18n";
import AccessScopePicker, { type AccessScopeItem } from "@/components/common/AccessScopePicker.vue";
import { Button } from "@/components/ui/button";
import { Sheet, SheetContent, SheetFooter, SheetHeader } from "@/components/ui/sheet";
import type { TeamMember } from "@/services/api/team";

const open = defineModel<boolean>("open", { required: true });
const models = defineModel<string[] | null>("models", { required: true });

defineProps<{
  member: TeamMember | null;
  availableModels: AccessScopeItem[];
  isSaving: boolean;
}>();

const emit = defineEmits<{
  save: [];
}>();

const { t } = useI18n();
</script>

<template>
  <Sheet v-model:open="open">
    <SheetContent side="right" size="md">
      <SheetHeader :icon="Boxes" :title="t('team.manageModels')">
        <template #description>
          {{ t("team.manageModelsDescription") }} —
          <span class="font-medium">{{ member?.username }}</span>
        </template>
      </SheetHeader>
      <div class="flex-1 overflow-y-auto px-4 sm:px-6 py-4 space-y-4">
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
          mono
        />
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
