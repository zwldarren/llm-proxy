<script setup lang="ts">
import { Gauge, Loader2 } from "@lucide/vue";
import { useI18n } from "vue-i18n";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Sheet, SheetContent, SheetFooter, SheetHeader } from "@/components/ui/sheet";
import type { TeamMember } from "@/services/api/team";

const open = defineModel<boolean>("open", { required: true });
const rateLimitRpm = defineModel<number | string | null>("rateLimitRpm", { required: true });

defineProps<{
  member: TeamMember | null;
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
      <SheetHeader :icon="Gauge" :title="t('team.manageRateLimit')">
        <template #description>
          {{ t("team.manageRateLimitDescription") }} —
          <span class="font-medium">{{ member?.username }}</span>
        </template>
      </SheetHeader>
      <div class="flex-1 overflow-y-auto px-4 sm:px-6 py-4 space-y-4">
        <div class="space-y-2">
          <Label for="member-rate-limit">{{ t("team.rateLimit") }}</Label>
          <Input
            id="member-rate-limit"
            v-model.number="rateLimitRpm"
            type="number"
            min="1"
            step="1"
            :placeholder="t('team.rateLimitPlaceholder')"
            :disabled="isSaving"
          />
          <p class="text-xs text-muted-foreground">{{ t("team.rateLimitHelp") }}</p>
          <p class="text-xs text-muted-foreground">{{ t("team.rateLimitEmptyHint") }}</p>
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
