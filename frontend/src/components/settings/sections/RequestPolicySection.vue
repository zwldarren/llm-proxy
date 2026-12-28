<script setup lang="ts">
import { useI18n } from "vue-i18n";
import { SettingsItem, SettingsSection } from "@/components/settings";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import type { AutoSaveState } from "@/composables/useSettingAutoSave";
import { useAutoSaveRefs } from "@/composables/useAutoSaveRefs";
import type { RequestPolicyConfig } from "@/types/schemas";

const props = defineProps<{
  autoSave: AutoSaveState<RequestPolicyConfig>;
}>();

const { state, pending } = useAutoSaveRefs(props.autoSave);

const { t } = useI18n();
</script>

<template>
  <SettingsSection :title="t('requestPolicy.title')" :description="t('requestPolicy.description')">
    <SettingsItem
      :title="t('requestPolicy.unknownFieldsPolicy')"
      :description="t(`requestPolicy.unknownFieldsPolicySummary.${state.unknown_fields_policy}`)"
      :loading="pending"
    >
      <template #details>
        <details>
          <summary class="cursor-pointer text-xs text-primary-ink">
            {{ t("requestPolicy.compare") }}
          </summary>
          <p class="mt-1">{{ t("requestPolicy.unknownFieldsPolicyDescription") }}</p>
        </details>
      </template>
      <template #action>
        <Select v-model="state.unknown_fields_policy">
          <SelectTrigger class="w-44" :aria-label="t('requestPolicy.unknownFieldsPolicy')">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="default">
              {{ t("requestPolicy.unknownFieldsPolicyDefault") }}
            </SelectItem>
            <SelectItem value="passthrough">
              {{ t("requestPolicy.unknownFieldsPolicyPassthrough") }}
            </SelectItem>
            <SelectItem value="ignore">
              {{ t("requestPolicy.unknownFieldsPolicyIgnore") }}
            </SelectItem>
            <SelectItem value="error">
              {{ t("requestPolicy.unknownFieldsPolicyError") }}
            </SelectItem>
          </SelectContent>
        </Select>
      </template>
    </SettingsItem>

    <SettingsItem
      :title="t('requestPolicy.unsupportedBlockPolicy')"
      :description="
        t(`requestPolicy.unsupportedBlockPolicySummary.${state.unsupported_block_policy}`)
      "
      :loading="pending"
    >
      <template #details>
        <details>
          <summary class="cursor-pointer text-xs text-primary-ink">
            {{ t("requestPolicy.compare") }}
          </summary>
          <p class="mt-1">{{ t("requestPolicy.unsupportedBlockPolicyDescription") }}</p>
        </details>
      </template>
      <template #action>
        <Select v-model="state.unsupported_block_policy">
          <SelectTrigger class="w-44" :aria-label="t('requestPolicy.unsupportedBlockPolicy')">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="default">
              {{ t("requestPolicy.unsupportedBlockPolicyDefault") }}
            </SelectItem>
            <SelectItem value="drop">
              {{ t("requestPolicy.unsupportedBlockPolicyDrop") }}
            </SelectItem>
            <SelectItem value="degrade">
              {{ t("requestPolicy.unsupportedBlockPolicyDegrade") }}
            </SelectItem>
            <SelectItem value="error">
              {{ t("requestPolicy.unsupportedBlockPolicyError") }}
            </SelectItem>
          </SelectContent>
        </Select>
      </template>
    </SettingsItem>
  </SettingsSection>
</template>
