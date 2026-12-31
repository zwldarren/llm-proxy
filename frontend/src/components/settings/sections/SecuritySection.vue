<script setup lang="ts">
import { computed } from "vue";
import { useI18n } from "vue-i18n";
import { SettingsItem, SettingsSection } from "@/components/settings";
import NumberStepper from "@/components/settings/NumberStepper.vue";
import { Switch } from "@/components/ui/switch";
import { TagsInputSimple } from "@/components/ui/tags-input";
import { Alert, AlertDescription } from "@/components/ui/alert";
import type { AutoSaveState } from "@/composables/useSettingAutoSave";
import { useAutoSaveRefs } from "@/composables/useAutoSaveRefs";
import type { SecurityConfig } from "@/types/schemas";
import { BYTES_PER_MB, DEFAULT_SECURITY } from "@/constants/defaults";

const props = defineProps<{
  autoSave: AutoSaveState<SecurityConfig>;
}>();

const { state, pending } = useAutoSaveRefs(props.autoSave);

const { t } = useI18n();

const hstsHumanLabel = computed(() => {
  const seconds = Number(state.value.hsts_max_age);
  if (!Number.isFinite(seconds) || seconds < 0) return "";
  const units = [
    { size: 86400, key: "security.hstsDayCount" },
    { size: 3600, key: "security.hstsHourCount" },
    { size: 60, key: "security.hstsMinuteCount" },
  ];
  const unit = units.find((candidate) => seconds >= candidate.size);
  if (!unit) {
    return t("security.hstsSecondsCount", { count: seconds });
  }
  const count = Math.round((seconds / unit.size) * 10) / 10;
  return t(unit.key, { count });
});

const hstsHumanEquivalent = computed(() =>
  t("security.hstsHumanEquivalent", {
    seconds: state.value.hsts_max_age,
    duration: hstsHumanLabel.value,
  })
);

function validateAllowedHost(raw: string): boolean | string {
  const host = raw.trim().toLowerCase().replace(/\.+$/, "");
  if (!host) return false;
  if (host.includes("://") || host.includes("/") || /\s/.test(host)) {
    return t("security.invalidAllowedHost");
  }
  if (host.includes(":") && !/^[0-9a-f:]+$/.test(host)) {
    return t("security.invalidAllowedHost");
  }
  return true;
}

const allowedHostsModel = computed({
  get: () => state.value.allowed_hosts ?? [],
  set: (value: string[]) => {
    state.value.allowed_hosts = value;
  },
});
</script>

<template>
  <SettingsSection :title="t('security.title')" :description="t('security.description')">
    <SettingsItem
      :title="t('security.modelsEndpointAuthRequired')"
      :description="t('security.modelsEndpointAuthRequiredDescription')"
      :loading="pending"
    >
      <template #action>
        <Switch
          v-model="state.models_endpoint_auth_required"
          :aria-label="t('security.modelsEndpointAuthRequired')"
        />
      </template>
    </SettingsItem>

    <SettingsItem
      :title="t('security.loginLockoutEnabled')"
      :description="t('security.loginLockoutEnabledDescription')"
      :loading="pending"
    >
      <template #action>
        <Switch
          v-model="state.login_lockout_enabled"
          :aria-label="t('security.loginLockoutEnabled')"
        />
      </template>
    </SettingsItem>

    <SettingsItem
      v-if="state.login_lockout_enabled"
      :title="t('security.maxFailedLoginAttempts')"
      :description="t('security.maxFailedLoginAttemptsDescription')"
      :loading="pending"
    >
      <template #action>
        <NumberStepper
          :model-value="state.max_failed_login_attempts"
          :min="1"
          :aria-label="t('security.maxFailedLoginAttempts')"
          @update:model-value="
            state.max_failed_login_attempts = $event ?? DEFAULT_SECURITY.max_failed_login_attempts
          "
        />
      </template>
    </SettingsItem>

    <SettingsItem
      v-if="state.login_lockout_enabled"
      :title="t('security.lockoutDurationSeconds')"
      :description="t('security.lockoutDurationSecondsDescription')"
      :loading="pending"
    >
      <template #action>
        <NumberStepper
          :model-value="state.lockout_duration_seconds"
          :min="1"
          :suffix="t('security.seconds')"
          :aria-label="t('security.lockoutDurationSeconds')"
          @update:model-value="
            state.lockout_duration_seconds = $event ?? DEFAULT_SECURITY.lockout_duration_seconds
          "
        />
      </template>
    </SettingsItem>

    <SettingsItem
      :title="t('security.apiKeyLockoutEnabled')"
      :description="t('security.apiKeyLockoutEnabledDescription')"
      :loading="pending"
    >
      <template #action>
        <Switch
          v-model="state.api_key_lockout_enabled"
          :aria-label="t('security.apiKeyLockoutEnabled')"
        />
      </template>
    </SettingsItem>

    <SettingsItem
      v-if="state.api_key_lockout_enabled"
      :title="t('security.maxFailedApiKeyAttempts')"
      :description="t('security.maxFailedApiKeyAttemptsDescription')"
      :loading="pending"
    >
      <template #action>
        <NumberStepper
          :model-value="state.max_failed_api_key_attempts"
          :min="1"
          :aria-label="t('security.maxFailedApiKeyAttempts')"
          @update:model-value="
            state.max_failed_api_key_attempts =
              $event ?? DEFAULT_SECURITY.max_failed_api_key_attempts
          "
        />
      </template>
    </SettingsItem>

    <SettingsItem
      v-if="state.api_key_lockout_enabled"
      :title="t('security.apiKeyLockoutDurationSeconds')"
      :description="t('security.apiKeyLockoutDurationSecondsDescription')"
      :loading="pending"
    >
      <template #action>
        <NumberStepper
          :model-value="state.api_key_lockout_duration_seconds"
          :min="1"
          :suffix="t('security.seconds')"
          :aria-label="t('security.apiKeyLockoutDurationSeconds')"
          @update:model-value="
            state.api_key_lockout_duration_seconds =
              $event ?? DEFAULT_SECURITY.api_key_lockout_duration_seconds
          "
        />
      </template>
    </SettingsItem>

    <SettingsItem
      :title="t('security.authFailureDelayMs')"
      :description="t('security.authFailureDelayMsDescription')"
      :loading="pending"
    >
      <template #action>
        <NumberStepper
          :model-value="state.auth_failure_delay_ms"
          :min="0"
          :step="50"
          :suffix="t('security.ms')"
          :aria-label="t('security.authFailureDelayMs')"
          @update:model-value="
            state.auth_failure_delay_ms = $event ?? DEFAULT_SECURITY.auth_failure_delay_ms
          "
        />
      </template>
    </SettingsItem>

    <SettingsItem
      :title="t('security.redisRateLimitFailClosed')"
      :description="t('security.redisRateLimitFailClosedDescription')"
      :loading="pending"
    >
      <template #action>
        <Switch
          v-model="state.redis_rate_limit_fail_closed"
          :aria-label="t('security.redisRateLimitFailClosed')"
        />
      </template>
    </SettingsItem>

    <SettingsItem
      :title="t('security.hstsEnabled')"
      :description="t('security.hstsEnabledDescription')"
      :loading="pending"
    >
      <template #action>
        <Switch v-model="state.hsts_enabled" :aria-label="t('security.hstsEnabled')" />
      </template>
    </SettingsItem>

    <SettingsItem
      v-if="state.hsts_enabled"
      :title="t('security.hstsMaxAge')"
      :description="t('security.hstsMaxAgeDescription')"
      :loading="pending"
    >
      <template #action>
        <div class="flex flex-col gap-1">
          <NumberStepper
            class="min-w-48"
            :model-value="state.hsts_max_age"
            :min="0"
            :step="86400"
            :suffix="t('security.seconds')"
            :aria-label="t('security.hstsMaxAge')"
            @update:model-value="state.hsts_max_age = $event ?? DEFAULT_SECURITY.hsts_max_age"
          />
          <p class="text-data text-xs text-muted-foreground">{{ hstsHumanEquivalent }}</p>
        </div>
      </template>
    </SettingsItem>

    <SettingsItem
      :title="t('security.maxRequestBodySize')"
      :description="t('security.maxRequestBodySizeDescription')"
      :loading="pending"
    >
      <template #action>
        <NumberStepper
          :model-value="Math.round((state.max_request_body_size_bytes / BYTES_PER_MB) * 10) / 10"
          :min="0"
          :step="1"
          :suffix="t('security.megabytes')"
          :aria-label="t('security.maxRequestBodySize')"
          @update:model-value="
            state.max_request_body_size_bytes =
              ($event ?? DEFAULT_SECURITY.max_request_body_size_bytes / BYTES_PER_MB) * BYTES_PER_MB
          "
        />
      </template>
    </SettingsItem>

    <SettingsItem
      :title="t('security.allowedHosts')"
      :description="t('security.allowedHostsDescription')"
      :loading="pending"
    >
      <template #action>
        <TagsInputSimple
          v-model="allowedHostsModel"
          :placeholder="t('security.allowedHostsPlaceholder')"
          :aria-label="t('security.allowedHosts')"
          :validate="validateAllowedHost"
          class="max-w-md w-full max-h-40 content-start overflow-y-auto"
        />
      </template>
    </SettingsItem>

    <section
      aria-labelledby="security-danger-zone-heading"
      class="mt-6 rounded-lg border border-destructive-ink/35 px-4 pb-2"
    >
      <h3 id="security-danger-zone-heading" class="pt-4 text-sm font-semibold text-destructive-ink">
        {{ t("security.dangerZone") }}
      </h3>
      <Alert v-if="state.rate_limit_disabled" variant="destructive" class="mt-3">
        <AlertDescription>
          {{ t("security.rateLimitDisabledWarning") }}
        </AlertDescription>
      </Alert>
      <SettingsItem
        :title="t('security.rateLimitDisabled')"
        :description="t('security.rateLimitDisabledDescription')"
        :loading="pending"
      >
        <template #action>
          <Switch
            v-model="state.rate_limit_disabled"
            :aria-label="t('security.rateLimitDisabled')"
          />
        </template>
      </SettingsItem>
    </section>
  </SettingsSection>
</template>
