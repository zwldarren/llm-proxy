<script setup lang="ts">
import { ref, watch } from "vue";
import { useI18n } from "vue-i18n";
import { SettingsItem, SettingsSection } from "@/components/settings";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import type { AutoSaveState } from "@/composables/useSettingAutoSave";
import { useAutoSaveRefs } from "@/composables/useAutoSaveRefs";
import type { RateLimitsConfig } from "@/types/schemas";

const props = defineProps<{
  autoSave: AutoSaveState<RateLimitsConfig>;
}>();

const { state, pending } = useAutoSaveRefs(props.autoSave);

const { t } = useI18n();

const BUCKETS = [
  "auth.login",
  "auth.setup",
  "auth.setup_status",
  "auth.capabilities",
  "auth.mfa",
  "auth.step_up",
  "auth.passkey",
  "auth.oauth",
  "auth.invite_accept",
  "auth.invite_status",
  "auth.email_verify",
  "auth.password_reset",
  "auth.password_reset_confirm",
  "account.sensitive",
  "config.test_email",
] as const;

type Bucket = (typeof BUCKETS)[number];

const GROUPS: { id: string; label: string; buckets: readonly Bucket[] }[] = [
  {
    id: "rate-limits-sign-in",
    label: "rateLimits.signInGroup",
    buckets: BUCKETS.slice(0, 13),
  },
  { id: "rate-limits-account", label: "rateLimits.accountGroup", buckets: ["account.sensitive"] },
  { id: "rate-limits-console", label: "rateLimits.consoleGroup", buckets: ["config.test_email"] },
];

// Mirrors the backend's DEFAULT_RATE_LIMITS; constants/defaults.ts only seeds the first three.
const RATE_LIMIT_DEFAULTS: Record<Bucket, string> = {
  "auth.login": "5/minute",
  "auth.setup": "5/minute",
  "auth.setup_status": "10/minute",
  "auth.capabilities": "20/minute",
  "auth.mfa": "10/minute",
  "auth.step_up": "10/minute",
  "auth.passkey": "20/minute",
  "auth.oauth": "20/minute",
  "auth.invite_accept": "10/minute",
  "auth.invite_status": "20/minute",
  "auth.email_verify": "20/minute",
  "auth.password_reset": "5/minute",
  "auth.password_reset_confirm": "10/minute",
  "account.sensitive": "10/minute",
  "config.test_email": "5/minute",
};

const bucketLabels: Record<Bucket, { title: string; description: string }> = {
  "auth.login": {
    title: "rateLimits.login",
    description: "rateLimits.loginDescription",
  },
  "auth.setup": {
    title: "rateLimits.setup",
    description: "rateLimits.setupDescription",
  },
  "auth.setup_status": {
    title: "rateLimits.setupStatus",
    description: "rateLimits.setupStatusDescription",
  },
  "auth.capabilities": {
    title: "rateLimits.capabilities",
    description: "rateLimits.capabilitiesDescription",
  },
  "auth.mfa": {
    title: "rateLimits.mfa",
    description: "rateLimits.mfaDescription",
  },
  "auth.step_up": {
    title: "rateLimits.stepUp",
    description: "rateLimits.stepUpDescription",
  },
  "auth.passkey": {
    title: "rateLimits.passkey",
    description: "rateLimits.passkeyDescription",
  },
  "auth.oauth": {
    title: "rateLimits.oauth",
    description: "rateLimits.oauthDescription",
  },
  "auth.invite_accept": {
    title: "rateLimits.inviteAccept",
    description: "rateLimits.inviteAcceptDescription",
  },
  "auth.invite_status": {
    title: "rateLimits.inviteStatus",
    description: "rateLimits.inviteStatusDescription",
  },
  "auth.email_verify": {
    title: "rateLimits.emailVerify",
    description: "rateLimits.emailVerifyDescription",
  },
  "auth.password_reset": {
    title: "rateLimits.passwordReset",
    description: "rateLimits.passwordResetDescription",
  },
  "auth.password_reset_confirm": {
    title: "rateLimits.passwordResetConfirm",
    description: "rateLimits.passwordResetConfirmDescription",
  },
  "account.sensitive": {
    title: "rateLimits.accountSensitive",
    description: "rateLimits.accountSensitiveDescription",
  },
  "config.test_email": {
    title: "rateLimits.testEmail",
    description: "rateLimits.testEmailDescription",
  },
};

// The backend rejects zero (it would make every request fail), so the UI must
// accept exactly what the API accepts: a positive count and a valid period.
const LIMIT_PATTERN = /^[1-9]\d*\/(second|minute|hour|day|\d+second|\d+minute|\d+hour)$/;

// Local drafts let the user type freely while only valid values are committed
// to state (and thus persisted). Invalid values stay visible in the input.
const drafts = ref<Partial<Record<Bucket, string>>>({});
const touched = ref<Partial<Record<Bucket, boolean>>>({});

watch(
  () => state.value.limits,
  (limits) => {
    drafts.value = { ...limits };
    touched.value = {};
  },
  { immediate: true }
);

function onLimitInput(bucket: Bucket, value: string | number | null) {
  const v = String(value ?? "").trim();
  drafts.value[bucket] = v;
  if (LIMIT_PATTERN.test(v)) {
    state.value.limits[bucket] = v;
  }
}

function onLimitBlur(bucket: Bucket) {
  touched.value[bucket] = true;
}

function isInvalid(bucket: Bucket): boolean {
  const value = (drafts.value[bucket] ?? "").trim();
  // An empty field is only an error once the operator leaves it or submits.
  if (!value) return touched.value[bucket] === true;
  return !LIMIT_PATTERN.test(value);
}

function errorId(bucket: Bucket): string {
  return `rate-limit-${bucket.replace(/\./g, "-")}-error`;
}

function resetDefault(bucket: Bucket) {
  const value = RATE_LIMIT_DEFAULTS[bucket];
  drafts.value[bucket] = value;
  touched.value[bucket] = true;
  state.value.limits[bucket] = value;
}
</script>

<template>
  <SettingsSection :title="t('rateLimits.title')" :description="t('rateLimits.description')">
    <p
      id="rate-limits-format-note"
      class="max-w-[70ch] py-3 text-xs leading-relaxed text-muted-foreground"
    >
      {{ t("rateLimits.formatNote") }}
    </p>

    <section
      v-for="group in GROUPS"
      :key="group.id"
      :aria-labelledby="`${group.id}-heading`"
      class="divide-y divide-border/45"
    >
      <h3 :id="`${group.id}-heading`" class="pb-2.5 pt-5 text-sm font-semibold text-primary-ink">
        {{ t(group.label) }}
      </h3>

      <SettingsItem
        v-for="bucket in group.buckets"
        :key="bucket"
        :title="t(bucketLabels[bucket].title)"
        :description="t(bucketLabels[bucket].description)"
        :loading="pending"
        :error="isInvalid(bucket) ? t('rateLimits.invalidFormat') : undefined"
        :error-id="errorId(bucket)"
        error-live
      >
        <template #action>
          <Input
            :model-value="drafts[bucket] ?? state.limits[bucket] ?? ''"
            :aria-label="t(bucketLabels[bucket].title)"
            :placeholder="t('rateLimits.placeholder')"
            :aria-invalid="isInvalid(bucket) || undefined"
            :aria-describedby="
              isInvalid(bucket)
                ? `rate-limits-format-note ${errorId(bucket)}`
                : 'rate-limits-format-note'
            "
            class="w-32 bg-background font-mono text-sm"
            @update:model-value="onLimitInput(bucket, $event)"
            @blur="onLimitBlur(bucket)"
          />
          <Button
            type="button"
            variant="ghost"
            size="sm"
            class="h-8 px-2 text-xs text-muted-foreground hover:text-foreground"
            :aria-label="`${t('rateLimits.resetDefault')}: ${t(bucketLabels[bucket].title)}`"
            @click="resetDefault(bucket)"
          >
            {{ t("rateLimits.resetDefault") }}
          </Button>
        </template>
      </SettingsItem>
    </section>
  </SettingsSection>
</template>
