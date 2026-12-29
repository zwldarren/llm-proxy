<script setup lang="ts">
import { AlertCircle, RotateCcw } from "@lucide/vue";
import { computed } from "vue";
import { useI18n } from "vue-i18n";
import { SettingsItem, SettingsSection } from "@/components/settings";
import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";
import { TagsInputSimple } from "@/components/ui/tags-input";
import type { AutoSaveState } from "@/composables/useSettingAutoSave";
import { useAutoSaveRefs } from "@/composables/useAutoSaveRefs";
import type { McpSecurityPolicyConfig } from "@/types/schemas";

const props = defineProps<{
  autoSave: AutoSaveState<McpSecurityPolicyConfig>;
}>();

const emit = defineEmits<{
  (e: "resetDefaults"): void;
}>();

const { t } = useI18n();

const { state, pending } = useAutoSaveRefs(props.autoSave);

function validateCidr(value: string): boolean | string {
  const ipv4Cidr =
    /^(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\/(?:3[0-2]|[1-2]?\d)$/;
  if (ipv4Cidr.test(value)) {
    return true;
  }
  const ipv6Cidr = /^(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\/(?:12[0-8]|1[01]\d|[1-9]?\d)$/;
  if (ipv6Cidr.test(value)) {
    return true;
  }
  if (
    value.includes(":") &&
    value.includes("/") &&
    /^[0-9a-fA-F:]*::?[0-9a-fA-F:]*\/(?:12[0-8]|1[01]\d|[1-9]?\d)$/.test(value)
  ) {
    return true;
  }
  return t("mcpSecurity.invalidCidr");
}

const commandOverlap = computed(() => {
  const allowed = new Set(state.value.allowed_commands.map((c) => c.toLowerCase()));
  return state.value.blocked_commands.map((c) => c.toLowerCase()).filter((c) => allowed.has(c));
});

const envKeyOverlap = computed(() => {
  const allowed = new Set(state.value.allowed_env_keys.map((k) => k.toUpperCase()));
  return state.value.blocked_env_keys.map((k) => k.toUpperCase()).filter((k) => allowed.has(k));
});

const tagListClass = "max-w-md w-full max-h-40 content-start overflow-y-auto";
</script>

<template>
  <SettingsSection :title="t('mcpSecurity.title')" :description="t('mcpSecurity.description')">
    <template #actions>
      <Button
        variant="ghost"
        size="sm"
        class="h-7 gap-1.5 text-xs text-muted-foreground hover:text-foreground"
        @click="emit('resetDefaults')"
      >
        <RotateCcw class="size-3.5" />
        {{ t("mcpSecurity.resetDefaults") }}
      </Button>
    </template>

    <SettingsItem
      :title="t('mcpSecurity.requireKeyMcpPermissions')"
      :description="t('mcpSecurity.requireKeyMcpPermissionsDescription')"
      :loading="pending"
    >
      <template #action>
        <Switch
          v-model="state.require_key_mcp_permissions"
          :aria-label="t('mcpSecurity.requireKeyMcpPermissions')"
        />
      </template>
    </SettingsItem>

    <section aria-labelledby="mcp-stdio-heading" class="divide-y divide-border/45">
      <h3 id="mcp-stdio-heading" class="pb-2.5 pt-5 text-sm font-semibold text-primary-ink">
        {{ t("mcpSecurity.stdioGroup") }}
      </h3>

      <SettingsItem
        :title="t('mcpSecurity.allowedCommands')"
        :description="t('mcpSecurity.allowedCommandsDescription')"
        :loading="pending"
      >
        <template #action>
          <TagsInputSimple
            v-model="state.allowed_commands"
            :placeholder="t('mcpSecurity.itemPlaceholder')"
            :aria-label="t('mcpSecurity.allowedCommands')"
            :class="tagListClass"
          />
        </template>
      </SettingsItem>

      <SettingsItem
        :title="t('mcpSecurity.blockedCommands')"
        :description="t('mcpSecurity.blockedCommandsDescription')"
        :loading="pending"
      >
        <template #action>
          <TagsInputSimple
            v-model="state.blocked_commands"
            :placeholder="t('mcpSecurity.itemPlaceholder')"
            :aria-label="t('mcpSecurity.blockedCommands')"
            :class="tagListClass"
          />
          <p
            v-if="commandOverlap.length > 0"
            class="mt-1.5 flex items-center gap-1 text-xs text-action-amber"
          >
            <AlertCircle class="size-3.5" />
            {{ t("mcpSecurity.overlapWarning", { items: commandOverlap.join(", ") }) }}
          </p>
        </template>
      </SettingsItem>
    </section>

    <section aria-labelledby="mcp-env-heading" class="divide-y divide-border/45">
      <h3 id="mcp-env-heading" class="pb-2.5 pt-5 text-sm font-semibold text-primary-ink">
        {{ t("mcpSecurity.envGroup") }}
      </h3>

      <SettingsItem
        :title="t('mcpSecurity.allowedEnvKeys')"
        :description="t('mcpSecurity.allowedEnvKeysDescription')"
        :loading="pending"
      >
        <template #action>
          <TagsInputSimple
            v-model="state.allowed_env_keys"
            :placeholder="t('mcpSecurity.itemPlaceholder')"
            :aria-label="t('mcpSecurity.allowedEnvKeys')"
            :class="tagListClass"
          />
        </template>
      </SettingsItem>

      <SettingsItem
        :title="t('mcpSecurity.blockedEnvKeys')"
        :description="t('mcpSecurity.blockedEnvKeysDescription')"
        :loading="pending"
      >
        <template #action>
          <TagsInputSimple
            v-model="state.blocked_env_keys"
            :placeholder="t('mcpSecurity.itemPlaceholder')"
            :aria-label="t('mcpSecurity.blockedEnvKeys')"
            :class="tagListClass"
          />
          <p
            v-if="envKeyOverlap.length > 0"
            class="mt-1.5 flex items-center gap-1 text-xs text-action-amber"
          >
            <AlertCircle class="size-3.5" />
            {{ t("mcpSecurity.overlapWarning", { items: envKeyOverlap.join(", ") }) }}
          </p>
        </template>
      </SettingsItem>
    </section>

    <section aria-labelledby="mcp-url-heading" class="divide-y divide-border/45">
      <h3 id="mcp-url-heading" class="pb-2.5 pt-5 text-sm font-semibold text-primary-ink">
        {{ t("mcpSecurity.remoteUrlGroup") }}
      </h3>

      <SettingsItem
        :title="t('mcpSecurity.blockedUrlHosts')"
        :description="t('mcpSecurity.blockedUrlHostsDescription')"
        :loading="pending"
      >
        <template #action>
          <TagsInputSimple
            v-model="state.blocked_url_hosts"
            :placeholder="t('mcpSecurity.itemPlaceholder')"
            :aria-label="t('mcpSecurity.blockedUrlHosts')"
            :class="tagListClass"
          />
        </template>
      </SettingsItem>

      <SettingsItem
        :title="t('mcpSecurity.blockedUrlIps')"
        :description="t('mcpSecurity.blockedUrlIpsDescription')"
        :loading="pending"
      >
        <template #action>
          <TagsInputSimple
            v-model="state.blocked_url_ips"
            :placeholder="t('mcpSecurity.itemPlaceholder')"
            :aria-label="t('mcpSecurity.blockedUrlIps')"
            :validate="validateCidr"
            :class="tagListClass"
          />
        </template>
      </SettingsItem>
    </section>
  </SettingsSection>
</template>
