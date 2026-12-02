<script setup lang="ts">
import { Search } from "@lucide/vue";
import { watch } from "vue";
import { useI18n } from "vue-i18n";
import { SettingsItem, SettingsSection } from "@/components/settings";
import CollapsiblePanel from "@/components/common/CollapsiblePanel.vue";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { NumberInput } from "@/components/ui/number-input";
import type { AutoSaveState } from "@/composables/useSettingAutoSave";
import { useAutoSaveRefs } from "@/composables/useAutoSaveRefs";
import type { WebSearchConfig } from "@/types/schemas";

const props = defineProps<{
  autoSave: AutoSaveState<WebSearchConfig>;
}>();

const { t } = useI18n();

const { state, pending, error } = useAutoSaveRefs(props.autoSave);

const OLLAMA_DEFAULT_BASE_URL = "https://ollama.com";

/**
 * A blank base URL is stored verbatim and used to build the request URL, which
 * then becomes a relative "/api/web_search" and fails before any network call.
 * Restore the default when the field is left empty (the backend enforces the
 * same rule on load, so an old blank value heals itself too).
 */
function restoreDefaultBaseUrl() {
  const ollama = state.value.ollama;
  if (ollama && !(ollama.base_url ?? "").trim()) {
    ollama.base_url = OLLAMA_DEFAULT_BASE_URL;
  }
}

// Lazily create the per-provider config object the first time a provider is
// selected, so the form below has a defined object to bind against.
watch(
  () => state.value.provider,
  (provider) => {
    if (provider === "searxng" && !state.value.searxng) {
      state.value.searxng = {
        url: "",
        timeout: 30,
        max_results: 10,
      };
    }
    if (provider === "ollama" && !state.value.ollama) {
      state.value.ollama = {
        api_key: "",
        base_url: OLLAMA_DEFAULT_BASE_URL,
        timeout: 30,
        max_results: 10,
      };
    }
  }
);
</script>

<template>
  <SettingsSection
    :error="error"
    :title="t('settings.webSearch')"
    :icon="Search"
    :description="t('settings.webSearchDescription')"
  >
    <SettingsItem
      :title="t('settings.enableWebSearch')"
      :description="t('settings.enableWebSearchDescription')"
      :loading="pending"
    >
      <template #action>
        <Switch v-model="state.enabled" :aria-label="t('settings.enableWebSearch')" />
      </template>
    </SettingsItem>

    <CollapsiblePanel :open="state.enabled" bordered>
      <SettingsItem :title="t('settings.searchProvider')">
        <template #action>
          <Select
            :model-value="state.provider"
            @update:model-value="
              (v) => {
                if (v === 'searxng' || v === 'ollama') state.provider = v;
              }
            "
          >
            <SelectTrigger class="w-[180px] h-9" :aria-label="t('settings.searchProvider')">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="searxng">{{ t("settings.searxng.name") }}</SelectItem>
              <SelectItem value="ollama">{{ t("settings.ollama.name") }}</SelectItem>
            </SelectContent>
          </Select>
        </template>
      </SettingsItem>

      <div
        v-if="state.provider === 'searxng' && state.searxng"
        class="border-t border-border/40 bg-muted/20 p-5 space-y-4"
      >
        <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
          <!-- URL -->
          <div class="md:col-span-2 space-y-1.5">
            <Label
              for="websearch-searxng-url"
              class="text-xs font-semibold text-muted-foreground"
              >{{ t("settings.searxng.url") }}</Label
            >
            <Input
              id="websearch-searxng-url"
              v-model="state.searxng.url"
              :placeholder="t('settings.searxng.urlPlaceholder')"
              class="font-mono text-sm w-full bg-background"
            />
          </div>

          <!-- API Key -->
          <div class="md:col-span-2 space-y-1.5">
            <Label
              for="websearch-searxng-api-key"
              class="text-xs font-semibold text-muted-foreground"
              >{{ t("settings.searxng.apiKey") }}</Label
            >
            <Input
              id="websearch-searxng-api-key"
              v-model="state.searxng.api_key"
              type="password"
              :placeholder="t('settings.searxng.apiKeyPlaceholder')"
              class="font-mono text-sm w-full bg-background"
            />
          </div>

          <!-- Username -->
          <div class="space-y-1.5">
            <Label
              for="websearch-searxng-username"
              class="text-xs font-semibold text-muted-foreground"
              >{{ t("settings.searxng.basicAuthUsername") }}</Label
            >
            <Input
              id="websearch-searxng-username"
              v-model="state.searxng.basic_auth_username"
              :placeholder="t('settings.searxng.basicAuthUsernamePlaceholder')"
              class="font-mono text-sm w-full bg-background"
            />
          </div>

          <!-- Password -->
          <div class="space-y-1.5">
            <Label
              for="websearch-searxng-password"
              class="text-xs font-semibold text-muted-foreground"
              >{{ t("settings.searxng.basicAuthPassword") }}</Label
            >
            <Input
              id="websearch-searxng-password"
              v-model="state.searxng.basic_auth_password"
              type="password"
              :placeholder="t('settings.searxng.basicAuthPasswordPlaceholder')"
              class="font-mono text-sm w-full bg-background"
            />
          </div>

          <!-- Timeout -->
          <div class="space-y-1.5">
            <Label
              for="websearch-searxng-timeout"
              class="text-xs font-semibold text-muted-foreground"
            >
              {{ t("settings.searxng.timeout") }}
            </Label>
            <NumberInput
              id="websearch-searxng-timeout"
              v-model.number="state.searxng.timeout"
              :aria-label="t('settings.searxng.timeout')"
              class="font-mono text-sm w-full bg-background"
            />
          </div>

          <!-- Max Results -->
          <div class="space-y-1.5">
            <Label
              for="websearch-searxng-max-results"
              class="text-xs font-semibold text-muted-foreground"
              >{{ t("settings.searxng.maxResults") }}</Label
            >
            <NumberInput
              id="websearch-searxng-max-results"
              v-model.number="state.searxng.max_results"
              min="1"
              max="10"
              :aria-label="t('settings.searxng.maxResults')"
              class="font-mono text-sm w-full bg-background"
            />
          </div>
        </div>
      </div>

      <div
        v-if="state.provider === 'ollama' && state.ollama"
        class="border-t border-border/40 bg-muted/20 p-5 space-y-4"
      >
        <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
          <!-- API Key -->
          <div class="md:col-span-2 space-y-1.5">
            <Label
              for="websearch-ollama-api-key"
              class="text-xs font-semibold text-muted-foreground"
              >{{ t("settings.ollama.apiKey") }}</Label
            >
            <Input
              id="websearch-ollama-api-key"
              v-model="state.ollama.api_key"
              type="password"
              :placeholder="t('settings.ollama.apiKeyPlaceholder')"
              class="font-mono text-sm w-full bg-background"
            />
          </div>

          <!-- Base URL -->
          <div class="md:col-span-2 space-y-1.5">
            <Label
              for="websearch-ollama-base-url"
              class="text-xs font-semibold text-muted-foreground"
              >{{ t("settings.ollama.baseUrl") }}</Label
            >
            <Input
              id="websearch-ollama-base-url"
              v-model="state.ollama.base_url"
              :placeholder="t('settings.ollama.baseUrlPlaceholder')"
              class="font-mono text-sm w-full bg-background"
              @blur="restoreDefaultBaseUrl"
            />
          </div>

          <!-- Timeout -->
          <div class="space-y-1.5">
            <Label
              for="websearch-ollama-timeout"
              class="text-xs font-semibold text-muted-foreground"
            >
              {{ t("settings.ollama.timeout") }}
            </Label>
            <NumberInput
              id="websearch-ollama-timeout"
              v-model.number="state.ollama.timeout"
              :aria-label="t('settings.ollama.timeout')"
              class="font-mono text-sm w-full bg-background"
            />
          </div>

          <!-- Max Results -->
          <div class="space-y-1.5">
            <Label
              for="websearch-ollama-max-results"
              class="text-xs font-semibold text-muted-foreground"
              >{{ t("settings.ollama.maxResults") }}</Label
            >
            <NumberInput
              id="websearch-ollama-max-results"
              v-model.number="state.ollama.max_results"
              min="1"
              max="10"
              :aria-label="t('settings.ollama.maxResults')"
              class="font-mono text-sm w-full bg-background"
            />
          </div>
        </div>
      </div>
    </CollapsiblePanel>
  </SettingsSection>
</template>
