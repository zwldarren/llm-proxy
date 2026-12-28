<script setup lang="ts">
import { computed } from "vue";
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
import type {
  WebSearchConfig,
  WebSearchProviderDetails,
  WebSearchProviderField,
} from "@/types/schemas";

type ProviderBlock = Record<string, unknown>;

const props = defineProps<{
  autoSave: AutoSaveState<WebSearchConfig>;
  providers: WebSearchProviderDetails[];
}>();

const { t } = useI18n();

const { state, pending } = useAutoSaveRefs(props.autoSave);

type FieldTextKind = "label" | "help" | "placeholder";

// Shared by field name, so every provider reuses the same translations. A new
// provider field renders its backend label until a shared key is added here.
const FIELD_I18N: Record<string, Partial<Record<FieldTextKind, string>>> = {
  api_key: {
    label: "settings.webSearchFields.api_key.label",
    placeholder: "settings.webSearchFields.api_key.placeholder",
  },
  basic_auth_username: {
    label: "settings.webSearchFields.basic_auth_username.label",
    placeholder: "settings.webSearchFields.basic_auth_username.placeholder",
  },
  basic_auth_password: {
    label: "settings.webSearchFields.basic_auth_password.label",
    placeholder: "settings.webSearchFields.basic_auth_password.placeholder",
  },
  base_url: { label: "settings.webSearchFields.base_url.label" },
  include_content: { label: "settings.webSearchFields.include_content.label" },
  max_results: { label: "settings.webSearchFields.max_results.label" },
  timeout: { label: "settings.webSearchFields.timeout.label" },
  url: {
    label: "settings.webSearchFields.url.label",
    placeholder: "settings.webSearchFields.url.placeholder",
  },
};

const activeProvider = computed(() =>
  props.providers.find((provider) => provider.name === state.value.provider)
);

const activeFields = computed(() => activeProvider.value?.fields ?? []);

/**
 * Labels and placeholders are shared by field name; the backend descriptor is
 * the fallback, so a provider added without translations still renders.
 */
function translated(field: WebSearchProviderField, kind: FieldTextKind): string | null {
  const key = FIELD_I18N[field.name]?.[kind];
  return key ? t(key) : null;
}

function fieldLabel(field: WebSearchProviderField): string {
  return translated(field, "label") ?? field.label;
}

function fieldHelp(field: WebSearchProviderField): string {
  const help = translated(field, "help");
  if (help) return help;
  return field.type === "boolean" ? (field.description ?? "") : "";
}

function fieldPlaceholder(field: WebSearchProviderField): string {
  const placeholder = translated(field, "placeholder") ?? field.placeholder;
  if (placeholder) return placeholder;
  return typeof field.default === "string" ? field.default : "";
}

function providerBlock(provider: string): ProviderBlock | null {
  const value = state.value[provider];
  if (!value || typeof value !== "object" || Array.isArray(value)) return null;
  return value as ProviderBlock;
}

function defaultBlock(fields: WebSearchProviderField[]): ProviderBlock {
  const block: ProviderBlock = {};
  for (const field of fields) {
    if (field.default !== undefined && field.default !== null) {
      block[field.name] = structuredClone(field.default);
    } else if (field.required && (field.type === "text" || field.type === "password")) {
      // Required strings accept an empty value, so the block is valid while the
      // operator fills it in. Numeric required fields stay absent for validation.
      block[field.name] = "";
    }
  }
  return block;
}

function ensureProviderBlock(provider: string, fields: WebSearchProviderField[]): ProviderBlock {
  const existing = providerBlock(provider);
  if (existing) return existing;
  const block = defaultBlock(fields);
  state.value[provider] = block;
  return block;
}

function selectProvider(provider: unknown): void {
  if (typeof provider !== "string") return;
  const definition = props.providers.find((candidate) => candidate.name === provider);
  if (!definition) return;
  state.value.provider = provider;
  ensureProviderBlock(provider, definition.fields);
}

function fieldValue(field: WebSearchProviderField): unknown {
  const value = providerBlock(state.value.provider)?.[field.name];
  if (value === undefined || value === null || value === "") return field.default;
  return value;
}

function setField(field: WebSearchProviderField, value: unknown): void {
  if (!activeProvider.value) return;
  const block = ensureProviderBlock(state.value.provider, activeProvider.value.fields);
  if (value === null || value === undefined) {
    if (field.default !== undefined && field.default !== null) {
      block[field.name] = structuredClone(field.default);
    } else {
      delete block[field.name];
    }
    return;
  }
  block[field.name] = value;
}

function setNumberField(field: WebSearchProviderField, value: number | null): void {
  setField(field, value === null ? field.default : value);
}

function fieldInputId(field: WebSearchProviderField): string {
  return `websearch-${state.value.provider}-${field.name}`;
}
</script>

<template>
  <SettingsSection
    :title="t('settings.webSearch')"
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
          <Select :model-value="state.provider" @update:model-value="selectProvider">
            <SelectTrigger class="w-[180px] h-9" :aria-label="t('settings.searchProvider')">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem v-for="provider in providers" :key="provider.name" :value="provider.name">
                {{ provider.label }}
              </SelectItem>
            </SelectContent>
          </Select>
        </template>
      </SettingsItem>

      <div v-if="activeProvider" class="border-t border-border/40 bg-muted/20 p-5 space-y-4">
        <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
          <template v-for="field in activeFields" :key="field.name">
            <!-- Boolean -->
            <div
              v-if="field.type === 'boolean'"
              tabindex="-1"
              :data-setting-title="fieldLabel(field)"
              class="md:col-span-2 flex items-center justify-between gap-4"
            >
              <div class="space-y-0.5">
                <Label
                  :for="fieldInputId(field)"
                  class="text-xs font-semibold text-muted-foreground"
                >
                  {{ fieldLabel(field) }}
                </Label>
                <p v-if="fieldHelp(field)" class="text-xs text-muted-foreground">
                  {{ fieldHelp(field) }}
                </p>
              </div>
              <Switch
                :id="fieldInputId(field)"
                :model-value="Boolean(fieldValue(field))"
                :aria-label="fieldLabel(field)"
                @update:model-value="setField(field, Boolean($event))"
              />
            </div>

            <!-- Number -->
            <div
              v-else-if="field.type === 'number'"
              tabindex="-1"
              :data-setting-title="fieldLabel(field)"
              class="space-y-1.5"
            >
              <Label :for="fieldInputId(field)" class="text-xs font-semibold text-muted-foreground">
                {{ fieldLabel(field) }}
                <span v-if="field.required" class="text-status-error">*</span>
              </Label>
              <NumberInput
                :id="fieldInputId(field)"
                :model-value="fieldValue(field) == null ? null : Number(fieldValue(field))"
                :min="field.min ?? undefined"
                :max="field.max ?? undefined"
                :aria-label="fieldLabel(field)"
                class="font-mono text-sm w-full bg-background"
                @update:model-value="setNumberField(field, $event)"
              />
              <p v-if="fieldHelp(field)" class="text-xs text-muted-foreground">
                {{ fieldHelp(field) }}
              </p>
            </div>

            <!-- Select -->
            <div
              v-else-if="field.type === 'select'"
              tabindex="-1"
              :data-setting-title="fieldLabel(field)"
              class="md:col-span-2 space-y-1.5"
            >
              <Label :for="fieldInputId(field)" class="text-xs font-semibold text-muted-foreground">
                {{ fieldLabel(field) }}
              </Label>
              <Select
                :model-value="String(fieldValue(field) ?? '')"
                @update:model-value="setField(field, $event)"
              >
                <SelectTrigger
                  :id="fieldInputId(field)"
                  class="w-full bg-background"
                  :aria-label="fieldLabel(field)"
                >
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem v-for="choice in field.choices ?? []" :key="choice" :value="choice">
                    {{ choice }}
                  </SelectItem>
                </SelectContent>
              </Select>
              <p v-if="fieldHelp(field)" class="text-xs text-muted-foreground">
                {{ fieldHelp(field) }}
              </p>
            </div>

            <!-- Text / password -->
            <div
              v-else
              tabindex="-1"
              :data-setting-title="fieldLabel(field)"
              class="md:col-span-2 space-y-1.5"
            >
              <Label :for="fieldInputId(field)" class="text-xs font-semibold text-muted-foreground">
                {{ fieldLabel(field) }}
                <span v-if="field.required" class="text-status-error">*</span>
              </Label>
              <Input
                :id="fieldInputId(field)"
                :model-value="String(fieldValue(field) ?? '')"
                :type="field.type === 'password' ? 'password' : 'text'"
                :placeholder="fieldPlaceholder(field)"
                :aria-label="fieldLabel(field)"
                autocomplete="off"
                class="font-mono text-sm w-full bg-background"
                @update:model-value="setField(field, String($event))"
              />
              <p v-if="fieldHelp(field)" class="text-xs text-muted-foreground">
                {{ fieldHelp(field) }}
              </p>
            </div>
          </template>
        </div>
      </div>
    </CollapsiblePanel>
  </SettingsSection>
</template>
