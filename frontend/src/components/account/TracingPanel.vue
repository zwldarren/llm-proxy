<script setup lang="ts">
import { Edit, Loader2, Plus, Trash2 } from "@lucide/vue";
import { computed, ref } from "vue";
import { useI18n } from "vue-i18n";
import AccountSection from "@/components/account/AccountSection.vue";
import StatusBadge from "@/components/common/StatusBadge.vue";
import CollapsiblePanel from "@/components/common/CollapsiblePanel.vue";
import { Button } from "@/components/ui/button";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Switch } from "@/components/ui/switch";
import type { AutoSaveState } from "@/composables/useSettingAutoSave";
import { useAutoSaveRefs } from "@/composables/useAutoSaveRefs";
import {
  configuredProviderCount,
  type TracingProviderEditor,
} from "@/composables/useTracingProviders";
import type { TracingConfig } from "@/types/schemas";

const props = defineProps<{
  autoSave: AutoSaveState<TracingConfig>;
  editor: TracingProviderEditor;
}>();

const emit = defineEmits<{
  (e: "editProvider", id: string): void;
}>();

const { t } = useI18n();

const { state, pending, error } = useAutoSaveRefs(props.autoSave);

const isAddDropdownOpen = ref(false);

const configuredCount = computed(() =>
  configuredProviderCount(state.value.providers, props.editor.providerTypes.value)
);

const hasProviders = computed(() => state.value.providers.length > 0);
</script>

<template>
  <!-- Per-user tracing: exported only for your own requests, so it is a
       personal setting (Account), never an instance-wide switch. -->
  <AccountSection id="tracing" :title="t('nav.tracing')" :description="t('tracing.description')">
    <template #badge>
      <StatusBadge v-if="state.enabled && configuredCount > 0" variant="status" status="success">
        {{ t("tracing.status.active") }}&nbsp;·&nbsp;<span class="font-mono tabular-nums">{{
          configuredCount
        }}</span>
      </StatusBadge>
    </template>

    <div class="flex items-center justify-between gap-4">
      <div class="min-w-0">
        <div class="flex items-center gap-2 text-sm font-medium text-foreground">
          {{ t("tracing.enableTracing") }}
          <Loader2 v-if="pending" class="size-3.5 animate-spin text-muted-foreground" />
        </div>
        <p class="mt-1 max-w-[70ch] text-xs leading-relaxed text-muted-foreground">
          {{ t("tracing.enableTracingDescription") }}
        </p>
        <div v-if="error" class="mt-2 space-y-2">
          <p role="alert" class="text-sm wrap-anywhere text-status-error">{{ error }}</p>
          <div class="flex flex-wrap gap-2">
            <Button variant="outline" size="sm" @click="autoSave.save()">{{
              t("settings.retrySave")
            }}</Button>
            <Button variant="ghost" size="sm" @click="autoSave.restore()">{{
              t("settings.restoreSaved")
            }}</Button>
          </div>
        </div>
      </div>
      <Switch v-model="state.enabled" :aria-label="t('tracing.enableTracing')" class="shrink-0" />
    </div>

    <CollapsiblePanel :open="state.enabled" bordered class="mt-4">
      <div class="divide-y divide-border/50">
        <div v-if="!hasProviders" class="py-4 text-sm text-muted-foreground">
          <p class="font-medium text-foreground">{{ t("tracing.emptyState.title") }}</p>
          <p class="mt-1 max-w-[70ch] text-xs leading-relaxed">
            {{ t("tracing.emptyState.description") }}
          </p>
        </div>

        <div
          v-for="provider in state.providers"
          :key="provider.id"
          class="flex items-center gap-3 py-3 pr-1"
        >
          <div class="flex-1 min-w-0">
            <div
              class="text-sm font-semibold tracking-tight truncate"
              :class="provider.enabled ? 'text-foreground' : 'text-muted-foreground'"
            >
              {{ editor.providerTypeLabel(provider.provider) }}
              <span v-if="provider.name" class="font-normal text-muted-foreground">
                · {{ provider.name }}
              </span>
            </div>
          </div>

          <div class="flex items-center gap-1 shrink-0">
            <Switch
              :model-value="provider.enabled"
              :aria-label="editor.providerTypeLabel(provider.provider)"
              @update:model-value="
                provider.id && editor.updateProviderEnabled(provider.id!, Boolean($event))
              "
            />
            <Button
              variant="ghost"
              size="icon"
              class="size-8 text-muted-foreground hover:text-foreground"
              :aria-label="t('common.edit')"
              @click="provider.id && emit('editProvider', provider.id!)"
            >
              <Edit class="size-4" />
            </Button>
            <Button
              variant="ghost"
              size="icon"
              class="size-8 text-muted-foreground hover:text-destructive hover:bg-destructive/10"
              :aria-label="t('common.delete')"
              @click="provider.id && editor.removeProvider(provider.id)"
            >
              <Trash2 class="size-4" />
            </Button>
          </div>
        </div>

        <!-- Add provider (single type → direct button, multiple → menu) -->
        <div class="flex items-center gap-3 pt-4 pb-1 pl-1">
          <Popover v-if="editor.providerTypes.value.length > 1" v-model:open="isAddDropdownOpen">
            <PopoverTrigger as-child>
              <Button variant="outline" size="sm">
                <Plus class="size-4 mr-1.5" />
                {{ t("tracing.selectProviderType") }}
              </Button>
            </PopoverTrigger>
            <PopoverContent class="w-32 p-1" align="start">
              <button
                v-for="type in editor.providerTypes.value"
                :key="type.name"
                class="w-full text-left px-2.5 py-1.5 text-sm font-medium rounded-sm hover:bg-accent hover:text-accent-foreground transition-colors cursor-pointer"
                @click="
                  editor.addProvider(type.name);
                  isAddDropdownOpen = false;
                "
              >
                {{ editor.providerTypeLabel(type.name) }}
              </button>
            </PopoverContent>
          </Popover>
          <Button v-else variant="outline" size="sm" @click="editor.addProvider('langfuse')">
            <Plus class="size-4 mr-1.5" />
            {{ t("tracing.addProvider") }}
          </Button>
        </div>
      </div>
    </CollapsiblePanel>
  </AccountSection>
</template>
