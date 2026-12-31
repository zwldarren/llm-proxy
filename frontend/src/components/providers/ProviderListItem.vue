<script setup lang="ts">
import { Edit, Globe, KeyRound, Trash2, TriangleAlert } from "@lucide/vue";
import { computed } from "vue";
import { useI18n } from "vue-i18n";
import BrandMark from "@/components/common/BrandMark.vue";
import ProviderCircuitBadge from "@/components/providers/ProviderCircuitBadge.vue";
import ProviderOAuthBadge from "@/components/providers/ProviderOAuthBadge.vue";
import ProviderQuotaCell from "@/components/providers/ProviderQuotaCell.vue";
import { providerKeyCount, providerRequiresKey } from "@/components/providers/providerStatus";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { useProviderTypes } from "@/composables/useProviderTypes";
import type { CircuitStateLike } from "@/components/providers/providerStatus";
import type { ProviderRead } from "@/types/schemas";
import { cn } from "@/lib/utils";

interface Props {
  provider: ProviderRead;
  isLoading?: boolean;
  circuits?: CircuitStateLike[];
  modelCount?: number;
  quotaSupported?: boolean;
}

const props = withDefaults(defineProps<Props>(), {
  isLoading: false,
  circuits: () => [],
  modelCount: undefined,
  quotaSupported: false,
});

const emit = defineEmits<{
  edit: [];
  delete: [];
  "open-quota": [];
}>();

const { t } = useI18n();
const { providerMark } = useProviderTypes();

const isEnabled = computed(() => props.provider.enabled !== false);
// Adapter-declared branding, else a catalog match on the type/name.
const icon = computed(() => providerMark(props.provider));
const keyCount = computed(() => providerKeyCount(props.provider));
const modelsCount = computed(() => props.modelCount ?? props.provider.provider_models?.length ?? 0);
</script>

<template>
  <article
    :class="
      cn(
        'group border-b border-border px-4 py-3 transition-colors duration-150 hover:bg-muted/50 sm:px-6',
        !isEnabled && 'opacity-70'
      )
    "
  >
    <div class="flex items-center gap-3">
      <!-- Icon -->
      <BrandMark
        :icon="icon"
        :label="provider.name"
        size="md"
        :decorative="false"
        :class="cn(!isEnabled && 'grayscale-[0.5]')"
      />

      <!-- Name + type + base url (stacked, matching the other list items) -->
      <div class="flex-1 min-w-0">
        <div class="flex items-center gap-2 min-w-0">
          <h2
            class="min-w-0 flex-auto truncate text-sm font-medium text-foreground"
            :title="provider.name"
          >
            {{ provider.name }}
          </h2>
          <span
            class="min-w-0 max-w-28 truncate font-mono text-xs text-muted-foreground sm:max-w-none sm:shrink-0"
          >
            {{ provider.type }}
          </span>
          <Badge
            v-if="
              provider.type === 'gemini' &&
              provider.provider_metadata?.api_variant === 'interactions'
            "
            variant="outline"
            class="px-1.5 py-0 text-[11px] font-medium text-muted-foreground shrink-0"
          >
            {{ t("providers.interactionsBadge") }}
          </Badge>
          <ProviderOAuthBadge :provider="provider" />
          <Badge
            v-if="!isEnabled"
            variant="secondary"
            class="px-1.5 py-0 text-[11px] font-medium text-muted-foreground shrink-0"
          >
            {{ t("providers.inactive") }}
          </Badge>
        </div>
        <div class="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground">
          <span
            class="inline-flex items-center gap-1.5 truncate font-mono"
            :title="provider.base_url || t('labels.default')"
          >
            <Globe class="w-3.5 h-3.5 shrink-0 text-muted-foreground/70" />
            {{ provider.base_url || t("labels.default") }}
          </span>
          <span
            v-if="keyCount === 0"
            class="inline-flex items-center gap-1"
            :class="providerRequiresKey(provider) ? 'text-status-warning' : 'text-muted-foreground'"
          >
            <TriangleAlert v-if="providerRequiresKey(provider)" class="size-3.5 shrink-0" />
            <KeyRound v-else class="size-3.5 shrink-0 text-muted-foreground/70" />
            {{ t(providerRequiresKey(provider) ? "providers.noKey" : "providers.noKeyNeeded") }}
          </span>
          <span v-else class="inline-flex items-center gap-1">
            <KeyRound class="size-3.5 shrink-0 text-muted-foreground/70" />
            {{ t("providers.keysCount", keyCount) }}
          </span>
          <RouterLink
            :to="{ path: '/models', query: { provider: provider.name } }"
            class="inline-flex items-center rounded font-mono underline decoration-border underline-offset-4 hover:text-foreground hover:decoration-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            :aria-label="
              t('providers.modelCountLinkLabel', { count: modelsCount, name: provider.name })
            "
            :title="t('providers.modelCountLinkLabel', { count: modelsCount, name: provider.name })"
          >
            {{ t("providers.modelsCount", modelsCount) }}
          </RouterLink>
          <ProviderCircuitBadge :provider-name="provider.name" :circuits="circuits" />
          <ProviderQuotaCell
            v-if="quotaSupported"
            :provider="provider"
            :quota-supported="quotaSupported"
            compact
            @open="emit('open-quota')"
          />
        </div>
      </div>

      <!-- Actions -->
      <div
        class="flex items-center justify-end gap-1 shrink-0 opacity-100 transition-opacity [@media(hover:hover)]:opacity-0 [@media(hover:hover)]:group-hover:opacity-100 [@media(hover:hover)]:group-focus-within:opacity-100"
      >
        <Button
          variant="ghost"
          size="icon"
          class="h-9 w-9"
          :disabled="isLoading"
          :aria-label="t('common.editNamed', { name: provider.name })"
          @click.stop="emit('edit')"
        >
          <Edit class="w-4 h-4" />
        </Button>
        <Button
          variant="ghost"
          size="icon"
          class="h-9 w-9 text-muted-foreground hover:text-destructive hover:bg-destructive/10"
          :disabled="isLoading"
          :aria-label="t('common.deleteNamed', { name: provider.name })"
          @click.stop="emit('delete')"
        >
          <Trash2 class="w-4 h-4" />
        </Button>
      </div>
    </div>
  </article>
</template>
