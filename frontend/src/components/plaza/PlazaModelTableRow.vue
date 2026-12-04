<script setup lang="ts">
import { Check, Copy, ExternalLink } from "@lucide/vue";
import { useI18n } from "vue-i18n";
import CapabilityIcons from "@/components/plaza/CapabilityIcons.vue";
import PlazaProviderList from "@/components/plaza/PlazaProviderList.vue";
import { usePlazaModelRow } from "@/components/plaza/usePlazaModelRow";
import ModelContextCell from "@/components/models/ModelContextCell.vue";
import ModelIcon from "@/components/models/ModelIcon.vue";
import ModelStatusChip from "@/components/models/ModelStatusChip.vue";
import ModelTierChip from "@/components/models/ModelTierChip.vue";
import { Button } from "@/components/ui/button";
import { TableCell, TableRow } from "@/components/ui/table";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import type { ModelCatalogEntry } from "@/types/schemas";

/**
 * Dense table row for the model catalog (table view).
 * Mirrors the list item's data in a scannable, OpenRouter-style layout.
 */

const props = defineProps<{ model: ModelCatalogEntry }>();

const { t } = useI18n();

const { capabilities, safeHomepageUrl, copied, copyName } = usePlazaModelRow(() => props.model);
</script>

<template>
  <TableRow class="group">
    <!-- Model: icon + name + capability icons -->
    <TableCell>
      <div class="flex items-center gap-2.5 min-w-0">
        <ModelIcon
          :name="model.name"
          :provider="model.provider_names?.[0]"
          :icon-url="model.icon_url"
          size="sm"
        />
        <Tooltip>
          <TooltipTrigger as-child>
            <span class="font-mono text-[13px] font-medium text-foreground truncate">
              {{ model.name }}
            </span>
          </TooltipTrigger>
          <TooltipContent>{{ model.name }}</TooltipContent>
        </Tooltip>
        <ModelStatusChip v-if="model.status" :status="model.status" />
        <CapabilityIcons :capabilities="capabilities" />
      </div>
    </TableCell>
    <!-- Tier -->
    <TableCell>
      <ModelTierChip :tier="model.quality_tier" />
      <span v-if="!model.quality_tier" class="text-xs text-muted-foreground">–</span>
    </TableCell>
    <!-- Total context length -->
    <TableCell class="text-right">
      <ModelContextCell :context-length="model.context_length" />
    </TableCell>
    <!-- Providers: brand marks + mono names; the count collapses past three -->
    <TableCell>
      <Tooltip>
        <TooltipTrigger as-child>
          <span class="block max-w-64">
            <PlazaProviderList :names="model.provider_names" nowrap />
          </span>
        </TooltipTrigger>
        <TooltipContent>{{ model.provider_names.join(", ") }}</TooltipContent>
      </Tooltip>
    </TableCell>
    <!-- Actions -->
    <TableCell class="text-right">
      <div
        class="flex items-center justify-end gap-1 opacity-100 transition-opacity [@media(hover:hover)]:opacity-0 [@media(hover:hover)]:group-hover:opacity-100 [@media(hover:hover)]:group-focus-within:opacity-100"
      >
        <Tooltip>
          <TooltipTrigger as-child>
            <Button
              variant="ghost"
              size="icon"
              class="h-8 w-8"
              :aria-label="t('plaza.copyName')"
              @click="copyName"
            >
              <component :is="copied ? Check : Copy" class="size-3.5" aria-hidden="true" />
            </Button>
          </TooltipTrigger>
          <TooltipContent>{{ copied ? t("common.copied") : t("plaza.copyName") }}</TooltipContent>
        </Tooltip>
        <Tooltip v-if="safeHomepageUrl">
          <TooltipTrigger as-child>
            <Button variant="ghost" size="icon" class="h-8 w-8" as-child>
              <a
                :href="safeHomepageUrl"
                target="_blank"
                rel="noopener noreferrer"
                :aria-label="t('plaza.openHomepage')"
              >
                <ExternalLink class="size-3.5" />
              </a>
            </Button>
          </TooltipTrigger>
          <TooltipContent>{{ t("plaza.openHomepage") }}</TooltipContent>
        </Tooltip>
      </div>
    </TableCell>
  </TableRow>
</template>
