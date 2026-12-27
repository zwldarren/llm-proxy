<script setup lang="ts">
import { Settings } from "@lucide/vue";
import { useI18n } from "vue-i18n";
import ParameterOverridesBuilder from "@/components/config/ParameterOverridesBuilder.vue";
import ProviderModelSelector from "@/components/common/ProviderModelSelector.vue";
import PricingTierEditor from "@/components/models/PricingTierEditor.vue";
import PricingTimeWindowEditor from "@/components/models/PricingTimeWindowEditor.vue";
import ServiceTierPricingEditor from "@/components/models/ServiceTierPricingEditor.vue";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { NumberInput } from "@/components/ui/number-input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Sheet, SheetContent, SheetFooter, SheetHeader } from "@/components/ui/sheet";
import type { ModelProviderMapping, ProviderRead } from "@/types/schemas";

const props = defineProps<{
  open: boolean;
  providerData: ModelProviderMapping;
  providers: ProviderRead[];
}>();

const emit = defineEmits<{
  "update:open": [value: boolean];
  cancel: [];
  save: [];
}>();

const { t } = useI18n();
const data = props.providerData;
</script>

<template>
  <!-- Provider Edit Sheet (nested, slides in from the right above the model sheet) -->
  <Sheet :open="open" @update:open="emit('update:open', $event)">
    <SheetContent side="right" size="lg">
      <SheetHeader :icon="Settings" :title="t('models.editProvider')">
        <template #description>
          {{
            t("models.editProviderDescription", {
              name: data.provider_name || t("models.provider"),
            })
          }}
        </template>
      </SheetHeader>

      <div class="flex-1 overflow-y-auto px-4 sm:px-6 py-4 space-y-4">
        <div class="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div class="grid gap-2">
            <Label>{{ t("models.provider") }} <span class="text-status-error">*</span></Label>
            <Select v-model="data.provider_name">
              <SelectTrigger class="h-9" :aria-label="t('models.provider')">
                <SelectValue :placeholder="t('placeholders.selectProvider')" />
              </SelectTrigger>
              <SelectContent>
                <SelectItem
                  v-for="providerOption in providers"
                  :key="providerOption.name"
                  :value="providerOption.name"
                >
                  {{ providerOption.name }}
                </SelectItem>
              </SelectContent>
            </Select>
          </div>

          <div class="grid gap-2">
            <Label
              >{{ t("models.providerModelName") }} <span class="text-status-error">*</span></Label
            >
            <ProviderModelSelector
              v-model="data.provider_model_name"
              :provider-name="data.provider_name"
              :placeholder="t('models.selectProviderModel')"
              :disabled="!data.provider_name"
            />
          </div>
        </div>

        <div class="grid grid-cols-2 gap-4">
          <div class="grid gap-2">
            <Label>{{ t("models.priority") }}</Label>
            <NumberInput
              v-model.number="data.priority"
              class="h-9"
              :placeholder="t('placeholders.priority')"
              min="0"
            />
          </div>
          <div class="grid gap-2">
            <Label>{{ t("models.weight") }}</Label>
            <NumberInput
              v-model.number="data.weight"
              class="h-9"
              :placeholder="t('placeholders.weight')"
              min="0"
              step="0.5"
            />
          </div>
        </div>
        <p class="text-[11px] text-muted-foreground -mt-2">{{ t("models.weightHelp") }}</p>

        <div class="flight-card p-4">
          <Label class="text-sm font-medium mb-3 block">{{ t("models.providerCosts") }}</Label>
          <div class="grid grid-cols-2 gap-3">
            <div class="space-y-1">
              <Label class="text-xs">
                {{ t("models.costDimInput") }}
                <span class="ml-1 font-normal text-muted-foreground"
                  >· {{ t("models.perMillionTokens") }}</span
                >
              </Label>
              <NumberInput
                v-model.number="data.input_cost_per_1m"
                step="0.01"
                placeholder="0.00"
                class="h-9"
              />
            </div>
            <div class="space-y-1">
              <Label class="text-xs">
                {{ t("models.costDimOutput") }}
                <span class="ml-1 font-normal text-muted-foreground"
                  >· {{ t("models.perMillionTokens") }}</span
                >
              </Label>
              <NumberInput
                v-model.number="data.output_cost_per_1m"
                step="0.01"
                placeholder="0.00"
                class="h-9"
              />
            </div>
            <div class="space-y-1">
              <Label class="text-xs">
                {{ t("models.costDimReasoning") }}
                <span class="ml-1 font-normal text-muted-foreground"
                  >· {{ t("models.perMillionTokens") }}</span
                >
              </Label>
              <NumberInput
                v-model.number="data.reasoning_cost_per_1m"
                step="0.01"
                placeholder="0.00"
                class="h-9"
              />
            </div>
            <div class="space-y-1">
              <Label class="text-xs">
                {{ t("models.costDimCachedRead") }}
                <span class="ml-1 font-normal text-muted-foreground"
                  >· {{ t("models.perMillionTokens") }}</span
                >
              </Label>
              <NumberInput
                v-model.number="data.cached_read_cost_per_1m"
                step="0.01"
                placeholder="0.00"
                class="h-9"
              />
            </div>
            <div class="space-y-1">
              <Label class="text-xs">
                {{ t("models.costDimCachedWrite") }}
                <span class="ml-1 font-normal text-muted-foreground"
                  >· {{ t("models.perMillionTokens") }}</span
                >
              </Label>
              <NumberInput
                v-model.number="data.cached_write_cost_per_1m"
                step="0.01"
                placeholder="0.00"
                class="h-9"
              />
            </div>
            <div class="space-y-1">
              <Label class="text-xs">
                {{ t("models.costDimCachedWriteLong") }}
                <span class="ml-1 font-normal text-muted-foreground"
                  >· {{ t("models.perMillionTokens") }}</span
                >
              </Label>
              <NumberInput
                v-model.number="data.cached_write_long_cost_per_1m"
                step="0.01"
                placeholder="0.00"
                class="h-9"
              />
            </div>
            <div class="space-y-1">
              <Label class="text-xs">
                {{ t("models.costDimAudioInput") }}
                <span class="ml-1 font-normal text-muted-foreground"
                  >· {{ t("models.perMillionTokens") }}</span
                >
              </Label>
              <NumberInput
                v-model.number="data.audio_input_cost_per_1m"
                step="0.01"
                placeholder="0.00"
                class="h-9"
              />
            </div>
            <div class="space-y-1">
              <Label class="text-xs">
                {{ t("models.costDimAudioOutput") }}
                <span class="ml-1 font-normal text-muted-foreground"
                  >· {{ t("models.perMillionTokens") }}</span
                >
              </Label>
              <NumberInput
                v-model.number="data.audio_output_cost_per_1m"
                step="0.01"
                placeholder="0.00"
                class="h-9"
              />
            </div>
          </div>
          <!-- Other pricing dimensions (non-token modalities) -->
          <div class="mt-3 pt-3 border-t border-border/60">
            <p class="text-xs font-medium text-muted-foreground mb-2">
              {{ t("models.otherPricingDimensions") }}
            </p>
            <div class="grid grid-cols-2 gap-3">
              <div class="space-y-1">
                <Label class="text-xs">
                  {{ t("models.costDimImageInput") }}
                  <span class="ml-1 font-normal text-muted-foreground"
                    >· {{ t("models.perMillionTokens") }}</span
                  >
                </Label>
                <NumberInput
                  v-model.number="data.image_input_cost_per_1m"
                  step="0.01"
                  placeholder="0.00"
                  class="h-9"
                />
              </div>
              <div class="space-y-1">
                <Label class="text-xs">
                  {{ t("models.costDimImageGen") }}
                  <span class="ml-1 font-normal text-muted-foreground"
                    >· {{ t("models.perImage") }}</span
                  >
                </Label>
                <NumberInput
                  v-model.number="data.cost_per_image"
                  step="0.01"
                  placeholder="0.00"
                  class="h-9"
                />
              </div>
              <div class="space-y-1">
                <Label class="text-xs">
                  {{ t("models.costDimAudioStt") }}
                  <span class="ml-1 font-normal text-muted-foreground"
                    >· {{ t("models.perMinute") }}</span
                  >
                </Label>
                <NumberInput
                  v-model.number="data.audio_cost_per_minute"
                  step="0.01"
                  placeholder="0.00"
                  class="h-9"
                />
              </div>
              <div class="space-y-1">
                <Label class="text-xs">
                  {{ t("models.costDimTts") }}
                  <span class="ml-1 font-normal text-muted-foreground"
                    >· {{ t("models.perMillionChars") }}</span
                  >
                </Label>
                <NumberInput
                  v-model.number="data.tts_cost_per_1m_chars"
                  step="0.01"
                  placeholder="0.00"
                  class="h-9"
                />
              </div>
              <div class="space-y-1">
                <Label class="text-xs">
                  {{ t("models.costDimWebSearch") }}
                  <span class="ml-1 font-normal text-muted-foreground"
                    >· {{ t("models.per1kSearches") }}</span
                  >
                </Label>
                <NumberInput
                  v-model.number="data.web_search_cost_per_1k"
                  step="0.01"
                  placeholder="0.00"
                  class="h-9"
                />
              </div>
            </div>
          </div>
        </div>

        <PricingTierEditor v-model="data.pricing_tiers" :inherit-when-empty="false" />
        <PricingTimeWindowEditor v-model="data.pricing_time_windows" :inherit-when-empty="false" />
        <ServiceTierPricingEditor v-model="data.service_tier_pricing" :inherit-when-empty="false" />

        <div class="flight-card p-4">
          <Label class="text-sm font-medium mb-3 block">{{ t("models.parameterOverrides") }}</Label>
          <ParameterOverridesBuilder
            :model-value="data.parameter_overrides || {}"
            @update:model-value="data.parameter_overrides = $event"
          />
        </div>
      </div>

      <SheetFooter>
        <Button variant="outline" @click="emit('cancel')">{{ t("common.cancel") }}</Button>
        <Button @click="emit('save')">{{ t("common.save") }}</Button>
      </SheetFooter>
    </SheetContent>
  </Sheet>
</template>
