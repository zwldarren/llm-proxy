<script setup lang="ts">
import { useI18n } from "vue-i18n";
import { Badge } from "@/components/ui/badge";
import { tierChipClass } from "@/components/models/chipStyles";
import { modelTierLabel } from "@/utils/modelTier";

/**
 * Static quality-tier chip. The tint distinguishes PREMIUM / BALANCED /
 * ECONOMY at a glance, while the label remains the primary signal. When
 * ``auto`` is set, a dashed outline and short prefix distinguish server-derived
 * tiers from manual overrides.
 */
defineProps<{ tier?: string | null; auto?: boolean }>();

const { t } = useI18n();
</script>

<template>
  <Badge
    v-if="tier"
    variant="outline"
    :class="[tierChipClass(tier), auto ? 'border-dashed opacity-90' : '']"
  >
    <template v-if="auto">{{ t("models.routingTierAutoPrefix") }} · </template
    >{{ modelTierLabel(t, tier) }}
  </Badge>
</template>
