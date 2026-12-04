<script setup lang="ts">
import { useI18n } from "vue-i18n";
import { Badge } from "@/components/ui/badge";
import { tierChipClass } from "@/components/models/chipStyles";
import { modelTierLabel } from "@/utils/modelTier";

/**
 * Static quality-tier chip. The tint distinguishes PREMIUM / BALANCED /
 * ECONOMY at a glance, while the label remains the primary signal.
 */
defineProps<{ tier?: string | null }>();

const { t } = useI18n();
</script>

<template>
  <Badge v-if="tier" variant="outline" :class="tierChipClass(tier)">
    {{ modelTierLabel(t, tier) }}
  </Badge>
</template>
