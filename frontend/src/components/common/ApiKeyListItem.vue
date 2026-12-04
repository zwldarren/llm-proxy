<script setup lang="ts">
import { BarChart3, Edit, KeyRound, Server, Trash2 } from "@lucide/vue";
import { computed } from "vue";
import { useI18n } from "vue-i18n";
import RateLimitBadge from "@/components/common/RateLimitBadge.vue";
import StatusBadge from "@/components/common/StatusBadge.vue";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { useBudgetDisplay } from "@/composables/useBudgetDisplay";
import type { ApiKeyRead, ApiKeySpendSummary } from "@/services/api/apiKeys";
import { getApiKeyStatus, isApiKeyExpired } from "@/utils/apiKeys";
import { formatBudgetAmount } from "@/composables/useBudgetDisplay";
import { formatDate } from "@/utils/format";

interface Props {
  apiKey: ApiKeyRead;
  spend?: ApiKeySpendSummary;
  isLoading?: boolean;
}

const props = withDefaults(defineProps<Props>(), {
  spend: undefined,
  isLoading: false,
});

const emit = defineEmits<{
  edit: [];
  delete: [];
  viewUsage: [];
}>();

const { t, locale } = useI18n();

const allowedModels = computed(() => props.apiKey.allowed_models ?? []);
// Keys are three-state: null = allow all, [] = deny-all, non-empty = allowlist.
const isAllModels = computed(() => props.apiKey.allowed_models === null);
const isDenyAllModels = computed(() => props.apiKey.allowed_models?.length === 0);
const allowedMcpServers = computed(() => props.apiKey.allowed_mcp_servers ?? []);
const isAllMcpServers = computed(() => props.apiKey.allowed_mcp_servers === null);
const isDenyAllMcpServers = computed(() => props.apiKey.allowed_mcp_servers?.length === 0);

const isExpired = computed(() => isApiKeyExpired(props.apiKey.expires_at));
const status = computed(() => getApiKeyStatus(props.apiKey));

const lastUsedLabel = computed(() =>
  props.apiKey.last_used_at ? formatDate(props.apiKey.last_used_at) : t("apiKeys.never")
);

const spendLabel = computed(() => {
  const spend = props.spend;
  if (!spend) return null;
  if (spend.budget_usd !== null && spend.period_spend_usd !== null) {
    return `${formatBudgetAmount(spend.period_spend_usd, locale.value)} / ${formatBudgetAmount(spend.budget_usd, locale.value)}`;
  }
  return formatBudgetAmount(spend.total_spend_usd, locale.value);
});

const { isBudgetExceeded, budgetRatio, spendTitle, barClass } = useBudgetDisplay(
  {
    budgetUsd: computed(() => props.spend?.budget_usd ?? null),
    budgetPeriod: computed(() => props.spend?.budget_period ?? null),
    budgetResetDay: computed(() => props.spend?.budget_reset_day ?? null),
    periodSpendUsd: computed(() => props.spend?.period_spend_usd ?? null),
  },
  t
);
</script>

<template>
  <article
    class="px-4 sm:px-6 py-2.5 border-b border-border transition-colors duration-150 hover:bg-muted/50"
  >
    <div class="flex items-center gap-3">
      <!-- Icon -->
      <div
        class="w-9 h-9 rounded-lg flex items-center justify-center shrink-0 bg-muted"
        role="img"
        :aria-label="apiKey.name"
      >
        <KeyRound class="w-4 h-4 text-muted-foreground" />
      </div>

      <!-- Name + scope badges -->
      <div class="flex-1 min-w-0">
        <button
          type="button"
          class="text-sm font-medium text-foreground truncate hover:underline underline-offset-4 cursor-pointer block max-w-full text-left rounded-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50"
          :title="t('apiKeys.viewUsage')"
          @click.stop="emit('viewUsage')"
        >
          {{ apiKey.name }}
        </button>
        <div class="mt-1 flex items-center gap-1.5 flex-wrap">
          <!-- Status chip: disabled wins over expired so the badge always
               matches the edit dialog's active toggle. Color is paired with a
               label so status is never color-only. -->
          <StatusBadge
            v-if="status === 'disabled'"
            variant="status"
            status="error"
            class="text-[11px] px-1.5 py-0"
          >
            {{ t("apiKeys.disabled") }}
          </StatusBadge>
          <StatusBadge
            v-else-if="status === 'expired'"
            variant="status"
            status="warning"
            class="text-[11px] px-1.5 py-0"
          >
            {{ t("apiKeys.expired") }}
          </StatusBadge>
          <StatusBadge v-else variant="status" status="success" class="text-[11px] px-1.5 py-0">
            {{ t("apiKeys.active") }}
          </StatusBadge>
          <Badge
            v-if="isBudgetExceeded"
            variant="destructive"
            class="font-medium text-[11px] px-1.5 py-0"
          >
            {{ t("apiKeys.budgetExceeded") }}
          </Badge>
          <RateLimitBadge v-if="apiKey.rate_limit_rpm != null" :rpm="apiKey.rate_limit_rpm" />
          <Badge v-if="isAllModels" variant="secondary" class="font-normal text-[11px] px-1.5 py-0">
            {{ t("apiKeys.allModels") }}
          </Badge>
          <Badge
            v-else-if="isDenyAllModels"
            variant="outline"
            class="border-status-warning/40 text-status-warning font-normal text-[11px] px-1.5 py-0"
          >
            {{ t("apiKeys.noModels") }}
          </Badge>
          <template v-else>
            <!-- Truncated at max-w-48: without a title the tail of a long model
                 name is simply unreadable. -->
            <Badge
              v-for="model in allowedModels.slice(0, 2)"
              :key="model"
              variant="outline"
              class="font-mono text-[11px] px-1.5 py-0 max-w-48 truncate"
              :title="model"
            >
              {{ model }}
            </Badge>
            <Badge
              v-if="allowedModels.length > 2"
              variant="outline"
              class="font-normal text-[11px] px-1.5 py-0 text-muted-foreground"
              :title="allowedModels.join(', ')"
            >
              +{{ allowedModels.length - 2 }}
            </Badge>
          </template>
          <Badge
            v-if="isAllMcpServers"
            variant="secondary"
            class="font-normal text-[11px] px-1.5 py-0"
          >
            <Server class="w-3 h-3 mr-1" />
            {{ t("apiKeys.allMcpServers") }}
          </Badge>
          <Badge
            v-else-if="isDenyAllMcpServers"
            variant="outline"
            class="border-status-warning/40 text-status-warning font-normal text-[11px] px-1.5 py-0 flex items-center gap-1"
          >
            <Server class="w-2.5 h-2.5" />
            {{ t("apiKeys.noMcpServers") }}
          </Badge>
          <Badge
            v-else
            variant="outline"
            class="text-[11px] px-1.5 py-0 flex items-center gap-1"
            :title="allowedMcpServers.join(', ')"
          >
            <Server class="w-2.5 h-2.5" />
            {{ allowedMcpServers.length }} {{ t("apiKeys.mcpServersShort") }}
          </Badge>
        </div>
      </div>

      <!-- Timestamps + spend: fixed-width, right-aligned stat columns so
           values line up across rows and never wrap. Below md these three
           values move to their own line under the badges, so a phone still
           shows the expiry, the spend and the last use. -->
      <div class="hidden md:flex items-center gap-4 xl:gap-6 shrink-0 text-right">
        <div v-if="spendLabel" class="flex flex-col w-28 xl:w-36" :title="spendTitle">
          <span class="text-[11px] uppercase tracking-wide text-muted-foreground">
            {{ t("apiKeys.spend") }}
          </span>
          <span
            class="text-data text-xs whitespace-nowrap"
            :class="isBudgetExceeded ? 'text-status-error font-medium' : 'text-muted-foreground'"
          >
            {{ spendLabel }}
          </span>
          <div
            v-if="budgetRatio !== null"
            class="mt-1 h-1 w-20 rounded-full bg-muted overflow-hidden"
            role="progressbar"
            :aria-label="spendTitle"
            :aria-valuenow="Math.round(budgetRatio * 100)"
            aria-valuemin="0"
            aria-valuemax="100"
          >
            <div
              class="h-full rounded-full transition-all"
              :class="barClass"
              :style="{ width: `${budgetRatio * 100}%` }"
            />
          </div>
        </div>
        <div class="flex flex-col w-32 xl:w-40">
          <span class="text-[11px] uppercase tracking-wide text-muted-foreground">
            {{ t("apiKeys.expires") }}
          </span>
          <span
            class="text-data text-xs whitespace-nowrap"
            :class="isExpired ? 'text-status-warning' : 'text-muted-foreground'"
          >
            {{ apiKey.expires_at ? formatDate(apiKey.expires_at) : t("apiKeys.never") }}
          </span>
        </div>
        <div class="flex flex-col w-32 xl:w-40">
          <span class="text-[11px] uppercase tracking-wide text-muted-foreground">
            {{ t("apiKeys.lastUsed") }}
          </span>
          <span
            class="text-data text-xs text-muted-foreground whitespace-nowrap"
            :title="lastUsedLabel"
          >
            {{ lastUsedLabel }}
          </span>
        </div>
      </div>

      <!-- Actions -->
      <div class="flex items-center justify-end gap-1 shrink-0">
        <Button
          variant="ghost"
          size="icon"
          class="h-9 w-9"
          :aria-label="t('apiKeys.viewUsageFor', { name: apiKey.name })"
          @click.stop="emit('viewUsage')"
        >
          <BarChart3 class="w-4 h-4 icon-btn-muted" />
        </Button>
        <Button
          variant="ghost"
          size="icon"
          class="h-9 w-9"
          :disabled="isLoading"
          :aria-label="t('common.editNamed', { name: apiKey.name })"
          @click.stop="emit('edit')"
        >
          <Edit class="w-4 h-4 icon-btn-muted" />
        </Button>
        <Button
          variant="ghost"
          size="icon"
          class="h-9 w-9 text-muted-foreground hover:text-destructive hover:bg-destructive/10"
          :disabled="isLoading"
          :aria-label="t('common.deleteNamed', { name: apiKey.name })"
          @click.stop="emit('delete')"
        >
          <Trash2 class="w-4 h-4" />
        </Button>
      </div>
    </div>

    <!-- Mobile meta line: the values the desktop table shows as columns.
         Without it a phone loses the expiry, the spend and the last use. -->
    <dl class="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 pl-12 md:hidden">
      <div v-if="spendLabel" class="flex items-center gap-1.5">
        <dt class="text-[11px] uppercase tracking-wide text-muted-foreground">
          {{ t("apiKeys.spend") }}
        </dt>
        <dd
          class="text-data text-xs whitespace-nowrap"
          :class="isBudgetExceeded ? 'text-status-error font-medium' : 'text-muted-foreground'"
        >
          {{ spendLabel }}
        </dd>
      </div>
      <div class="flex items-center gap-1.5">
        <dt class="text-[11px] uppercase tracking-wide text-muted-foreground">
          {{ t("apiKeys.expires") }}
        </dt>
        <dd
          class="text-data text-xs whitespace-nowrap"
          :class="isExpired ? 'text-status-warning' : 'text-muted-foreground'"
        >
          {{ apiKey.expires_at ? formatDate(apiKey.expires_at) : t("apiKeys.never") }}
        </dd>
      </div>
      <div class="flex items-center gap-1.5">
        <dt class="text-[11px] uppercase tracking-wide text-muted-foreground">
          {{ t("apiKeys.lastUsed") }}
        </dt>
        <dd class="text-data text-xs text-muted-foreground whitespace-nowrap">
          {{ lastUsedLabel }}
        </dd>
      </div>
    </dl>
  </article>
</template>
