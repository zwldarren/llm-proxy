<script setup lang="ts">
import { Clock, Link2, OctagonAlert, TriangleAlert } from "@lucide/vue";
import { computed } from "vue";
import { useI18n } from "vue-i18n";
import BudgetMeter from "@/components/common/BudgetMeter.vue";
import { Skeleton } from "@/components/ui/skeleton";
import { useProviderQuotaStore } from "@/stores/providerQuota";
import type { ProviderBalanceItem, ProviderRead } from "@/types/schemas";
import {
  balanceLabel,
  balanceTone,
  formatCompactResetDuration,
  formatQuotaMoney,
  isQuotaBadStatus,
  primaryQuotaWindow,
  quotaBarClass,
  visibleQuotaBalances,
  windowLabel,
  windowPaceMarkerRatio,
  windowRemainingPercent,
  windowShortLabel,
  windowStatusInfo,
  windowUsedPercent,
  type QuotaTone,
} from "./providerQuota";

const props = withDefaults(
  defineProps<{
    provider: ProviderRead;
    quotaSupported: boolean;
    compact?: boolean;
  }>(),
  { compact: false }
);

const emit = defineEmits<{
  open: [];
}>();

const { t } = useI18n();
const quotaStore = useProviderQuotaStore();

const quota = computed(() => quotaStore.getQuota(props.provider.name));
const loading = computed(() => quotaStore.isLoading(props.provider.name));
const loadError = computed(() => quotaStore.errorByProvider[props.provider.name] || "");
const mode = computed(() => quotaStore.displayMode);

type CellState =
  | { kind: "unsupported" }
  | { kind: "loading" }
  | {
      kind: "window";
      percentText: string;
      modeTag: string;
      windowTag: string;
      resetShort: string;
      extraCount: number;
      barRatio: number | null;
      markerRatio: number | null;
      barClass: string;
      tone: QuotaTone;
      stale: boolean;
      title: string;
    }
  | {
      kind: "balance";
      amountText: string;
      limitText: string;
      modeTag: string;
      secondaryText: string;
      barRatio: number | null;
      barClass: string;
      tone: QuotaTone;
      stale: boolean;
      title: string;
    }
  | {
      kind: "action";
      label: string;
      tone: "link" | "warning" | "muted";
      title: string;
    };

function balanceWindowSummaryLine(b: ProviderBalanceItem): string {
  const parts = [`${balanceLabel(b, t)}: ${formatQuotaMoney(b.amount, b.currency)}`];
  if (b.limit != null && b.limit > 0) {
    parts.push(t("providers.quotaLimitShort", { limit: formatQuotaMoney(b.limit, b.currency) }));
  }
  return parts.join(" · ");
}

const cellState = computed<CellState>(() => {
  if (!props.quotaSupported) return { kind: "unsupported" };

  const q = quota.value;
  if (!q && loading.value) return { kind: "loading" };

  if (q && !isQuotaBadStatus(q)) {
    const windows = q.windows ?? [];
    const balances = visibleQuotaBalances(q.balances ?? [], windows);
    const top = primaryQuotaWindow(q);
    const primaryBalance =
      balances.find((b) => b.id === "balance" && b.amount !== null && b.amount !== undefined) ??
      balances.find((b) => b.amount !== null && b.amount !== undefined) ??
      null;

    // For mixed providers (e.g. OpenRouter), surface the account balance unless
    // a window is warning/rate-limited so alerts are never hidden behind credits.
    const topInfo = top ? windowStatusInfo(top.window, null, t) : null;
    const preferWindow =
      top !== null &&
      (!primaryBalance ||
        primaryBalance.id !== "balance" ||
        topInfo?.tone === "warning" ||
        topInfo?.tone === "error");

    if (preferWindow && top) {
      const used = windowUsedPercent(top.window);
      const remaining = windowRemainingPercent(top.window);
      const displayValue = mode.value === "used" ? used : remaining;
      const info = windowStatusInfo(top.window, null, t);
      const tone: QuotaTone = info.tone === "muted" && displayValue !== null ? "normal" : info.tone;
      const tag = windowShortLabel(top.window, t);
      const resetShort = formatCompactResetDuration(top.window, t);
      const extraCount = Math.max(0, windows.length - 1);
      const titleParts = windows.map((w) => {
        const u = windowUsedPercent(w);
        const r = windowRemainingPercent(w);
        const pctText =
          u !== null && r !== null
            ? t("providers.quotaBarAriaValue", { used: Math.round(u), remaining: Math.round(r) })
            : windowLabel(w, t);
        const reset = formatCompactResetDuration(w, t);
        return `${windowLabel(w, t)} · ${pctText}${reset ? ` (${reset})` : ""}`;
      });
      titleParts.push(
        mode.value === "used"
          ? t("providers.quotaPaceTickUsed")
          : t("providers.quotaPaceTickRemaining")
      );
      if (q.stale) titleParts.push(t("providers.quotaStateStale"));
      return {
        kind: "window",
        percentText: displayValue === null ? "—" : `${Math.round(displayValue)}%`,
        modeTag: mode.value === "used" ? t("providers.quotaUsedTag") : t("providers.quotaLeftTag"),
        windowTag: tag,
        resetShort,
        extraCount,
        barRatio: displayValue === null ? null : displayValue / 100,
        markerRatio: windowPaceMarkerRatio(top.window, mode.value),
        barClass: info.barClass,
        tone,
        stale: q.stale,
        title: titleParts.join("\n"),
      };
    }

    if (primaryBalance) {
      const remainingRatio =
        primaryBalance.limit !== null &&
        primaryBalance.limit !== undefined &&
        primaryBalance.limit > 0 &&
        primaryBalance.amount !== null &&
        primaryBalance.amount !== undefined
          ? Math.min(1, Math.max(0, primaryBalance.amount / primaryBalance.limit))
          : null;
      const hasLimit = remainingRatio !== null;
      const usedAmount =
        typeof primaryBalance.used === "number" && Number.isFinite(primaryBalance.used)
          ? primaryBalance.used
          : hasLimit && primaryBalance.limit != null && primaryBalance.amount != null
            ? primaryBalance.limit - primaryBalance.amount
            : null;
      const showUsedAmount = mode.value === "used" && hasLimit && usedAmount !== null;
      const amountText = formatQuotaMoney(
        showUsedAmount ? usedAmount : primaryBalance.amount,
        primaryBalance.currency
      );
      const barRatio = hasLimit
        ? mode.value === "used"
          ? 1 - remainingRatio
          : remainingRatio
        : null;
      const limitText = hasLimit
        ? formatQuotaMoney(primaryBalance.limit, primaryBalance.currency)
        : "";
      const secondaryBalance = balances.find(
        (b) => b !== primaryBalance && b.amount !== null && b.amount !== undefined
      );
      const secondaryText = secondaryBalance
        ? `${balanceLabel(secondaryBalance, t)} ${formatQuotaMoney(secondaryBalance.amount, secondaryBalance.currency)}`
        : "";
      const titleParts = [
        balanceWindowSummaryLine(primaryBalance),
        ...(secondaryBalance ? [balanceWindowSummaryLine(secondaryBalance)] : []),
      ];
      if (q.stale) titleParts.push(t("providers.quotaStateStale"));
      return {
        kind: "balance",
        amountText,
        limitText,
        modeTag: showUsedAmount
          ? t("providers.quotaUsedTag")
          : hasLimit
            ? t("providers.quotaLeftTag")
            : "",
        secondaryText,
        barRatio,
        barClass: barRatio !== null ? quotaBarClass((1 - barRatio) * 100) : "bg-primary",
        tone: balanceTone(primaryBalance, q.available),
        stale: q.stale,
        title: titleParts.join("\n"),
      };
    }

    if (q.code === "companion_required" || q.status === "web_only") {
      return {
        kind: "action",
        label: t("providers.quotaLinkCodexShort"),
        tone: "link",
        title: t("providers.quotaExplainWebOnlyTitle"),
      };
    }
  }

  if (q?.code === "companion_required") {
    return {
      kind: "action",
      label: t("providers.quotaLinkCodexShort"),
      tone: "link",
      title: t("providers.quotaExplainWebOnlyTitle"),
    };
  }

  if (
    q?.status === "not_configured" ||
    q?.code === "oauth_not_connected" ||
    q?.code === "companion_mismatch" ||
    q?.code === "companion_auth_failed"
  ) {
    return {
      kind: "action",
      label: t("providers.quotaStateNotConfigured"),
      tone: "warning",
      title: `${props.provider.name} · ${t("providers.quotaStateNotConfigured")}`,
    };
  }

  return {
    kind: "action",
    label: t("providers.quotaStateUnavailable"),
    tone: loadError.value ? "warning" : "muted",
    title: `${props.provider.name} · ${t("providers.quotaStateUnavailable")}`,
  };
});

function toneTextClass(tone: QuotaTone): string {
  if (tone === "error") return "text-status-error";
  if (tone === "warning") return "text-status-warning";
  if (tone === "muted") return "text-muted-foreground";
  return "text-foreground";
}
</script>

<template>
  <!-- Unsupported provider -->
  <span
    v-if="cellState.kind === 'unsupported'"
    class="font-mono text-xs text-muted-foreground/45"
    data-quota-cell-state="unsupported"
  >
    <template v-if="!compact">—</template>
  </span>

  <!-- First-load skeleton -->
  <div
    v-else-if="cellState.kind === 'loading'"
    :class="compact ? 'inline-flex items-center gap-1.5' : 'space-y-1.5 py-0.5'"
    role="status"
    :aria-label="t('common.loading')"
    data-quota-cell-state="loading"
  >
    <Skeleton :class="compact ? 'h-4 w-16 rounded' : 'h-3.5 w-20'" />
    <Skeleton v-if="!compact" class="h-1.5 w-24 rounded-full" />
  </div>

  <!-- Compact pill for list view -->
  <button
    v-else-if="compact"
    type="button"
    class="inline-flex items-center gap-1.5 rounded-md border border-border/60 bg-muted/30 px-2 py-0.5 text-xs transition-colors hover:border-border hover:bg-muted/70 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
    :aria-label="t('providers.quotaInspectNamed', { name: provider.name })"
    :title="cellState.title"
    :data-quota-cell="provider.name"
    :data-quota-cell-state="cellState.kind"
    @click.stop="emit('open')"
  >
    <template v-if="cellState.kind === 'window'">
      <span class="font-mono text-[11px] text-muted-foreground">{{ cellState.windowTag }}</span>
      <span class="font-mono font-semibold tabular-nums text-foreground">
        {{ cellState.percentText }}
      </span>
      <span class="text-[11px] text-muted-foreground">{{ cellState.modeTag }}</span>
      <OctagonAlert
        v-if="cellState.tone === 'error'"
        class="size-3 shrink-0 text-status-error"
        aria-hidden="true"
      />
      <TriangleAlert
        v-else-if="cellState.tone === 'warning'"
        class="size-3 shrink-0 text-status-warning"
        aria-hidden="true"
      />
      <span
        v-if="cellState.extraCount > 0"
        class="font-mono text-[10px] tabular-nums text-muted-foreground"
      >
        {{ t("providers.quotaMoreWindows", { count: cellState.extraCount }) }}
      </span>
      <Clock
        v-if="cellState.stale"
        class="size-3 shrink-0 text-status-warning"
        aria-hidden="true"
      />
    </template>

    <template v-else-if="cellState.kind === 'balance'">
      <span class="font-mono font-semibold tabular-nums" :class="toneTextClass(cellState.tone)">
        {{ cellState.amountText }}
      </span>
      <span
        v-if="cellState.limitText"
        class="font-mono text-[11px] tabular-nums text-muted-foreground"
      >
        / {{ cellState.limitText }}
      </span>
      <span v-if="cellState.modeTag" class="text-[11px] text-muted-foreground">
        {{ cellState.modeTag }}
      </span>
      <Clock
        v-if="cellState.stale"
        class="size-3 shrink-0 text-status-warning"
        aria-hidden="true"
      />
    </template>

    <template v-else>
      <Link2
        v-if="cellState.tone === 'link'"
        class="size-3 shrink-0 text-primary-ink"
        aria-hidden="true"
      />
      <TriangleAlert
        v-else
        class="size-3 shrink-0"
        :class="cellState.tone === 'warning' ? 'text-status-warning' : 'text-muted-foreground'"
        aria-hidden="true"
      />
      <span
        class="font-medium"
        :class="
          cellState.tone === 'link'
            ? 'text-primary-ink'
            : cellState.tone === 'warning'
              ? 'text-status-warning'
              : 'text-muted-foreground'
        "
      >
        {{ cellState.label }}
      </span>
    </template>
  </button>

  <!-- Table cell (mirrors ApiKeySpendCell compact 2-line rhythm) -->
  <button
    v-else
    type="button"
    class="group/quota -mx-2 -my-1 flex w-full max-w-[192px] cursor-pointer flex-col gap-1 rounded-md px-2 py-1 text-left transition-colors hover:bg-muted/70 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
    :aria-label="t('providers.quotaInspectNamed', { name: provider.name })"
    :title="cellState.title"
    :data-quota-cell="provider.name"
    :data-quota-cell-state="cellState.kind"
    @click.stop="emit('open')"
  >
    <template v-if="cellState.kind === 'window'">
      <div class="flex w-full items-center justify-between gap-2">
        <span class="inline-flex min-w-0 items-baseline gap-1.5">
          <span class="shrink-0 font-mono text-[11px] text-muted-foreground">
            {{ cellState.windowTag }}
          </span>
          <span class="font-mono text-sm font-semibold tabular-nums text-foreground">
            {{ cellState.percentText }}
          </span>
          <span class="text-[11px] text-muted-foreground">{{ cellState.modeTag }}</span>
          <OctagonAlert
            v-if="cellState.tone === 'error'"
            class="size-3 shrink-0 self-center text-status-error"
            aria-hidden="true"
          />
          <TriangleAlert
            v-else-if="cellState.tone === 'warning'"
            class="size-3 shrink-0 self-center text-status-warning"
            aria-hidden="true"
          />
        </span>
        <span class="inline-flex shrink-0 items-center gap-1">
          <Clock
            v-if="cellState.stale"
            class="size-3 shrink-0 text-status-warning"
            aria-hidden="true"
          />
          <span
            v-if="cellState.extraCount > 0"
            class="rounded bg-muted/70 px-1 py-0 font-mono text-[10px] leading-4 tabular-nums text-muted-foreground"
          >
            {{ t("providers.quotaMoreWindows", { count: cellState.extraCount }) }}
          </span>
        </span>
      </div>
      <div class="flex w-full items-center gap-2">
        <BudgetMeter
          class="min-w-14 flex-1"
          :ratio="cellState.barRatio"
          :label="cellState.title"
          :value-text="`${cellState.percentText} ${cellState.modeTag}`"
          :mode="mode"
          :bar-class="cellState.barClass"
          :marker-ratio="cellState.markerRatio"
        />
        <span
          v-if="cellState.resetShort"
          class="inline-flex shrink-0 items-center gap-0.5 font-mono text-[11px] tabular-nums text-muted-foreground"
        >
          <Clock
            v-if="!cellState.stale"
            class="size-3 shrink-0 text-muted-foreground/55"
            aria-hidden="true"
          />
          {{ cellState.resetShort }}
        </span>
      </div>
    </template>

    <template v-else-if="cellState.kind === 'balance'">
      <div class="flex w-full items-baseline gap-1.5">
        <span
          class="shrink-0 font-mono text-sm font-semibold tabular-nums"
          :class="toneTextClass(cellState.tone)"
        >
          {{ cellState.amountText }}
        </span>
        <span
          v-if="cellState.limitText"
          class="shrink-0 font-mono text-[11px] tabular-nums text-muted-foreground"
        >
          / {{ cellState.limitText }}
        </span>
        <Clock
          v-if="cellState.stale"
          class="ml-auto size-3 shrink-0 text-status-warning"
          aria-hidden="true"
        />
      </div>
      <div v-if="cellState.barRatio !== null" class="flex w-full items-center gap-2">
        <BudgetMeter
          class="min-w-14 flex-1"
          :ratio="cellState.barRatio"
          :label="cellState.title"
          :value-text="cellState.amountText"
          :mode="mode"
          :bar-class="cellState.barClass"
        />
        <span v-if="cellState.modeTag" class="shrink-0 text-[11px] text-muted-foreground">
          {{ cellState.modeTag }}
        </span>
      </div>
      <span
        v-else-if="cellState.secondaryText"
        class="font-mono text-[11px] tabular-nums text-muted-foreground"
      >
        {{ cellState.secondaryText }}
      </span>
    </template>

    <template v-else>
      <span
        class="inline-flex items-center gap-1.5 text-xs font-medium"
        :class="
          cellState.tone === 'link'
            ? 'text-primary-ink'
            : cellState.tone === 'warning'
              ? 'text-status-warning'
              : 'text-muted-foreground'
        "
      >
        <Link2 v-if="cellState.tone === 'link'" class="size-3.5 shrink-0" aria-hidden="true" />
        <TriangleAlert v-else class="size-3.5 shrink-0" aria-hidden="true" />
        <span class="truncate">{{ cellState.label }}</span>
      </span>
    </template>
  </button>
</template>
