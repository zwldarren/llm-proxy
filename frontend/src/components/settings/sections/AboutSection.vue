<script setup lang="ts">
import { computed, onMounted, ref } from "vue";
import { useI18n } from "vue-i18n";
import { toast } from "vue-sonner";
import { ArrowUpRight, RefreshCw } from "@lucide/vue";
import { SettingsItem, SettingsSection } from "@/components/settings";
import StatusBadge from "@/components/common/StatusBadge.vue";
import { Button } from "@/components/ui/button";
import { useSystemStore } from "@/stores/system";

const RELEASES_URL = "https://github.com/zwldarren/llm-proxy/releases";

const { t, locale } = useI18n();
const systemStore = useSystemStore();

const checking = ref(false);
/** Set when a manual check throws or the backend reports check_failed. */
const checkError = ref(false);

const info = computed(() => systemStore.info);

interface ParsedVersion {
  core: [number, number, number];
  prerelease: string[] | null;
  gitCommits: number | null;
}

function parseVersion(value: string): ParsedVersion | null {
  const match = value.trim().match(/^v?(\d+)\.(\d+)\.(\d+)(?:-([^+]+))?(?:\+.*)?$/i);
  if (!match) return null;
  const suffix = match[4] ?? null;
  const gitMatch = suffix?.match(/^(\d+)-g[0-9a-f]+$/i);
  return {
    core: [Number(match[1]), Number(match[2]), Number(match[3])],
    prerelease: suffix && !gitMatch ? suffix.split(".") : null,
    gitCommits: gitMatch ? Number(gitMatch[1]) : null,
  };
}

/** Compare release versions plus git-describe builds (`-N-gHASH` is N commits past the tag). */
function compareVersions(a: string, b: string): number | null {
  const left = parseVersion(a);
  const right = parseVersion(b);
  if (!left || !right) return null;
  for (let i = 0; i < 3; i++) {
    if (left.core[i] !== right.core[i]) return left.core[i]! - right.core[i]!;
  }
  if (left.gitCommits !== null || right.gitCommits !== null) {
    const delta = (left.gitCommits ?? 0) - (right.gitCommits ?? 0);
    if (delta !== 0) return delta > 0 ? 1 : -1;
  }
  if (left.prerelease === null || right.prerelease === null) {
    if (left.prerelease === right.prerelease) return 0;
    return left.prerelease === null ? 1 : -1;
  }
  for (let i = 0; i < Math.max(left.prerelease.length, right.prerelease.length); i++) {
    const l = left.prerelease[i];
    const r = right.prerelease[i];
    if (l === r) continue;
    if (l === undefined) return -1;
    if (r === undefined) return 1;
    const ln = Number(l);
    const rn = Number(r);
    if (Number.isInteger(ln) && Number.isInteger(rn)) return ln - rn;
    if (Number.isInteger(ln)) return -1;
    if (Number.isInteger(rn)) return 1;
    return l.localeCompare(r);
  }
  return 0;
}

function displayVersion(value: string): string {
  return value.replace(/^v/i, "");
}

const updateStatus = computed(() => {
  const current = info.value?.version;
  const latest = info.value?.latest_version;
  const comparison = current && latest ? compareVersions(current, latest) : null;
  if (comparison !== null && comparison > 0) {
    return { variant: "success" as const, label: t("about.aheadOfLatest") };
  }
  if (latest && (comparison === null ? info.value?.update_available : comparison < 0)) {
    return {
      variant: "warning" as const,
      label: t("about.updateAvailableBadge", { version: displayVersion(latest) }),
    };
  }
  return {
    variant: (comparison === null ? "unknown" : "success") as "success" | "unknown",
    label: t("about.upToDateBadge"),
  };
});

const lastChecked = computed(() => {
  const checkedAt = info.value?.checked_at;
  if (!checkedAt) return null;
  const date = new Date(checkedAt);
  if (Number.isNaN(date.getTime())) return null;
  return date.toLocaleString(locale.value);
});

// The store dedupes against AppLayout's app-load fetch; this only re-fetches
// when that earlier call failed (info still null).
onMounted(() => {
  systemStore.fetchSystemInfo().catch(() => {});
});

async function checkForUpdates() {
  if (checking.value) return;
  checking.value = true;
  checkError.value = false;
  try {
    const result = await systemStore.fetchSystemInfo(true);
    const comparison = result.latest_version
      ? compareVersions(result.version, result.latest_version)
      : null;
    if (result.check_failed) {
      // The upstream check could not be performed — inline message + retry.
      checkError.value = true;
    } else if (comparison !== null && comparison > 0) {
      toast.success(t("about.aheadOfLatest"));
    } else if (result.update_available && result.latest_version) {
      toast.success(
        t("about.updateAvailableBadge", { version: displayVersion(result.latest_version) })
      );
    } else {
      toast.success(t("about.upToDateBadge"));
    }
  } catch {
    checkError.value = true;
  } finally {
    checking.value = false;
  }
}
</script>

<template>
  <SettingsSection :title="t('about.title')" :description="t('about.description')">
    <SettingsItem :title="t('about.currentVersion')">
      <template #action>
        <a
          v-if="info"
          :href="RELEASES_URL"
          target="_blank"
          rel="noopener noreferrer"
          :aria-label="t('about.viewReleasesForVersion', { version: info.version })"
          class="inline-flex items-center gap-1 text-sm text-muted-foreground transition-colors duration-200 hover:text-foreground"
        >
          <span class="text-data">v{{ displayVersion(info.version) }}</span>
          <ArrowUpRight class="size-3.5" aria-hidden="true" />
        </a>
        <span v-else class="text-data text-sm">—</span>
      </template>
    </SettingsItem>

    <SettingsItem v-if="info?.latest_version" :title="t('about.latestVersion')">
      <template #action>
        <a
          :href="RELEASES_URL"
          target="_blank"
          rel="noopener noreferrer"
          :aria-label="t('about.viewReleasesForVersion', { version: info.latest_version })"
          class="inline-flex items-center gap-1 text-sm text-muted-foreground transition-colors duration-200 hover:text-foreground"
        >
          <span class="text-data">v{{ displayVersion(info.latest_version) }}</span>
          <ArrowUpRight class="size-3.5" aria-hidden="true" />
        </a>
      </template>
    </SettingsItem>

    <SettingsItem :title="t('about.status')">
      <template #action>
        <StatusBadge variant="status" :status="updateStatus.variant">
          {{ updateStatus.label }}
        </StatusBadge>
      </template>
    </SettingsItem>

    <SettingsItem v-if="lastChecked" :title="t('about.lastChecked')">
      <template #action>
        <span class="text-data text-xs text-muted-foreground">{{ lastChecked }}</span>
      </template>
    </SettingsItem>

    <SettingsItem
      v-if="info?.update_check_enabled"
      :title="t('about.checkForUpdates')"
      :description="t('about.checkForUpdatesDescription')"
      :error="checkError ? t('about.checkFailed') : null"
      error-live
    >
      <template #action>
        <Button
          variant="outline"
          size="sm"
          class="h-auto min-h-9 max-w-full whitespace-normal py-2 text-center max-sm:min-h-11"
          :disabled="checking"
          @click="checkForUpdates"
        >
          <RefreshCw :class="['size-3.5', checking && 'animate-spin']" aria-hidden="true" />
          {{
            checking
              ? t("about.checking")
              : checkError
                ? t("about.retry")
                : t("about.checkForUpdates")
          }}
        </Button>
      </template>
    </SettingsItem>

    <SettingsItem
      v-else-if="info"
      :title="t('about.checkForUpdates')"
      :description="t('about.updateChecksDisabled')"
    />
  </SettingsSection>
</template>
