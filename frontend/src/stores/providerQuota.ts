import { ref } from "vue";
import { defineStore } from "pinia";
import { STORAGE_KEYS } from "@/constants/storageKeys";
import { configApi } from "@/services/api/config";
import type { ProviderQuotaRead } from "@/types/schemas";
import { getErrorMessage } from "@/utils/error";

export type QuotaDisplayMode = "used" | "remaining";

function readStoredDisplayMode(): QuotaDisplayMode {
  try {
    return localStorage.getItem(STORAGE_KEYS.QUOTA_DISPLAY_MODE) === "used" ? "used" : "remaining";
  } catch {
    return "remaining";
  }
}

/**
 * Shared provider quota/balance cache for the Providers table, list items,
 * detail dialog, and provider edit sheet. Deduplicates concurrent requests per
 * provider name and keeps every surface showing the same snapshot.
 */
export const useProviderQuotaStore = defineStore("providerQuota", () => {
  const quotaByProvider = ref<Record<string, ProviderQuotaRead | null>>({});
  const loadingByProvider = ref<Record<string, boolean>>({});
  const errorByProvider = ref<Record<string, string>>({});
  const displayMode = ref<QuotaDisplayMode>(readStoredDisplayMode());
  const inflight = new Map<string, Promise<ProviderQuotaRead | null>>();

  function setDisplayMode(mode: QuotaDisplayMode) {
    displayMode.value = mode;
    try {
      localStorage.setItem(STORAGE_KEYS.QUOTA_DISPLAY_MODE, mode);
    } catch {
      // Storage unavailable (private mode/quota): keep the in-memory preference.
    }
  }

  function getQuota(name: string): ProviderQuotaRead | null {
    return quotaByProvider.value[name] ?? null;
  }

  function isLoading(name: string): boolean {
    return loadingByProvider.value[name] === true;
  }

  async function fetchQuota(
    name: string,
    options: { force?: boolean; silent?: boolean } = {}
  ): Promise<ProviderQuotaRead | null> {
    const existing = inflight.get(name);
    if (existing && !options.force) return existing;

    const promise = (async () => {
      loadingByProvider.value[name] = true;
      if (!options.silent) errorByProvider.value[name] = "";
      try {
        const result = options.force
          ? await configApi.refreshProviderQuota(name)
          : await configApi.getProviderQuota(name, false);
        quotaByProvider.value[name] = result;
        errorByProvider.value[name] = "";
        return result;
      } catch (error) {
        if (!options.silent) {
          errorByProvider.value[name] = getErrorMessage(error) || String(error ?? "");
        }
        return quotaByProvider.value[name] ?? null;
      } finally {
        loadingByProvider.value[name] = false;
        inflight.delete(name);
      }
    })();

    inflight.set(name, promise);
    return promise;
  }

  function clearQuota(name?: string) {
    if (name === undefined) {
      quotaByProvider.value = {};
      loadingByProvider.value = {};
      errorByProvider.value = {};
      inflight.clear();
      return;
    }
    delete quotaByProvider.value[name];
    delete loadingByProvider.value[name];
    delete errorByProvider.value[name];
  }

  function reset() {
    clearQuota();
  }

  return {
    quotaByProvider,
    loadingByProvider,
    errorByProvider,
    displayMode,
    setDisplayMode,
    getQuota,
    isLoading,
    fetchQuota,
    clearQuota,
    reset,
  };
});
