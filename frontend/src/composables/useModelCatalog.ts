import { useStorage } from "@vueuse/core";
import { computed, ref, watch, type ComputedRef, type Ref } from "vue";
import { useI18n } from "vue-i18n";
import { toast } from "vue-sonner";
import { catalogApi } from "@/services/api/catalog";
import { chatApi } from "@/services/api/chat";
import { useAuthStore } from "@/stores/auth";
import { useModelStore } from "@/stores/models";
import { getErrorMessage } from "@/utils/error";
import type { ModelCapability } from "@/types/schemas";

/** A model as the playground pickers show it: id plus provider for its icon. */
export interface CatalogModel {
  id: string;
  provider: string;
}

interface ModelCatalogOptions {
  /** localStorage key holding this picker's last selection. */
  storageKey: string;
  /** i18n namespace holding the retryModels/noModelsAvailable copy. */
  namespace: "chat" | "images";
  /**
   * Restrict the list to models carrying this capability.
   *
   * The plain `/v1/models` list knows nothing about what a model can do, so a
   * picker that needs a specific capability (the Images playground needs a
   * model that can generate images) has to read the catalog, which derives
   * capabilities from the model configuration.
   */
  capability?: ModelCapability;
  /**
   * Copy for "the list is empty because nothing matches", which differs from
   * the generic no-models message when a capability filter is in play.
   */
  emptyLabelKey?: string;
}

export interface ModelCatalog {
  models: Ref<CatalogModel[]>;
  selectedModel: Ref<string | null>;
  isLoadingModels: Ref<boolean>;
  /** Why the list is missing, if it is. An empty catalog is not a failure. */
  modelsError: Ref<string | null>;
  /** Placeholder copy: failed load vs. empty catalog. Both states are retryable. */
  modelsPlaceholderLabel: ComputedRef<string>;
  /** Loads `/v1/models`, reporting success so callers can stay silent or not. */
  loadModels: () => Promise<boolean>;
  /** User-initiated retry — same load, but failure is reported out loud. */
  refreshModels: () => Promise<void>;
}

/**
 * The `/v1/models` catalog shared by the Chat and Images model pickers.
 *
 * A failed load keeps whatever is already on screen, records why, and leaves
 * the picker able to retry in place. The catalog also reloads itself when the
 * model config store updates (it supplies provider names for models that omit
 * them).
 */
export function useModelCatalog(options: ModelCatalogOptions): ModelCatalog {
  const { t } = useI18n();
  const authStore = useAuthStore();
  const modelStore = useModelStore();

  const models = ref<CatalogModel[]>([]);
  // Persisted selection; `useStorage` writes through and keeps other tabs in sync.
  const selectedModel = useStorage<string | null>(options.storageKey, null);
  const isLoadingModels = ref(false);
  const modelsError = ref<string | null>(null);
  /** Ticket of the newest in-flight call; an older caller must not write. */
  let requestTicket = 0;

  /** Provider name from the model config, for models that omit it. */
  const providerFromConfig = (id: string): string =>
    modelStore.models.find((cm) => cm.name === id)?.providers?.[0]?.provider_name || "";

  const loadModels = async (): Promise<boolean> => {
    // A 401 teardown clears the model store while these views stay alive in
    // KeepAlive; reloading from that store reset would loop through the same
    // gate that just rejected the session.
    if (!authStore.isAuthenticated) return false;
    const ticket = ++requestTicket;
    isLoadingModels.value = true;
    modelsError.value = null;
    try {
      if (options.capability) {
        // The catalog derives capabilities from the model configuration, so it
        // is the only list that can say which models can actually do the job.
        const entries = await catalogApi.getModels();
        if (ticket !== requestTicket) return false;

        models.value = entries
          .filter((entry) => entry.capabilities?.includes(options.capability!))
          .map((entry) => ({
            id: entry.name,
            provider: entry.provider_names[0] || providerFromConfig(entry.name),
          }));
      } else {
        const res = await chatApi.getModels();
        if (ticket !== requestTicket) return false;

        models.value = (res.data ?? []).map((m) => ({
          id: m.id,
          provider: m.provider || providerFromConfig(m.id),
        }));
      }

      // Restore the saved model when it still exists, otherwise take the first.
      const saved = selectedModel.value;
      selectedModel.value =
        saved && models.value.some((m) => m.id === saved) ? saved : (models.value[0]?.id ?? null);
      return true;
    } catch (error) {
      if (ticket !== requestTicket) return false;
      console.error("Failed to load models:", error);
      modelsError.value = getErrorMessage(error);
      // A failed refresh must not take a working selector away from a user who
      // is mid-conversation: keep the list already on screen and only clear the
      // selection when there is nothing left to select.
      if (models.value.length === 0) selectedModel.value = null;
      return false;
    } finally {
      if (ticket === requestTicket) isLoadingModels.value = false;
    }
  };

  const refreshModels = async () => {
    if (!authStore.isAuthenticated || isLoadingModels.value) return;
    if (!(await loadModels())) {
      toast.error(t(`${options.namespace}.modelsLoadFailed`), {
        description: modelsError.value ?? undefined,
      });
    }
  };

  watch(
    () => modelStore.models,
    () => void loadModels()
  );

  watch(
    () => authStore.isAuthenticated,
    (authenticated) => {
      if (authenticated) return;
      // Drop the previous session's catalog and invalidate any in-flight load
      // before the next login reuses this kept-alive picker.
      requestTicket++;
      models.value = [];
      selectedModel.value = null;
      modelsError.value = null;
      isLoadingModels.value = false;
    }
  );

  /** Header placeholder copy: why the picker is not there. */
  const modelsPlaceholderLabel = computed(() =>
    modelsError.value
      ? t(`${options.namespace}.retryModels`)
      : options.emptyLabelKey
        ? t(options.emptyLabelKey)
        : t(`${options.namespace}.noModelsAvailable`)
  );

  return {
    models,
    selectedModel,
    isLoadingModels,
    modelsError,
    modelsPlaceholderLabel,
    loadModels,
    refreshModels,
  };
}
