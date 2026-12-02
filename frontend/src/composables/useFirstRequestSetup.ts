import { computed, ref, type ComputedRef, type Ref } from "vue";
import { apiKeysApi } from "@/services/api/apiKeys";
import { configApi } from "@/services/api/config";
import { logsApi } from "@/services/api/logs";
import { getErrorMessage } from "@/utils/error";

/**
 * Facts behind the Usage page's first-run checklist.
 *
 * "Never configured" and "no traffic in this range" used to look identical —
 * the dashboard showed the same six zeroes. The gate is the lifetime count of
 * endpoint logs: once the proxy has answered anything, the checklist retires
 * and the dashboard (including its own empty-range state) takes over.
 */
export interface FirstRequestSetup {
  loading: Ref<boolean>;
  error: Ref<string | null>;
  /** The first load has resolved; `needsSetup` is meaningful only after it. */
  checked: Ref<boolean>;
  providers: Ref<number>;
  models: Ref<number>;
  apiKeys: Ref<number>;
  endpointRequests: Ref<number>;
  /** A mapped model name, used by the sample request. */
  sampleModel: Ref<string | null>;
  /** No endpoint request has ever been logged. */
  needsSetup: ComputedRef<boolean>;
  refresh: () => Promise<void>;
}

export function useFirstRequestSetup(): FirstRequestSetup {
  const loading = ref(false);
  const error = ref<string | null>(null);
  const checked = ref(false);
  const providers = ref(0);
  const models = ref(0);
  const apiKeys = ref(0);
  const endpointRequests = ref(0);
  const sampleModel = ref<string | null>(null);

  /** One ticket per load so a slow earlier refresh cannot repaint newer facts. */
  let ticket = 0;

  async function refresh(): Promise<void> {
    const current = ++ticket;
    loading.value = true;
    error.value = null;
    try {
      // The lifetime request count decides whether the checklist is needed at
      // all. Fetch it first: an instance that has answered traffic should not
      // pay for three config lists on every dashboard visit.
      const stats = await logsApi.getLogStats({ log_type: "endpoint" });
      if (current !== ticket) return;
      endpointRequests.value = stats.total ?? 0;
      if (endpointRequests.value > 0) {
        checked.value = true;
        return;
      }

      const [providerList, modelList, keyList] = await Promise.all([
        configApi.getProviders(),
        configApi.getModels(),
        apiKeysApi.getApiKeys(),
      ]);
      if (current !== ticket) return;

      providers.value = providerList.length;
      // A model without a provider mapping cannot route, so it does not
      // complete the step on its own.
      const mapped = modelList.filter((model) => model.providers.length > 0);
      models.value = mapped.length;
      sampleModel.value = mapped[0]?.name ?? null;
      apiKeys.value = keyList.filter((key) => key.is_active).length;
      checked.value = true;
    } catch (e) {
      if (current !== ticket) return;
      error.value = getErrorMessage(e);
    } finally {
      if (current === ticket) loading.value = false;
    }
  }

  return {
    loading,
    error,
    checked,
    providers,
    models,
    apiKeys,
    endpointRequests,
    sampleModel,
    needsSetup: computed(() => checked.value && endpointRequests.value === 0),
    refresh,
  };
}
