import { computed, ref, watch } from "vue";
import { isKnownTimezone } from "@/utils/clock";
import { overlappingWindowIndexes } from "@/utils/pricingTiers";
import type { ParameterOverridesConfig } from "@/types/parameterOverrides";
import type {
  ModelCapability,
  ModelCreate,
  ModelProviderMapping,
  ModelRead,
  ModelStatus,
} from "@/types/schemas";

/**
 * Form state for the model create/edit sheet: the draft model, capability
 * mapping, null-proxied optional fields, the nested provider-edit sheet, and
 * validation/payload building. Pure reactivity — no store, toast, or i18n —
 * so the whole form is unit-testable without mounting. The view owns dialog
 * visibility and the save/delete orchestration on top of this state.
 */

/** Fresh draft for the model sheet; openForCreate/openForEdit reseed it. */
export function emptyModelForm(): ModelCreate {
  return {
    name: "",
    providers: [],
    input_cost_per_1m: null,
    output_cost_per_1m: null,
    cached_read_cost_per_1m: null,
    cached_write_cost_per_1m: null,
    cached_write_long_cost_per_1m: null,
    audio_input_cost_per_1m: null,
    audio_output_cost_per_1m: null,
    image_input_cost_per_1m: null,
    reasoning_cost_per_1m: null,
    cost_per_image: null,
    audio_cost_per_minute: null,
    tts_cost_per_1m_chars: null,
    web_search_cost_per_1k: null,
    pricing_tiers: null,
    pricing_time_windows: null,
    service_tier_pricing: null,
    icon_url: null,
    parameter_overrides: null,
    auto_eligible: false,
    quality_tier: null,
    routing_assignments: null,
    routing_effort_by_tier: null,
    supports_tools: null,
    routing_capabilities: null,
    routing_benchmark_slug: null,
    supports_images: false,
    supports_audio_input: false,
    supports_video_input: false,
    supports_image_generation: false,
    supports_tts: false,
    supports_stt: false,
    supports_embedding: false,
    supports_rerank: false,
    supports_realtime: false,
    supports_systemone: false,
    attachment: false,
    reasoning: false,
    tool_call: false,
    structured_output: false,
    temperature: false,
    experimental: false,
    open_weights: false,
    status: null,
    family: null,
    knowledge: null,
    release_date: null,
    max_output_tokens: null,
    description: null,
    homepage_url: null,
    context_length: null,
  };
}

/** Tabs of the model editor sheet; validation errors carry their owning tab. */
export type ModelFormTab =
  "general" | "capabilities" | "pricing" | "routing" | "overrides" | "advanced";

export interface ModelFieldError {
  messageKey: string;
  tab: ModelFormTab;
  params?: Record<string, unknown>;
}

export type ModelFieldErrors = Record<string, ModelFieldError>;

/** Capability flags that filter smart routing or gate an endpoint. */
export const GATING_CAPABILITIES: readonly ModelCapability[] = [
  "vision",
  "audio_input",
  "video_input",
  "rerank",
  "realtime",
  "systemone",
];

/** Modality flags that label the catalog only; no endpoint is gated by them. */
export const CATALOG_ONLY_CAPABILITIES: readonly ModelCapability[] = [
  "image_generation",
  "tts",
  "stt",
  "embedding",
];

/** Token/unit rate fields on the base draft that the API constrains to >= 0. */
const NON_NEGATIVE_COST_FIELDS = [
  "input_cost_per_1m",
  "output_cost_per_1m",
  "cached_read_cost_per_1m",
  "cached_write_cost_per_1m",
  "cached_write_long_cost_per_1m",
  "audio_input_cost_per_1m",
  "audio_output_cost_per_1m",
  "image_input_cost_per_1m",
  "reasoning_cost_per_1m",
  "cost_per_image",
  "audio_cost_per_minute",
  "tts_cost_per_1m_chars",
  "web_search_cost_per_1k",
] as const;

/** Blank provider mapping row for the draft's providers list. */
function emptyProviderMapping(): ModelProviderMapping {
  return {
    provider_name: "",
    priority: 0,
    weight: 1,
    provider_model_name: "",
    input_cost_per_1m: null,
    output_cost_per_1m: null,
    cached_read_cost_per_1m: null,
    cached_write_cost_per_1m: null,
    cached_write_long_cost_per_1m: null,
    audio_input_cost_per_1m: null,
    audio_output_cost_per_1m: null,
    image_input_cost_per_1m: null,
    reasoning_cost_per_1m: null,
    cost_per_image: null,
    audio_cost_per_minute: null,
    tts_cost_per_1m_chars: null,
    web_search_cost_per_1k: null,
    pricing_tiers: null,
    pricing_time_windows: null,
    service_tier_pricing: null,
    parameter_overrides: {},
  };
}

/**
 * Backing boolean field per capability. Proxy-bound capabilities map to the
 * supports_* columns; informational capabilities share the models.dev name.
 */
const CAPABILITY_FIELD: Record<ModelCapability, string> = {
  vision: "supports_images",
  audio_input: "supports_audio_input",
  video_input: "supports_video_input",
  image_generation: "supports_image_generation",
  tts: "supports_tts",
  stt: "supports_stt",
  embedding: "supports_embedding",
  rerank: "supports_rerank",
  realtime: "supports_realtime",
  systemone: "supports_systemone",
  attachment: "attachment",
  reasoning: "reasoning",
  tool_call: "tool_call",
  structured_output: "structured_output",
  temperature: "temperature",
  open_weights: "open_weights",
  experimental: "experimental",
};

export function useModelForm() {
  const form = ref<ModelCreate>(emptyModelForm());
  const parameterOverrides = ref<ParameterOverridesConfig>({});

  function getCapability(cap: ModelCapability): boolean {
    return Boolean(form.value[CAPABILITY_FIELD[cap] as keyof ModelCreate]);
  }

  function setCapability(cap: ModelCapability, value: boolean) {
    (form.value as Record<string, unknown>)[CAPABILITY_FIELD[cap]] = value;
  }

  // ---- Nested provider-edit sheet ----

  const showProviderEditDialog = ref(false);
  const editingProviderIndex = ref<number | null>(null);
  const editingProviderData = ref<ModelProviderMapping>({
    provider_name: "",
    priority: 0,
    weight: 1,
    provider_model_name: "",
  });

  const addProvider = () => {
    form.value.providers.push(emptyProviderMapping());
  };

  const removeProvider = (index: number) => {
    form.value.providers.splice(index, 1);
  };

  const openProviderEditDialog = (index: number) => {
    editingProviderIndex.value = index;
    editingProviderData.value = { ...form.value.providers[index]! };
    showProviderEditDialog.value = true;
  };

  const saveProviderEdit = () => {
    if (editingProviderIndex.value !== null) {
      form.value.providers[editingProviderIndex.value] = { ...editingProviderData.value };
    }
    showProviderEditDialog.value = false;
    editingProviderIndex.value = null;
  };

  // ---- Cross-field rules ----

  /**
   * The routing profile is meaningless without auto-eligibility, and the server
   * never sees one on a model that is not eligible. Clearing it is also a seed
   * step: the watcher below fires a tick after `openForEdit` replaced the draft,
   * so a saved model carrying a stale tier (kept from when it was eligible)
   * would be normalized after the view snapshotted its draft — the sheet then
   * opened already "dirty" and its first Cancel asked to discard edits nobody
   * had made. `openForEdit` clears it synchronously for the same reason.
   */
  const clearRoutingProfile = () => {
    form.value.quality_tier = null;
    form.value.routing_assignments = null;
    form.value.routing_effort_by_tier = null;
    form.value.routing_capabilities = null;
    form.value.routing_benchmark_slug = null;
  };

  watch(
    () => form.value.auto_eligible,
    (val) => {
      if (!val) clearRoutingProfile();
    }
  );

  // ---- Null proxies for inputs that bind non-null strings ----

  // Textarea binds a non-null string; proxy null <-> empty for the description field.
  const descriptionModel = computed({
    get: () => form.value.description ?? "",
    set: (v: string) => {
      form.value.description = v || null;
    },
  });

  // Select uses a "none" sentinel; null otherwise.
  const statusModel = computed({
    get: () => form.value.status ?? "none",
    set: (v: string) => {
      form.value.status = v === "none" ? null : (v as ModelStatus);
    },
  });

  // Text inputs bind non-null strings; proxy null <-> empty for optional fields.
  const familyModel = computed({
    get: () => form.value.family ?? "",
    set: (v: string) => {
      form.value.family = v.trim() || null;
    },
  });
  const knowledgeModel = computed({
    get: () => form.value.knowledge ?? "",
    set: (v: string) => {
      form.value.knowledge = v || null;
    },
  });
  const releaseDateModel = computed({
    get: () => form.value.release_date ?? "",
    set: (v: string) => {
      form.value.release_date = v || null;
    },
  });

  // ---- Seeding ----

  /** Reset to a blank create draft with one empty provider row. */
  const openForCreate = () => {
    form.value = {
      ...emptyModelForm(),
      providers: [emptyProviderMapping()],
    };
    parameterOverrides.value = {};
  };

  /** Load an existing model into the draft for editing. */
  const openForEdit = (model: ModelRead) => {
    form.value = {
      ...emptyModelForm(),
      name: model.name,
      providers: model.providers?.length
        ? [...model.providers]
            .sort((a, b) => (b.priority || 0) - (a.priority || 0))
            .map((p) => ({
              provider_name: p.provider_name,
              priority: p.priority || 0,
              weight: p.weight ?? 1,
              provider_model_name: p.provider_model_name,
              input_cost_per_1m: p.input_cost_per_1m ?? null,
              output_cost_per_1m: p.output_cost_per_1m ?? null,
              cached_read_cost_per_1m: p.cached_read_cost_per_1m ?? null,
              cached_write_cost_per_1m: p.cached_write_cost_per_1m ?? null,
              cached_write_long_cost_per_1m: p.cached_write_long_cost_per_1m ?? null,
              audio_input_cost_per_1m: p.audio_input_cost_per_1m ?? null,
              audio_output_cost_per_1m: p.audio_output_cost_per_1m ?? null,
              image_input_cost_per_1m: p.image_input_cost_per_1m ?? null,
              reasoning_cost_per_1m: p.reasoning_cost_per_1m ?? null,
              cost_per_image: p.cost_per_image ?? null,
              audio_cost_per_minute: p.audio_cost_per_minute ?? null,
              tts_cost_per_1m_chars: p.tts_cost_per_1m_chars ?? null,
              web_search_cost_per_1k: p.web_search_cost_per_1k ?? null,
              pricing_tiers: p.pricing_tiers ?? null,
              pricing_time_windows: p.pricing_time_windows ?? null,
              service_tier_pricing: p.service_tier_pricing ?? null,
              parameter_overrides: p.parameter_overrides ?? {},
            }))
        : [],
      input_cost_per_1m: model.input_cost_per_1m,
      output_cost_per_1m: model.output_cost_per_1m,
      cached_read_cost_per_1m: model.cached_read_cost_per_1m ?? null,
      cached_write_cost_per_1m: model.cached_write_cost_per_1m ?? null,
      cached_write_long_cost_per_1m: model.cached_write_long_cost_per_1m ?? null,
      audio_input_cost_per_1m: model.audio_input_cost_per_1m ?? null,
      audio_output_cost_per_1m: model.audio_output_cost_per_1m ?? null,
      image_input_cost_per_1m: model.image_input_cost_per_1m ?? null,
      reasoning_cost_per_1m: model.reasoning_cost_per_1m ?? null,
      cost_per_image: model.cost_per_image ?? null,
      audio_cost_per_minute: model.audio_cost_per_minute ?? null,
      tts_cost_per_1m_chars: model.tts_cost_per_1m_chars ?? null,
      web_search_cost_per_1k: model.web_search_cost_per_1k ?? null,
      pricing_tiers: model.pricing_tiers ?? null,
      pricing_time_windows: model.pricing_time_windows ?? null,
      service_tier_pricing: model.service_tier_pricing ?? null,
      icon_url: model.icon_url,
      parameter_overrides: model.parameter_overrides ?? null,
      auto_eligible: model.auto_eligible ?? false,
      // Seeded normalized: see clearRoutingProfile.
      quality_tier: model.auto_eligible ? (model.quality_tier ?? null) : null,
      routing_effort_by_tier: model.auto_eligible ? (model.routing_effort_by_tier ?? null) : null,
      routing_capabilities: model.auto_eligible ? (model.routing_capabilities ?? null) : null,
      routing_benchmark_slug: model.auto_eligible ? (model.routing_benchmark_slug ?? null) : null,
      supports_tools: model.supports_tools ?? null,
      supports_images: model.supports_images ?? false,
      supports_audio_input: model.supports_audio_input ?? false,
      supports_video_input: model.supports_video_input ?? false,
      supports_image_generation: model.supports_image_generation ?? false,
      supports_tts: model.supports_tts ?? false,
      supports_stt: model.supports_stt ?? false,
      supports_embedding: model.supports_embedding ?? false,
      supports_rerank: model.supports_rerank ?? false,
      supports_realtime: model.supports_realtime ?? false,
      supports_systemone: model.supports_systemone ?? false,
      attachment: model.attachment ?? false,
      reasoning: model.reasoning ?? false,
      tool_call: model.tool_call ?? false,
      structured_output: model.structured_output ?? false,
      temperature: model.temperature ?? false,
      experimental: model.experimental ?? false,
      open_weights: model.open_weights ?? false,
      status: model.status ?? null,
      family: model.family ?? null,
      knowledge: model.knowledge ?? null,
      release_date: model.release_date ?? null,
      max_output_tokens: model.max_output_tokens ?? null,
      routing_assignments: model.auto_eligible ? (model.routing_assignments ?? null) : null,
      description: model.description ?? null,
      homepage_url: model.homepage_url ?? null,
      context_length: model.context_length ?? null,
    };
    parameterOverrides.value = model.parameter_overrides ?? {};
  };

  // ---- Validation & payload ----

  /**
   * Every failing rule keyed by field name, with its owning tab. Returning all
   * failures (not just the first) lets the sheet mark each invalid input inline
   * while still jumping to the first one.
   */
  function validate(): ModelFieldErrors {
    const errors: ModelFieldErrors = {};
    const draft = form.value;

    if (!draft.name.trim()) {
      errors.name = { messageKey: "models.nameRequired", tab: "general" };
    }
    if (draft.providers.length === 0) {
      errors.providers = { messageKey: "models.atLeastOneProvider", tab: "general" };
    }
    draft.providers.forEach((p, index) => {
      if (!p.provider_name) {
        errors[`providers.${index}.provider_name`] = {
          messageKey: "models.providerNameRequired",
          tab: "general",
        };
      }
      if (!p.provider_model_name?.trim()) {
        errors[`providers.${index}.provider_model_name`] = {
          messageKey: "models.providerModelNameRequired",
          tab: "general",
        };
      }
    });

    for (const field of NON_NEGATIVE_COST_FIELDS) {
      const value = draft[field];
      if (value != null && value < 0) {
        errors[field] = { messageKey: "models.costNonNegative", tab: "pricing" };
      }
    }

    const tiers = draft.pricing_tiers ?? [];
    const seenThresholds = new Set<number>();
    const duplicateThresholds = new Set<number>();
    for (const tier of tiers) {
      if (seenThresholds.has(tier.threshold)) duplicateThresholds.add(tier.threshold);
      seenThresholds.add(tier.threshold);
    }
    if (duplicateThresholds.size > 0) {
      errors.pricing_tiers = {
        messageKey: "models.pricingTiersDuplicate",
        tab: "pricing",
        params: { thresholds: [...duplicateThresholds].join(", ") },
      };
    }

    const windows = draft.pricing_time_windows ?? [];
    if (windows.length > 0) {
      if (windows.some((w) => !isKnownTimezone(w.timezone ?? "UTC"))) {
        errors.pricing_time_windows = {
          messageKey: "models.pricingWindowUnknownTimezone",
          tab: "pricing",
        };
      } else if (overlappingWindowIndexes(windows).size > 0) {
        errors.pricing_time_windows = {
          messageKey: "models.pricingWindowsOverlap",
          tab: "pricing",
        };
      }
    }

    const benchmarkSlug = draft.routing_benchmark_slug?.trim() ?? "";
    if (benchmarkSlug && (benchmarkSlug.length > 200 || /\s/.test(benchmarkSlug))) {
      errors.routing_benchmark_slug = {
        messageKey: "models.routingBenchmarkSlugInvalid",
        tab: "routing",
      };
    }

    for (const [key, score] of Object.entries(draft.routing_capabilities ?? {})) {
      if (typeof score === "number" && !(score >= 0 && score <= 1)) {
        errors.routing_capabilities = {
          messageKey: "models.routingPriorOutOfRange",
          tab: "routing",
          params: { domain: key },
        };
        break;
      }
    }

    const homepage = draft.homepage_url?.trim() ?? "";
    if (homepage && !/^https?:\/\//i.test(homepage)) {
      errors.homepage_url = {
        messageKey: "models.homepageUrlInvalid",
        tab: "advanced",
      };
    }
    if (draft.context_length != null && draft.context_length < 0) {
      errors.context_length = { messageKey: "models.limitNonNegative", tab: "advanced" };
    }
    if (draft.max_output_tokens != null && draft.max_output_tokens < 0) {
      errors.max_output_tokens = { messageKey: "models.limitNonNegative", tab: "advanced" };
    }

    return errors;
  }

  /**
   * Submission payload for both create and update. Normalizes the name
   * (trimmed), clears the routing profile when the model is not
   * auto-eligible, and strips provider rows down to the persisted fields.
   */
  function buildPayload(): ModelCreate {
    const data = { ...form.value, name: form.value.name.trim() };
    if (!data.auto_eligible) {
      data.quality_tier = null;
      data.routing_assignments = null;
      data.routing_effort_by_tier = null;
      data.routing_capabilities = null;
      data.routing_benchmark_slug = null;
    }
    data.routing_benchmark_slug = data.routing_benchmark_slug?.trim() || null;
    return {
      ...data,
      quality_tier: data.quality_tier || null,
      status: data.status || null,
      providers: data.providers.map((p) => ({
        provider_name: p.provider_name,
        priority: p.priority,
        weight: p.weight ?? 1,
        provider_model_name: p.provider_model_name,
        input_cost_per_1m: p.input_cost_per_1m ?? null,
        output_cost_per_1m: p.output_cost_per_1m ?? null,
        cached_read_cost_per_1m: p.cached_read_cost_per_1m ?? null,
        cached_write_cost_per_1m: p.cached_write_cost_per_1m ?? null,
        cached_write_long_cost_per_1m: p.cached_write_long_cost_per_1m ?? null,
        audio_input_cost_per_1m: p.audio_input_cost_per_1m ?? null,
        audio_output_cost_per_1m: p.audio_output_cost_per_1m ?? null,
        image_input_cost_per_1m: p.image_input_cost_per_1m ?? null,
        reasoning_cost_per_1m: p.reasoning_cost_per_1m ?? null,
        cost_per_image: p.cost_per_image ?? null,
        audio_cost_per_minute: p.audio_cost_per_minute ?? null,
        tts_cost_per_1m_chars: p.tts_cost_per_1m_chars ?? null,
        web_search_cost_per_1k: p.web_search_cost_per_1k ?? null,
        pricing_tiers: p.pricing_tiers ?? null,
        pricing_time_windows: p.pricing_time_windows ?? null,
        service_tier_pricing: p.service_tier_pricing ?? null,
        parameter_overrides: p.parameter_overrides ?? {},
      })),
      parameter_overrides:
        Object.keys(parameterOverrides.value).length > 0 ? parameterOverrides.value : null,
    };
  }

  return {
    form,
    parameterOverrides,
    getCapability,
    setCapability,
    showProviderEditDialog,
    editingProviderIndex,
    editingProviderData,
    addProvider,
    removeProvider,
    openProviderEditDialog,
    saveProviderEdit,
    descriptionModel,
    statusModel,
    familyModel,
    knowledgeModel,
    releaseDateModel,
    openForCreate,
    openForEdit,
    validate,
    buildPayload,
  };
}
