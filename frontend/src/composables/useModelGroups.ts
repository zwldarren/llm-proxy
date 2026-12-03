import { computed, ref, toValue, watch, type MaybeRefOrGetter } from "vue";
import { STORAGE_KEYS } from "@/constants/storageKeys";
import { brandIcon, providerIcon, resolveBrand, type BrandIcon } from "@/utils/icons";
import type { ModelRead, ProviderRead } from "@/types/schemas";

export type ModelGroupMode = "provider" | "brand" | "none";

export interface ModelGroup {
  /** Stable unique key for collapse state and Vue keys. */
  key: string;
  /** Human-readable group title (or null when using a localized fallback key). */
  label: string;
  /** Fallback i18n key for catch-all groups ("Unassigned", "Other"). */
  fallbackLabelKey?: string;
  /** Resolved brand/provider icon for the group header, if available. */
  icon: BrandIcon | null;
  /** Models in this group, preserving the incoming sort order. */
  models: ModelRead[];
}

const VALID_MODES = new Set<ModelGroupMode>(["provider", "brand", "none"]);

const BRAND_DISPLAY_NAMES: Record<string, string> = {
  ai2: "AI2",
  anthropic: "Anthropic",
  aws: "AWS",
  baichuan: "Baichuan",
  baidu: "Baidu",
  bytedance: "ByteDance",
  claude: "Claude",
  cloudflare: "Cloudflare",
  cohere: "Cohere",
  deepseek: "DeepSeek",
  doubao: "Doubao",
  gemini: "Gemini",
  google: "Google",
  grok: "Grok",
  huggingface: "Hugging Face",
  hunyuan: "Hunyuan",
  kimi: "Kimi",
  meta: "Meta",
  microsoft: "Microsoft",
  minimax: "MiniMax",
  mistral: "Mistral",
  moonshot: "Moonshot",
  nvidia: "NVIDIA",
  ollama: "Ollama",
  openai: "OpenAI",
  openrouter: "OpenRouter",
  perplexity: "Perplexity",
  qwen: "Qwen",
  stepfun: "StepFun",
  xai: "xAI",
  xiaomimimo: "Xiaomi MiMo",
  yi: "01.AI",
  zai: "Zhipu GLM",
};

function readStoredGroupMode(): ModelGroupMode {
  try {
    const raw = localStorage.getItem(STORAGE_KEYS.MODELS_GROUP_BY);
    if (raw && VALID_MODES.has(raw as ModelGroupMode)) {
      return raw as ModelGroupMode;
    }
  } catch {
    // Ignore storage errors (private mode / restricted environments).
  }
  return "provider";
}

function formatBrandLabel(slug: string): string {
  const known = BRAND_DISPLAY_NAMES[slug.toLowerCase()];
  if (known) return known;
  return slug
    .split(/[-_]+/)
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");
}

function resolveModelBrandKey(model: ModelRead): { key: string; brandSlug: string | null } {
  const fromName = resolveBrand(model.name);
  if (fromName) return { key: fromName, brandSlug: fromName };

  if (model.family?.trim()) {
    const fromFamily = resolveBrand(model.family);
    if (fromFamily) return { key: fromFamily, brandSlug: fromFamily };
    return { key: model.family.trim().toLowerCase(), brandSlug: null };
  }

  // Respect explicit org/model identifiers even when the org isn't in the icon catalog.
  const slashIdx = model.name.indexOf("/");
  if (slashIdx > 0) {
    const org = model.name.slice(0, slashIdx).trim().toLowerCase();
    if (org) return { key: org, brandSlug: null };
  }

  return { key: "__other__", brandSlug: null };
}

export interface UseModelGroupsOptions {
  models: MaybeRefOrGetter<ModelRead[]>;
  providers?: MaybeRefOrGetter<ProviderRead[]>;
  selectedProviderFilter?: MaybeRefOrGetter<string>;
  searchQuery?: MaybeRefOrGetter<string>;
}

/**
 * Collapsible grouping state for the admin Models page.
 *
 * Supports three modes:
 * - `provider` (default): groups models under each configured upstream provider
 * - `brand`: groups models by resolved brand / model family
 * - `none`: flat list
 *
 * Groups auto-expand while a search query is active so matches are never hidden
 * inside a collapsed section.
 */
export function useModelGroups(options: UseModelGroupsOptions) {
  const groupMode = ref<ModelGroupMode>(readStoredGroupMode());
  const collapsedGroups = ref<Set<string>>(new Set());

  watch(groupMode, (mode) => {
    try {
      localStorage.setItem(STORAGE_KEYS.MODELS_GROUP_BY, mode);
    } catch {
      // Ignore storage errors.
    }
    // Reset collapse state when switching grouping dimension.
    collapsedGroups.value = new Set();
  });

  const providerLookup = computed(() => {
    const map = new Map<string, ProviderRead>();
    for (const p of toValue(options.providers) ?? []) {
      map.set(p.name, p);
    }
    return map;
  });

  const isSearchActive = computed(() => Boolean(toValue(options.searchQuery)?.trim()));

  const groups = computed<ModelGroup[]>(() => {
    const items = toValue(options.models);
    if (groupMode.value === "none") return [];

    if (groupMode.value === "provider") {
      const activeProvider = toValue(options.selectedProviderFilter) || "";
      const bucketMap = new Map<string, ModelRead[]>();

      for (const model of items) {
        const mappedProviders = model.providers ?? [];
        if (mappedProviders.length === 0) {
          const list = bucketMap.get("__unassigned__") ?? [];
          list.push(model);
          bucketMap.set("__unassigned__", list);
          continue;
        }

        const seenForModel = new Set<string>();
        for (const mapping of mappedProviders) {
          const pName = mapping.provider_name;
          if (activeProvider && pName !== activeProvider) continue;
          if (seenForModel.has(pName)) continue;
          seenForModel.add(pName);

          const list = bucketMap.get(pName) ?? [];
          list.push(model);
          bucketMap.set(pName, list);
        }
      }

      const keys = Array.from(bucketMap.keys()).sort((a, b) => {
        if (a === "__unassigned__") return 1;
        if (b === "__unassigned__") return -1;
        return a.localeCompare(b);
      });

      return keys.map((key) => {
        if (key === "__unassigned__") {
          return {
            key,
            label: "",
            fallbackLabelKey: "models.groups.unassigned",
            icon: null,
            models: bucketMap.get(key) ?? [],
          };
        }
        const provider = providerLookup.value.get(key);
        return {
          key: `provider:${key}`,
          label: key,
          icon: providerIcon({
            type: provider?.type,
            name: key,
            iconUrl: provider?.icon_url,
          }),
          models: bucketMap.get(key) ?? [],
        };
      });
    }

    // groupMode === "brand"
    const bucketMap = new Map<string, { brandSlug: string | null; models: ModelRead[] }>();
    for (const model of items) {
      const { key, brandSlug } = resolveModelBrandKey(model);
      const entry = bucketMap.get(key);
      if (entry) {
        entry.models.push(model);
      } else {
        bucketMap.set(key, { brandSlug, models: [model] });
      }
    }

    const keys = Array.from(bucketMap.keys()).sort((a, b) => {
      if (a === "__other__") return 1;
      if (b === "__other__") return -1;
      return formatBrandLabel(a).localeCompare(formatBrandLabel(b));
    });

    return keys.map((key) => {
      const entry = bucketMap.get(key)!;
      if (key === "__other__") {
        return {
          key: "brand:__other__",
          label: "",
          fallbackLabelKey: "models.groups.other",
          icon: null,
          models: entry.models,
        };
      }
      return {
        key: `brand:${key}`,
        label: formatBrandLabel(key),
        icon: entry.brandSlug ? brandIcon(entry.brandSlug) : null,
        models: entry.models,
      };
    });
  });

  const isGrouped = computed(() => groupMode.value !== "none");

  function isGroupCollapsed(key: string): boolean {
    if (isSearchActive.value) return false;
    return collapsedGroups.value.has(key);
  }

  function toggleGroup(key: string) {
    const next = new Set(collapsedGroups.value);
    if (next.has(key)) next.delete(key);
    else next.add(key);
    collapsedGroups.value = next;
  }

  function expandAllGroups() {
    collapsedGroups.value = new Set();
  }

  function collapseAllGroups() {
    collapsedGroups.value = new Set(groups.value.map((g) => g.key));
  }

  const allGroupsCollapsed = computed(
    () =>
      groups.value.length > 0 &&
      !isSearchActive.value &&
      groups.value.every((g) => collapsedGroups.value.has(g.key))
  );

  return {
    groupMode,
    isGrouped,
    groups,
    isGroupCollapsed,
    toggleGroup,
    expandAllGroups,
    collapseAllGroups,
    allGroupsCollapsed,
  };
}
