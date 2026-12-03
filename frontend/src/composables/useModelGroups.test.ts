import { beforeEach, describe, expect, it } from "vitest";
import { nextTick, ref } from "vue";
import { STORAGE_KEYS } from "@/constants/storageKeys";
import { useModelGroups } from "./useModelGroups";
import { useModelSelection } from "./useModelSelection";
import type { ModelRead, ProviderRead } from "@/types/schemas";

function makeModel(
  name: string,
  providers: string[] = ["openai"],
  overrides: Partial<ModelRead> = {}
): ModelRead {
  return {
    id: Math.floor(Math.random() * 10000),
    name,
    providers: providers.map((p, idx) => ({
      provider_name: p,
      provider_model_name: name,
      priority: providers.length - idx,
    })),
    ...overrides,
  };
}

describe("useModelGroups", () => {
  beforeEach(() => {
    localStorage.clear();
  });

  it("defaults to grouping by provider and places multi-provider models under each provider", () => {
    const models = ref([
      makeModel("gpt-4o", ["openai", "openrouter"]),
      makeModel("claude-sonnet-4", ["anthropic"]),
    ]);
    const providers = ref<ProviderRead[]>([
      { id: 1, name: "openai", type: "openai" } as ProviderRead,
      { id: 2, name: "openrouter", type: "openrouter" } as ProviderRead,
      { id: 3, name: "anthropic", type: "anthropic" } as ProviderRead,
    ]);

    const state = useModelGroups({ models, providers });
    expect(state.groupMode.value).toBe("provider");
    expect(state.groups.value.map((g) => g.label)).toEqual(["anthropic", "openai", "openrouter"]);
    expect(
      state.groups.value.find((g) => g.label === "openrouter")?.models.map((m) => m.name)
    ).toEqual(["gpt-4o"]);
  });

  it("narrows provider groups when a provider filter is active", () => {
    const models = ref([makeModel("gpt-4o", ["openai", "openrouter"])]);
    const selectedProviderFilter = ref("openai");

    const state = useModelGroups({ models, selectedProviderFilter });
    expect(state.groups.value.map((g) => g.label)).toEqual(["openai"]);
  });

  it("groups by resolved brand and puts unknown models in Other last", () => {
    const models = ref([
      makeModel("gpt-4o", ["openrouter"]),
      makeModel("claude-sonnet-4-5", ["openrouter"]),
      makeModel("deepseek-r1", ["openrouter"]),
      makeModel("custom-internal-v1", ["local"]),
    ]);

    const state = useModelGroups({ models });
    state.groupMode.value = "brand";

    expect(state.groups.value.map((g) => g.label || g.fallbackLabelKey)).toEqual([
      "Claude",
      "DeepSeek",
      "OpenAI",
      "models.groups.other",
    ]);
  });

  it("auto-expands collapsed groups while a search query is active", () => {
    const models = ref([makeModel("gpt-4o", ["openai"]), makeModel("claude-3", ["anthropic"])]);
    const searchQuery = ref("");

    const state = useModelGroups({ models, searchQuery });
    state.collapseAllGroups();
    expect(state.allGroupsCollapsed.value).toBe(true);
    expect(state.isGroupCollapsed("provider:openai")).toBe(true);

    searchQuery.value = "gpt";
    expect(state.isGroupCollapsed("provider:openai")).toBe(false);

    searchQuery.value = "";
    expect(state.isGroupCollapsed("provider:openai")).toBe(true);
  });

  it("persists groupMode to localStorage", async () => {
    const models = ref([makeModel("gpt-4o")]);
    const state = useModelGroups({ models });
    state.groupMode.value = "brand";
    await nextTick();
    expect(localStorage.getItem(STORAGE_KEYS.MODELS_GROUP_BY)).toBe("brand");
  });
});

describe("useModelSelection", () => {
  it("supports single toggle, group indeterminate state, shift-range select, and auto-pruning", async () => {
    const models = ref([makeModel("a"), makeModel("b"), makeModel("c"), makeModel("d")]);
    const sel = useModelSelection(models);

    expect(sel.selectionStateFor(["a", "b", "c"])).toBe(false);

    sel.toggleOne("a", ["a", "b", "c", "d"], false);
    expect(sel.selectionStateFor(["a", "b", "c"])).toBe("indeterminate");

    // Shift-click selects range a..c
    sel.toggleOne("c", ["a", "b", "c", "d"], true);
    expect(sel.selectedList.value.sort()).toEqual(["a", "b", "c"]);
    expect(sel.selectionStateFor(["a", "b", "c"])).toBe(true);

    // Toggling a fully-selected group clears it
    sel.toggleMany(["a", "b", "c"]);
    expect(sel.selectedCount.value).toBe(0);

    sel.selectAll(["a", "d"]);
    // Deleting "a" from the backing model list prunes it from selection
    models.value = [makeModel("b"), makeModel("c"), makeModel("d")];
    await nextTick();
    expect(sel.selectedList.value).toEqual(["d"]);
  });
});
