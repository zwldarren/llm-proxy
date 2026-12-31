import { effectScope, nextTick, reactive } from "vue";
import { beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("vue-i18n", () => ({
  useI18n: () => ({ t: (key: string) => key }),
}));

vi.mock("vue-sonner", () => ({
  toast: { error: vi.fn() },
}));

const authState = reactive({ isAuthenticated: true });
const modelState = reactive<{ models: { name: string }[] }>({ models: [] });

vi.mock("@/stores/auth", () => ({
  useAuthStore: () => authState,
}));

vi.mock("@/stores/models", () => ({
  useModelStore: () => modelState,
}));

vi.mock("@/services/api/chat", () => ({
  chatApi: { getModels: vi.fn() },
}));

vi.mock("@/services/api/catalog", () => ({
  catalogApi: { getModels: vi.fn() },
}));

vi.mock("@/utils/error", () => ({
  getErrorMessage: (error: unknown) => (error instanceof Error ? error.message : String(error)),
}));

import { catalogApi } from "@/services/api/catalog";
import { chatApi } from "@/services/api/chat";
import { useModelCatalog } from "@/composables/useModelCatalog";

const STORAGE_KEY = "review-test-model";

function createCatalog(capability?: "image_generation") {
  const scope = effectScope();
  const catalog = scope.run(() =>
    useModelCatalog({ storageKey: STORAGE_KEY, namespace: "chat", capability })
  )!;
  return { scope, catalog };
}

describe("useModelCatalog", () => {
  beforeEach(() => {
    localStorage.clear();
    authState.isAuthenticated = true;
    modelState.models = [];
    vi.clearAllMocks();
  });

  it("keeps the selected model synchronized across storage changes", async () => {
    const firstScope = effectScope();
    const first = firstScope.run(() =>
      useModelCatalog({ storageKey: STORAGE_KEY, namespace: "chat" })
    )!;
    const secondScope = effectScope();
    const second = secondScope.run(() =>
      useModelCatalog({ storageKey: STORAGE_KEY, namespace: "chat" })
    )!;

    first.selectedModel.value = "alpha";
    await nextTick();
    expect(localStorage.getItem(STORAGE_KEY)).toBe("alpha");

    localStorage.setItem(STORAGE_KEY, "beta");
    window.dispatchEvent(
      new StorageEvent("storage", {
        key: STORAGE_KEY,
        newValue: "beta",
        storageArea: localStorage,
      })
    );
    await nextTick();

    expect(second.selectedModel.value).toBe("beta");
    firstScope.stop();
    secondScope.stop();
  });

  it("does not reload from the auth teardown's model-store reset", async () => {
    vi.mocked(chatApi.getModels).mockResolvedValue({
      data: [{ id: "gpt-4o", provider: "openai" }],
    });
    const { scope, catalog } = createCatalog();

    await catalog.loadModels();
    expect(chatApi.getModels).toHaveBeenCalledTimes(1);

    // A 401 teardown marks the session dead, then clearLocalSession resets the
    // model store, which notifies this watcher.
    authState.isAuthenticated = false;
    await nextTick();
    modelState.models = [];
    await nextTick();

    expect(chatApi.getModels).toHaveBeenCalledTimes(1);
    expect(catalog.models.value).toEqual([]);
    scope.stop();
  });

  it("does not fetch the capability catalog after sign-out", async () => {
    authState.isAuthenticated = false;
    vi.mocked(catalogApi.getModels).mockResolvedValue([]);
    const { scope, catalog } = createCatalog("image_generation");

    modelState.models = [{ name: "gpt-image-1" }];
    await nextTick();
    await expect(catalog.loadModels()).resolves.toBe(false);
    await catalog.refreshModels();

    expect(catalogApi.getModels).not.toHaveBeenCalled();
    scope.stop();
  });

  it("ignores a response that finishes after sign-out", async () => {
    let resolveModels!: (value: { data: { id: string; provider: string }[] }) => void;
    vi.mocked(chatApi.getModels).mockReturnValueOnce(
      new Promise((resolve) => {
        resolveModels = resolve;
      })
    );
    const { scope, catalog } = createCatalog();

    const pending = catalog.loadModels();
    authState.isAuthenticated = false;
    await nextTick();

    resolveModels({ data: [{ id: "gpt-4o", provider: "openai" }] });
    await expect(pending).resolves.toBe(false);

    expect(catalog.models.value).toEqual([]);
    expect(catalog.isLoadingModels.value).toBe(false);
    scope.stop();
  });
});
