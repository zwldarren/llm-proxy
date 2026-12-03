import { defineStore } from "pinia";
import { configApi } from "@/services/api/config";
import { createResourceStore } from "@/composables/useResourceStore";
import type {
  ModelBatchDeleteResponse,
  ModelBatchImportRequest,
  ModelBatchImportResponse,
  ModelBatchUpdateRequest,
  ModelBatchUpdateResponse,
  ModelCreate,
  ModelRead,
  ModelUpdate,
} from "@/types/schemas";

export const useModelStore = defineStore("models", () => {
  const store = createResourceStore<ModelRead, ModelCreate, ModelUpdate>({
    name: "model",
    fetchFn: () => configApi.getModels(),
    createFn: (data) => configApi.createModel(data),
    updateFn: (name, data) => configApi.updateModel(name, data),
    deleteFn: (name) => configApi.deleteModel(name),
  });

  async function batchImportModels(
    payload: ModelBatchImportRequest
  ): Promise<ModelBatchImportResponse> {
    const res = await configApi.batchImportModels(payload);
    if (res.created_count > 0 || res.attached_count > 0) {
      await store.fetchItems(true);
    }
    return res;
  }

  async function batchUpdateModels(
    payload: ModelBatchUpdateRequest
  ): Promise<ModelBatchUpdateResponse> {
    const res = await configApi.batchUpdateModels(payload);
    if (res.updated_count > 0) {
      await store.fetchItems(true);
    }
    return res;
  }

  async function batchDeleteModels(names: string[]): Promise<ModelBatchDeleteResponse> {
    const res = await configApi.batchDeleteModels({ names });
    if (res.deleted_count > 0) {
      await store.fetchItems(true);
    }
    return res;
  }

  return {
    models: store.items,
    loading: store.loading,
    loaded: store.loaded,
    ready: store.ready,
    fetchModels: store.fetchItems,
    prefetch: store.prefetch,
    createModel: store.createItem,
    updateModel: store.updateItem,
    deleteModel: store.deleteItem,
    batchImportModels,
    batchUpdateModels,
    batchDeleteModels,
    reset: store.reset,
  };
});
