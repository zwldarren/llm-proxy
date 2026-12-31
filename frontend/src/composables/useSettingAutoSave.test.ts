import { mount } from "@vue/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { h, reactive } from "vue";
import { useSettingAutoSave } from "@/composables/useSettingAutoSave";

const toast = vi.hoisted(() => ({ success: vi.fn() }));

vi.mock("vue-sonner", () => ({ toast }));
vi.mock("vue-i18n", async (importOriginal) => {
  const actual = await importOriginal<typeof import("vue-i18n")>();
  return { ...actual, useI18n: () => ({ t: (key: string) => key }) };
});

function setup<T extends object>(
  initial: T,
  save: (value: T) => Promise<T | void>,
  options?: Parameters<typeof useSettingAutoSave<T>>[2]
) {
  let autoSave!: ReturnType<typeof useSettingAutoSave<T>>;
  const wrapper = mount({
    setup() {
      autoSave = useSettingAutoSave(initial, save, options);
      return () => h("div");
    },
  });
  return { ...autoSave, unmount: () => wrapper.unmount() };
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (error: Error) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

describe("useSettingAutoSave", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
    toast.success.mockClear();
  });

  it("reports dirty during debounce, pending only during the request, and confirms success", async () => {
    const request = deferred<void>();
    const autoSave = setup({ enabled: false }, () => request.promise);
    autoSave.state.value.enabled = true;
    expect(autoSave.dirty.value).toBe(true);
    expect(autoSave.pending.value).toBe(false);
    await vi.advanceTimersByTimeAsync(300);
    expect(autoSave.pending.value).toBe(true);
    request.resolve();
    await vi.runAllTimersAsync();
    expect(autoSave.pending.value).toBe(false);
    expect(autoSave.dirty.value).toBe(false);
    expect(toast.success).toHaveBeenCalledWith("settings.saved");
    autoSave.unmount();
  });

  it("reports a failed explicit save even when the draft is clean", async () => {
    const autoSave = setup({ enabled: false }, async () => {
      throw new Error("offline");
    });
    expect(await autoSave.save()).toBe(false);
    expect(autoSave.error.value).toBe("offline");
    expect(toast.success).not.toHaveBeenCalled();
    autoSave.unmount();
  });

  it("keeps the failed draft without a queued retry, then retries explicitly", async () => {
    const save = vi.fn(async () => {}).mockRejectedValueOnce(new Error("offline"));
    const autoSave = setup({ name: "before" }, save, { showSuccessToast: false });
    autoSave.state.value.name = "typed";
    await vi.advanceTimersByTimeAsync(100);
    expect(await autoSave.save()).toBe(false);
    expect(autoSave.state.value.name).toBe("typed");
    expect(autoSave.dirty.value).toBe(true);
    expect(autoSave.error.value).toBe("offline");
    await vi.advanceTimersByTimeAsync(5000);
    expect(save).toHaveBeenCalledTimes(1);

    expect(await autoSave.save()).toBe(true);
    expect(save).toHaveBeenLastCalledWith({ name: "typed" });
    expect(autoSave.error.value).toBeNull();
    expect(autoSave.dirty.value).toBe(false);
    expect(toast.success).not.toHaveBeenCalled();
    autoSave.unmount();
    expect(save).toHaveBeenCalledTimes(2);
  });

  it("restores a detached store snapshot and cancels any newer debounce without saving", async () => {
    const save = vi.fn(async () => {
      throw new Error("offline");
    });
    const autoSave = setup(reactive({ rows: [{ name: "default" }] }), save);
    autoSave.state.value.rows = [];
    const store = reactive({ rows: [{ name: "loaded" }] });
    autoSave.initialize(store);
    store.rows[0]!.name = "changed elsewhere";
    await vi.advanceTimersByTimeAsync(500);
    expect(save).not.toHaveBeenCalled();
    expect(autoSave.dirty.value).toBe(false);

    autoSave.state.value.rows[0]!.name = "failed";
    await vi.advanceTimersByTimeAsync(300);
    expect(autoSave.error.value).toBe("offline");
    autoSave.state.value.rows = [...autoSave.state.value.rows, reactive({ name: "new" })];
    autoSave.restore();
    expect(autoSave.error.value).toBeNull();
    expect(autoSave.dirty.value).toBe(false);
    expect(autoSave.state.value.rows).toEqual([{ name: "loaded" }]);
    autoSave.unmount();
    await vi.runAllTimersAsync();
    expect(save).toHaveBeenCalledTimes(1);
  });

  it("restores canonical saved fields without adopting credential masks or losing local IDs", async () => {
    const initial = {
      search: { api_key: "****", limit: 1 },
      providers: [{ id: "local", settings: { token: "private" } }],
    };
    const response = reactive({
      search: { api_key: "****", limit: 10 },
      providers: [{ settings: { token: "abcd****wxyz" } }],
    });
    const save = vi
      .fn()
      .mockResolvedValueOnce(response)
      .mockRejectedValueOnce(new Error("offline"));
    const autoSave = setup(initial, save);
    autoSave.state.value.search = { api_key: "new-key", limit: 99 };
    expect(await autoSave.save()).toBe(true);
    const expected = { ...initial, search: { api_key: "new-key", limit: 10 } };
    expect(autoSave.state.value).toEqual(expected);
    expect(autoSave.dirty.value).toBe(false);
    response.search.limit = 5;
    autoSave.state.value.search.limit = 20;
    expect(await autoSave.save()).toBe(false);
    autoSave.restore();
    expect(autoSave.state.value).toEqual(expected);
    autoSave.unmount();
    expect(save).toHaveBeenCalledTimes(2);
  });

  it("rebases in-flight edits on canonical values, then saves only the latest draft", async () => {
    const request = deferred<{ name: string; limit: number }>();
    const save = vi.fn().mockReturnValueOnce(request.promise).mockResolvedValue(undefined);
    const autoSave = setup({ name: "initial", limit: 1 }, save);
    autoSave.state.value = { name: "sent", limit: 99 };
    const saving = autoSave.save();
    autoSave.state.value.name = "newer";
    await vi.advanceTimersByTimeAsync(1000);
    expect(save).toHaveBeenCalledTimes(1);
    request.resolve({ name: "SENT", limit: 10 });
    expect(await saving).toBe(true);
    expect(autoSave.state.value).toEqual({ name: "newer", limit: 10 });
    expect(autoSave.dirty.value).toBe(true);
    autoSave.state.value.name = "latest";
    await vi.advanceTimersByTimeAsync(300);
    expect(save).toHaveBeenCalledTimes(2);
    expect(save).toHaveBeenLastCalledWith({ name: "latest", limit: 10 });
    expect(autoSave.dirty.value).toBe(false);
    autoSave.unmount();
  });

  it("never retries in-flight edits after failure until another edit", async () => {
    const request = deferred<void>();
    const save = vi.fn().mockReturnValueOnce(request.promise).mockResolvedValue(undefined);
    const autoSave = setup({ name: "initial" }, save);
    autoSave.state.value.name = "sent";
    const saving = autoSave.save();
    autoSave.state.value.name = "newer";
    request.reject(new Error("offline"));
    expect(await saving).toBe(false);
    await vi.advanceTimersByTimeAsync(5000);
    expect(save).toHaveBeenCalledTimes(1);
    expect(autoSave.state.value.name).toBe("newer");
    expect(autoSave.error.value).toBe("offline");
    autoSave.state.value.name = "retry";
    await vi.advanceTimersByTimeAsync(300);
    expect(save).toHaveBeenLastCalledWith({ name: "retry" });
    expect(autoSave.dirty.value).toBe(false);
    expect(autoSave.error.value).toBeNull();
    autoSave.unmount();
  });

  it("ignores a response superseded by initialization and never saves a reverted draft", async () => {
    const request = deferred<{ name: string }>();
    const save = vi.fn(() => request.promise);
    const autoSave = setup({ name: "initial" }, save);
    autoSave.state.value.name = "sent";
    const saving = autoSave.save();
    autoSave.initialize({ name: "loaded" });
    request.resolve({ name: "stale" });
    expect(await saving).toBe(false);
    expect(autoSave.state.value.name).toBe("loaded");
    expect(toast.success).not.toHaveBeenCalled();
    autoSave.state.value.name = "change";
    autoSave.state.value.name = "loaded";
    expect(autoSave.dirty.value).toBe(false);
    autoSave.unmount();
    await vi.runAllTimersAsync();
    expect(save).toHaveBeenCalledTimes(1);
  });

  it("ignores a late failure after restoring the last successful void save", async () => {
    const request = deferred<void>();
    const save = vi.fn().mockResolvedValueOnce(undefined).mockReturnValueOnce(request.promise);
    const autoSave = setup({ name: "initial" }, save);
    autoSave.state.value.name = "saved";
    await autoSave.save();
    autoSave.state.value.name = "pending";
    const saving = autoSave.save();
    autoSave.state.value.name = "newer";
    autoSave.restore();
    request.reject(new Error("stale"));
    expect(await saving).toBe(false);
    expect(autoSave.state.value.name).toBe("saved");
    expect(autoSave.error.value).toBeNull();
    expect(autoSave.dirty.value).toBe(false);
    autoSave.unmount();
    await vi.runAllTimersAsync();
    expect(save).toHaveBeenCalledTimes(2);
  });

  it("flushes in-flight edits on navigation only after a successful request", async () => {
    const request = deferred<void>();
    const save = vi.fn().mockReturnValueOnce(request.promise).mockResolvedValue(undefined);
    const autoSave = setup({ name: "initial" }, save);
    autoSave.state.value.name = "sent";
    const saving = autoSave.save();
    autoSave.state.value.name = "newer";
    autoSave.unmount();
    expect(save).toHaveBeenCalledTimes(1);
    request.resolve();
    await saving;
    expect(save).toHaveBeenCalledTimes(2);
    expect(save).toHaveBeenLastCalledWith({ name: "newer" });
  });

  it("flushes a genuine unsaved edit on unmount", async () => {
    const save = vi.fn(async () => {});
    const autoSave = setup({ name: "initial" }, save);
    autoSave.state.value.name = "latest";
    autoSave.unmount();
    await vi.runAllTimersAsync();
    expect(save).toHaveBeenCalledExactlyOnceWith({ name: "latest" });
  });

  it("does not save automatically or on unmount when autoSave is false", async () => {
    const save = vi.fn(async () => {});
    const autoSave = setup({ url: "" }, save, { autoSave: false });
    autoSave.state.value.url = "http://loc";
    await vi.advanceTimersByTimeAsync(2000);
    expect(autoSave.dirty.value).toBe(true);
    expect(save).not.toHaveBeenCalled();

    autoSave.state.value.url = "http://localhost:8888";
    expect(await autoSave.save()).toBe(true);
    expect(save).toHaveBeenCalledExactlyOnceWith({ url: "http://localhost:8888" });
    expect(autoSave.dirty.value).toBe(false);

    autoSave.state.value.url = "http://draft.local";
    autoSave.unmount();
    await vi.runAllTimersAsync();
    expect(save).toHaveBeenCalledTimes(1);
  });
});
