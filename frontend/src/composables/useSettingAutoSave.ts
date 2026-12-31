import { useDebounceFn } from "@vueuse/core";
import { computed, onUnmounted, ref, watch, type ComputedRef, type Ref } from "vue";
import { toast } from "vue-sonner";
import { useI18n } from "vue-i18n";
import { getErrorMessage } from "@/utils/error";

export interface AutoSaveState<T> {
  state: Ref<T>;
  pending: Ref<boolean>;
  dirty: ComputedRef<boolean>;
  restore: () => void;
  error: Ref<string | null>;
  initialize: (value: T) => void;
  save: () => Promise<boolean>;
}

export interface AutoSaveSavedContext<T> {
  previous: T;
  saved: T;
  /** Restore the pre-save snapshot through `restore()`, then autosave it. */
  undo: () => void;
}

export function useSettingAutoSave<T extends object>(
  initialValue: T,
  saveFn: (value: T) => Promise<T | void>,
  options: {
    autoSave?: boolean;
    debounceMs?: number;
    toastThrottleMs?: number;
    showSuccessToast?: boolean;
    onSaved?: (context: AutoSaveSavedContext<T>) => boolean | void;
  } = {}
): AutoSaveState<T> {
  const { t } = useI18n();
  const autoSaveEnabled = options.autoSave ?? true;
  // Settings are JSON documents. Reading through Vue's proxies tracks nested edits
  // and gives us an immutable snapshot even when a list contains reactive rows.
  const lastSaved = ref(JSON.stringify(initialValue));
  const state = ref(JSON.parse(lastSaved.value)) as Ref<T>;
  const draft = computed(() => JSON.stringify(state.value));
  const dirty = computed(() => draft.value !== lastSaved.value);
  const pending = ref(false);
  const error = ref<string | null>(null);

  const scheduleSave = useDebounceFn(() => {
    if (dirty.value) void save();
  }, options.debounceMs ?? 300);
  let lastToastAt = 0;
  let generation = 0;
  let unmounted = false;
  let undoTarget: string | null = null;

  async function save(): Promise<boolean> {
    if (pending.value) return false;
    scheduleSave.cancel();
    const requestGeneration = generation;
    const submitted = draft.value;
    pending.value = true;
    error.value = null;
    try {
      const response = await saveFn(JSON.parse(submitted));
      if (generation !== requestGeneration) return false;

      const previousJson = lastSaved.value;
      if (response) {
        const sent = JSON.parse(submitted);
        lastSaved.value = JSON.stringify(reconcile(sent, response, sent));
        const current = draft.value;
        const updated =
          current === submitted
            ? lastSaved.value
            : JSON.stringify(reconcile(sent, response, state.value));
        if (updated !== current) state.value = JSON.parse(updated);
      } else {
        lastSaved.value = submitted;
      }

      const handledToast = options.onSaved?.({
        previous: JSON.parse(previousJson),
        saved: JSON.parse(lastSaved.value),
        undo: () => {
          undoTarget = previousJson;
          restore();
        },
      });
      if (!handledToast && (options.showSuccessToast ?? true)) {
        const now = Date.now();
        if (now - lastToastAt > (options.toastThrottleMs ?? 3000)) {
          toast.success(t("settings.saved"));
          lastToastAt = now;
        }
      }
      return true;
    } catch (e) {
      if (generation === requestGeneration) {
        error.value = getErrorMessage(e) || t("settings.saveFailed");
      }
      return false;
    } finally {
      pending.value = false;
      // Edits made during a failed request stay local until a retry or another edit.
      if (autoSaveEnabled && error.value === null && dirty.value) {
        if (unmounted) void save();
        else void scheduleSave();
      }
    }
  }

  // A queued watcher must not run after a same-tick manual save or restore.
  watch(
    draft,
    () => {
      if (pending.value) return;
      // Any manual edit after the save supersedes a pending one-shot undo target.
      undoTarget = null;
      if (dirty.value) {
        if (autoSaveEnabled) void scheduleSave();
      } else {
        scheduleSave.cancel();
        error.value = null;
      }
    },
    { flush: "sync" }
  );

  function initialize(value: T) {
    undoTarget = null;
    lastSaved.value = JSON.stringify(value);
    restore();
  }

  function restore() {
    generation++;
    scheduleSave.cancel();
    // A post-save undo restores into the draft so lastSaved (still the server's
    // weakened value) differs and normal autosave persists the reversal.
    const target = undoTarget ?? lastSaved.value;
    undoTarget = null;
    state.value = JSON.parse(target);
    error.value = null;
  }

  onUnmounted(() => {
    unmounted = true;
    if (autoSaveEnabled) scheduleSave.flush();
  });

  return { state, pending, error, dirty, initialize, restore, save };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Apply server normalization only to fields the operator hasn't edited since submission. */
function reconcile(sent: unknown, response: unknown, current: unknown): unknown {
  if (isRecord(sent) && isRecord(response) && isRecord(current)) {
    const merged = { ...current };
    for (const [key, value] of Object.entries(response)) {
      // Tracing strips editor-only IDs and masks credentials in provider rows.
      if (key === "providers" && Array.isArray(value)) continue;
      merged[key] = reconcile(sent[key], value, current[key]);
    }
    return merged;
  }
  // Web search returns a write-only credential placeholder, not a replacement value.
  if (typeof response === "string" && response.includes("****")) return current;
  return JSON.stringify(sent) === JSON.stringify(current) ? response : current;
}
