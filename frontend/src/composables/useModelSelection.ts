import { computed, ref, toValue, watch, type MaybeRefOrGetter } from "vue";
import type { ModelRead } from "@/types/schemas";

export type CheckboxState = boolean | "indeterminate";

/**
 * Multi-selection state for batch operations on the Models page.
 *
 * Tracks unique model names so selection stays consistent even when a model
 * appears inside multiple provider groups. Supports Shift+Click range selection
 * and automatically drops names that no longer exist after a refresh.
 */
export function useModelSelection(allModels: MaybeRefOrGetter<ModelRead[]>) {
  const selectedNames = ref<Set<string>>(new Set());
  const lastInteractedName = ref<string | null>(null);

  // Prune stale selections when models are deleted or renamed.
  watch(
    () => toValue(allModels),
    (models) => {
      if (selectedNames.value.size === 0) return;
      const existing = new Set(models.map((m) => m.name));
      let changed = false;
      const next = new Set<string>();
      for (const name of selectedNames.value) {
        if (existing.has(name)) next.add(name);
        else changed = true;
      }
      if (changed) selectedNames.value = next;
    }
  );

  const selectedList = computed(() => Array.from(selectedNames.value));
  const selectedCount = computed(() => selectedNames.value.size);
  const hasSelection = computed(() => selectedNames.value.size > 0);

  function isSelected(name: string): boolean {
    return selectedNames.value.has(name);
  }

  function toggleOne(name: string, orderedVisibleNames?: string[], shiftKey = false) {
    const next = new Set(selectedNames.value);
    const shouldSelect = !next.has(name);

    if (
      shiftKey &&
      lastInteractedName.value &&
      orderedVisibleNames &&
      orderedVisibleNames.length > 0
    ) {
      const start = orderedVisibleNames.indexOf(lastInteractedName.value);
      const end = orderedVisibleNames.indexOf(name);
      if (start !== -1 && end !== -1) {
        const [from, to] = start <= end ? [start, end] : [end, start];
        for (let i = from; i <= to; i += 1) {
          const target = orderedVisibleNames[i];
          if (!target) continue;
          if (shouldSelect) next.add(target);
          else next.delete(target);
        }
        selectedNames.value = next;
        lastInteractedName.value = name;
        return;
      }
    }

    if (shouldSelect) next.add(name);
    else next.delete(name);
    selectedNames.value = next;
    lastInteractedName.value = name;
  }

  function selectionStateFor(names: string[]): CheckboxState {
    if (names.length === 0) return false;
    let count = 0;
    for (const name of names) {
      if (selectedNames.value.has(name)) count += 1;
    }
    if (count === 0) return false;
    if (count === names.length) return true;
    return "indeterminate";
  }

  function selectedCountIn(names: string[]): number {
    let count = 0;
    const seen = new Set<string>();
    for (const name of names) {
      if (seen.has(name)) continue;
      seen.add(name);
      if (selectedNames.value.has(name)) count += 1;
    }
    return count;
  }

  function toggleMany(names: string[]) {
    if (names.length === 0) return;
    const allSelected = names.every((n) => selectedNames.value.has(n));
    const next = new Set(selectedNames.value);
    if (allSelected) {
      for (const n of names) next.delete(n);
    } else {
      for (const n of names) next.add(n);
    }
    selectedNames.value = next;
  }

  function selectAll(names: string[]) {
    const next = new Set(selectedNames.value);
    for (const n of names) next.add(n);
    selectedNames.value = next;
  }

  function clearSelection() {
    selectedNames.value = new Set();
    lastInteractedName.value = null;
  }

  return {
    selectedNames,
    selectedList,
    selectedCount,
    hasSelection,
    isSelected,
    toggleOne,
    selectionStateFor,
    selectedCountIn,
    toggleMany,
    selectAll,
    clearSelection,
  };
}
