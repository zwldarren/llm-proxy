import { mount } from "@vue/test-utils";
import { describe, expect, it, vi } from "vitest";
import { defineComponent, nextTick, reactive } from "vue";
import type { LogFilter } from "@/types/schemas";

vi.mock("vue-i18n", () => ({
  useI18n: () => ({ t: (key: string) => key }),
}));

vi.mock("@/services/api/config", () => ({
  configApi: {
    getModels: vi.fn(() => Promise.resolve([])),
    getProviders: vi.fn(() => Promise.resolve([])),
  },
}));

vi.mock("@/services/api/apiKeys", () => ({
  apiKeysApi: {
    getApiKeys: vi.fn(() => Promise.resolve([])),
  },
}));

import LogsFilters from "./LogsFilters.vue";

const flush = async (ms = 0) => {
  await new Promise((resolve) => setTimeout(resolve, ms));
  await nextTick();
};

const statusChip = (wrapper: ReturnType<typeof mount>, label: string) =>
  wrapper
    .findAll('[role="group"][aria-labelledby="status-filter-label"] button')
    .find((btn) => btn.text() === label)!;

const mountHost = (initial: LogFilter) => {
  const host = mount(
    defineComponent({
      components: { LogsFilters },
      setup() {
        const filters = reactive<LogFilter>({ ...initial });
        return { filters };
      },
      template: `<LogsFilters :filters="filters" active-tab="proxy" @update:filters="(next) => Object.assign(filters, next)" />`,
    })
  );
  return { host, filters: (host.vm as unknown as { filters: LogFilter }).filters };
};

describe("LogsFilters deep-link ranges and dates", () => {
  it("shows 4xx/5xx as active and keeps 400-599 plus model and dates across rebuilds", async () => {
    // Local calendar bounds as produced by LogsView's date deep-link applier.
    const startIso = new Date(2026, 11, 29, 0, 0, 0, 0).toISOString();
    const endIso = new Date(2026, 11, 30, 23, 59, 59, 999).toISOString();

    const { host, filters } = mountHost({
      status_code_from: 400,
      status_code_to: 599,
      model: "gpt-5",
      start_date: startIso,
      end_date: endIso,
    });
    await flush(350);

    expect(statusChip(host, "4xx/5xx").attributes("aria-pressed")).toBe("true");
    expect(filters.status_code_from).toBe(400);
    expect(filters.status_code_to).toBe(599);

    // External prop updates (e.g. deep-link sync or another filter changing)
    // must not wipe the 400-599 range, model, or local-day date bounds.
    filters.had_fallback = true;
    await flush(350);
    expect(filters.status_code_from).toBe(400);
    expect(filters.status_code_to).toBe(599);
    expect(filters.model).toBe("gpt-5");
    expect(filters.start_date).toBe(startIso);
    expect(filters.end_date).toBe(endIso);

    // Toggling the range off through "all" and back on via the 4xx/5xx chip.
    await statusChip(host, "logs.filterAll").trigger("click");
    await flush(350);
    expect(filters.status_code_from).toBeUndefined();
    expect(filters.status_code_to).toBeUndefined();

    await statusChip(host, "4xx/5xx").trigger("click");
    await flush(350);
    expect(filters.status_code_from).toBe(400);
    expect(filters.status_code_to).toBe(599);

    host.unmount();
  });

  it("round-trips local-day date bounds without shifting calendar days", async () => {
    const startIso = new Date(2026, 2, 15, 0, 0, 0, 0).toISOString();
    const endIso = new Date(2026, 2, 16, 23, 59, 59, 999).toISOString();
    const wrapper = mount(LogsFilters, {
      props: {
        filters: { start_date: startIso, end_date: endIso },
        activeTab: "proxy",
      },
    });
    await flush(350);

    // Trigger a rebuild via a status chip click: the emitted payload must
    // carry the same local-day bounds, not a UTC-shifted date.
    await statusChip(wrapper, "2xx").trigger("click");
    await flush(350);
    const last = wrapper.emitted("update:filters")?.at(-1)?.[0] as LogFilter | undefined;
    expect(last?.start_date).toBe(startIso);
    expect(last?.end_date).toBe(endIso);

    wrapper.unmount();
  });

  it("preserves exact rolling 24h ISO bounds when another filter changes", async () => {
    const startIso = "2026-12-28T22:15:30.000Z";
    const endIso = "2026-12-29T22:15:30.000Z";
    const wrapper = mount(LogsFilters, {
      props: {
        filters: { start_date: startIso, end_date: endIso },
        activeTab: "proxy",
      },
    });
    await flush(350);

    await statusChip(wrapper, "4xx").trigger("click");
    await flush(350);
    const last = wrapper.emitted("update:filters")?.at(-1)?.[0] as LogFilter | undefined;
    expect(last?.start_date).toBe(startIso);
    expect(last?.end_date).toBe(endIso);

    wrapper.unmount();
  });
});
