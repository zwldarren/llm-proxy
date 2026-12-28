import { enableAutoUnmount, flushPromises, mount } from "@vue/test-utils";
import { afterEach, expect, it, vi } from "vitest";
import { createMemoryHistory, createRouter } from "vue-router";
import i18n from "@/i18n";
import { DEFAULT_LOGGING } from "@/constants/defaults";
import SettingsView from "./SettingsView.vue";

const api = vi.hoisted(() => ({ updateLoggingConfig: vi.fn() }));
vi.mock("@/components/layout/AppLayout.vue", () => ({
  default: { template: '<main><slot name="header" /><slot /></main>' },
}));
vi.mock("@vueuse/core", async (original) => ({
  ...(await original<typeof import("@vueuse/core")>()),
  useElementSize: () => ({ width: { value: 1200 } }),
}));
vi.mock("@/stores/settings", () => ({
  useSettingsStore: () => ({
    hasCache: () => true,
    fetchAll: vi.fn(),
    loggingConfig: DEFAULT_LOGGING,
    updateLoggingCache: vi.fn(),
  }),
}));
vi.mock("@/services/api/config", () => ({ configApi: api }));
vi.mock("vue-sonner", () => ({ toast: { success: vi.fn() } }));

enableAutoUnmount(afterEach);
afterEach(() => {
  vi.useRealTimers();
  vi.clearAllMocks();
});

async function setup() {
  const router = createRouter({
    history: createMemoryHistory(),
    routes: [{ path: "/config/settings", component: SettingsView }],
  });
  await router.push("/config/settings?tab=advanced#server");
  const wrapper = mount(SettingsView, {
    attachTo: document.body,
    global: { plugins: [router, i18n], stubs: { AboutSection: true, RoutingJudgePanel: true } },
  });
  await flushPromises();
  return { wrapper, router };
}

it("opens just the bookmarked topic and transfers focus on navigation and search", async () => {
  const { wrapper, router } = await setup();
  expect(wrapper.get("#server").isVisible()).toBe(true);
  expect(wrapper.get("#requestPolicy").isVisible()).toBe(false);
  await wrapper
    .findAll("nav button")
    .find((b) => b.text() === "Request Policy")!
    .trigger("click");
  await flushPromises();
  expect(router.currentRoute.value.fullPath).toBe("/config/settings#requestPolicy");
  expect(document.activeElement).toBe(wrapper.get("#requestPolicy h2").element);
  expect(wrapper.get("#server").isVisible()).toBe(false);
  const search = wrapper.get('input[type="search"]');
  await search.setValue("HSTS");
  await search.trigger("keydown", { key: "Enter" });
  await flushPromises();
  expect(router.currentRoute.value.hash).toBe("#security");
  expect(document.activeElement?.getAttribute("data-setting-title")).toBe("HSTS");
});

it("keeps recovery actions accessible after changing topics and restores without resubmitting", async () => {
  const { wrapper, router } = await setup();
  vi.useFakeTimers();
  api.updateLoggingConfig.mockRejectedValueOnce(new Error("Offline"));
  const control = wrapper.get('#server [role="switch"]');
  await control.trigger("click");
  await router.push("#security");
  await vi.advanceTimersByTimeAsync(350);
  expect(wrapper.get('[role="alert"]').text()).toContain("Offline");
  await wrapper
    .findAll("button")
    .find((b) => b.text() === "Restore saved values")!
    .trigger("click");
  await router.push("#server");
  await vi.advanceTimersByTimeAsync(350);
  expect(control.attributes("aria-checked")).toBe(String(DEFAULT_LOGGING.log_input_output));
  expect(wrapper.find('[role="alert"]').exists()).toBe(false);
  expect(api.updateLoggingConfig).toHaveBeenCalledTimes(1);
});
