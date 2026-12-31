import { enableAutoUnmount, flushPromises, mount, type VueWrapper } from "@vue/test-utils";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { nextTick } from "vue";
import { createMemoryHistory, createRouter } from "vue-router";
import i18n from "@/i18n";
import { DEFAULT_LOGGING } from "@/constants/defaults";
import { topics } from "@/components/settings/topics";
import SettingsView from "./SettingsView.vue";

const api = vi.hoisted(() => ({
  updateLoggingConfig: vi.fn(),
  updateSecurityConfig: vi.fn(),
  updateGenericConfig: vi.fn(async (value: unknown) => value),
  listCircuitStates: vi.fn(async () => ({ circuits: [] })),
}));
const toastMock = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }));
const viewport = vi.hoisted(() => ({ width: 1200 }));

vi.mock("@/components/layout/AppLayout.vue", () => ({
  default: { template: '<main><slot name="header" /><slot /></main>' },
}));
vi.mock("@vueuse/core", async (original) => ({
  ...(await original<typeof import("@vueuse/core")>()),
  useElementSize: () => ({
    width: {
      get value() {
        return viewport.width;
      },
    },
  }),
}));
vi.mock("@/stores/settings", () => ({
  useSettingsStore: () => ({
    hasCache: () => true,
    fetchAll: vi.fn(),
    loggingConfig: DEFAULT_LOGGING,
    updateLoggingCache: vi.fn(),
  }),
}));
vi.mock("@/services/api/config", () => ({
  configApi: { updateLoggingConfig: api.updateLoggingConfig },
  securityApi: { updateConfig: api.updateSecurityConfig },
  webSearchApi: { updateConfig: api.updateGenericConfig },
  mcpSecurityApi: { updateConfig: api.updateGenericConfig },
  requestPolicyApi: { updateConfig: api.updateGenericConfig },
  smartRoutingApi: { updateConfig: api.updateGenericConfig },
  resilienceApi: { updateConfig: api.updateGenericConfig },
  keepaliveApi: { updateConfig: api.updateGenericConfig },
  providerSelectionApi: { updateConfig: api.updateGenericConfig },
  rateLimitsApi: { updateConfig: api.updateGenericConfig },
  corsApi: { updateConfig: api.updateGenericConfig },
  circuitBreakerApi: {
    listStates: api.listCircuitStates,
    resetAll: vi.fn(),
    resetOne: vi.fn(),
  },
}));
vi.mock("@/services/api/logs", () => ({
  logsApi: { deleteOldLogs: vi.fn(), deleteAllLogs: vi.fn() },
}));
vi.mock("vue-sonner", () => ({ toast: toastMock }));

enableAutoUnmount(afterEach);
beforeEach(() => {
  viewport.width = 1200;
  if (!HTMLElement.prototype.scrollIntoView) {
    HTMLElement.prototype.scrollIntoView = () => {};
  }
  vi.spyOn(HTMLElement.prototype, "scrollIntoView").mockImplementation(() => {});
});
afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.clearAllMocks();
  document.body
    .querySelectorAll('[role="dialog"], [role="alertdialog"]')
    .forEach((el) => el.remove());
});

async function setup(initialPath = "/config/settings?tab=advanced#server") {
  const router = createRouter({
    history: createMemoryHistory(),
    routes: [{ path: "/config/settings", component: SettingsView }],
  });
  await router.push(initialPath);
  const wrapper = mount(SettingsView, {
    attachTo: document.body,
    global: { plugins: [router, i18n], stubs: { AboutSection: true, RoutingJudgePanel: true } },
  });
  await flushPromises();
  return { wrapper, router };
}

function navCurrent(wrapper: VueWrapper) {
  return wrapper.get('nav [aria-current="location"]');
}

it("keeps all 13 topics mounted in one document and honours legacy fragment links", async () => {
  const { wrapper } = await setup();
  for (const topic of topics) {
    expect(wrapper.get(`#${topic.id}`).isVisible()).toBe(true);
  }
  expect(document.activeElement).toBe(wrapper.get("#server h2").element);
  expect(navCurrent(wrapper).text()).toBe("Log Management");
});

it("scrolls to a topic or search result without hiding the rest and clears the query", async () => {
  const { wrapper, router } = await setup();
  const scrollSpy = vi.mocked(HTMLElement.prototype.scrollIntoView);
  await wrapper
    .findAll("nav button")
    .find((b) => b.text() === "Request Policy")!
    .trigger("click");
  await flushPromises();

  expect(router.currentRoute.value.fullPath).toBe("/config/settings#requestPolicy");
  expect(document.activeElement).toBe(wrapper.get("#requestPolicy h2").element);
  expect(wrapper.get("#server").isVisible()).toBe(true);
  expect(scrollSpy).toHaveBeenCalledWith(expect.objectContaining({ block: "start" }));

  const search = wrapper.get('input[type="search"]');
  await search.setValue("HSTS");
  await search.trigger("keydown", { key: "Enter" });
  await flushPromises();

  expect(router.currentRoute.value.hash).toBe("#security");
  expect((search.element as HTMLInputElement).value).toBe("");
  expect(document.activeElement?.getAttribute("data-setting-title")).toBe("HSTS");
});

it("updates aria-current from section positions as the document scrolls", async () => {
  const { wrapper } = await setup("/config/settings");
  const pane = wrapper.get("#server").element.parentElement!.parentElement as HTMLElement;
  const paneRect = { top: 0 } as DOMRect;
  vi.spyOn(pane, "getBoundingClientRect").mockReturnValue(paneRect);
  const securityIndex = topics.findIndex((topic) => topic.id === "security");
  topics.forEach((topic, index) => {
    const top = 100 + index * 200 - (securityIndex * 200 + 20);
    vi.spyOn(wrapper.get(`#${topic.id}`).element, "getBoundingClientRect").mockReturnValue({
      top,
    } as DOMRect);
  });

  const now = Date.now();
  vi.spyOn(Date, "now").mockReturnValue(now + 5000);
  pane.dispatchEvent(new Event("scroll"));
  await nextTick();

  expect(navCurrent(wrapper).text()).toBe("Security Policy");
});

it("uses the compact picker and icon-only labelled save status on narrow viewports", async () => {
  viewport.width = 700;
  const { wrapper, router } = await setup("/config/settings");
  expect(wrapper.find("nav").exists()).toBe(false);
  const status = wrapper.get('[role="status"]');
  expect(status.attributes("aria-label")).toBe("Changes save automatically");
  expect(status.find("span.hidden").exists()).toBe(true);

  await wrapper.get('[aria-haspopup="dialog"]').trigger("click");
  await flushPromises();
  const dialog = document.body.querySelector('[role="dialog"]');
  expect(dialog).not.toBeNull();
  const target = Array.from(dialog!.querySelectorAll("button")).find(
    (button) => button.textContent?.trim() === "Security Policy"
  )!;
  target.click();
  await flushPromises();
  await nextTick();

  expect(router.currentRoute.value.hash).toBe("#security");
  expect(document.activeElement).toBe(wrapper.get("#security h2").element);
});

it("keeps recovery actions accessible across topics and restores without resubmitting", async () => {
  const { wrapper } = await setup();
  vi.useFakeTimers();
  api.updateLoggingConfig.mockRejectedValueOnce(new Error("Offline"));
  const control = wrapper.get('#server [role="switch"][aria-label="Log Input/Output"]');
  await control.trigger("click");
  await wrapper
    .findAll("nav button")
    .find((b) => b.text() === "Security Policy")!
    .trigger("click");
  await vi.advanceTimersByTimeAsync(350);

  expect(wrapper.get('[role="alert"]').text()).toContain("Offline");
  await wrapper
    .findAll("button")
    .find((b) => b.text() === "Restore saved values")!
    .trigger("click");
  await vi.advanceTimersByTimeAsync(350);

  expect(control.attributes("aria-checked")).toBe(String(DEFAULT_LOGGING.log_input_output));
  expect(wrapper.find('[role="alert"]').exists()).toBe(false);
  expect(api.updateLoggingConfig).toHaveBeenCalledTimes(1);
});

it("shows an Undo action for a saved security-weakening switch and persists the reversal", async () => {
  const { wrapper } = await setup();
  vi.useFakeTimers();
  api.updateLoggingConfig
    .mockResolvedValueOnce({ ...DEFAULT_LOGGING, log_input_output: true })
    .mockResolvedValueOnce({ ...DEFAULT_LOGGING, log_input_output: false });

  const control = wrapper.get('#server [role="switch"][aria-label="Log Input/Output"]');
  await control.trigger("click");
  await vi.advanceTimersByTimeAsync(350);

  expect(control.attributes("aria-checked")).toBe("true");
  const toastCall = toastMock.success.mock.calls.at(-1);
  expect(toastCall?.[0]).toBe("Security setting saved");
  const action = toastCall?.[1]?.action as
    { label: string; onClick: (event: MouseEvent) => void } | undefined;
  expect(action?.label).toBe("Undo");

  action!.onClick(new MouseEvent("click"));
  await nextTick();
  expect(control.attributes("aria-checked")).toBe("false");

  await vi.advanceTimersByTimeAsync(350);
  expect(api.updateLoggingConfig).toHaveBeenCalledTimes(2);
  expect(api.updateLoggingConfig.mock.lastCall?.[0]).toMatchObject({ log_input_output: false });
});

it("seeds the cleanup dialog to 30 days and keeps its confirm label in sync", async () => {
  const { wrapper } = await setup();
  await wrapper
    .findAll("#server button")
    .find((button) => button.text().includes("Cleanup Logs"))!
    .trigger("click");
  await flushPromises();

  const input = document.body.querySelector("#cleanup-days") as HTMLInputElement;
  expect(input.value).toBe("30");
  const findConfirm = () =>
    Array.from(document.body.querySelectorAll('[role="alertdialog"] button') ?? []).find((button) =>
      button.textContent?.includes("Delete")
    ) as HTMLButtonElement;

  expect(findConfirm().textContent).toContain("Delete logs older than 30 days");
  expect(findConfirm().disabled).toBe(false);

  input.value = "14";
  input.dispatchEvent(new Event("input", { bubbles: true }));
  await nextTick();
  expect(findConfirm().textContent).toContain("Delete logs older than 14 days");

  (document.body.querySelector("#cleanup-all") as HTMLButtonElement).click();
  await nextTick();
  expect(findConfirm().textContent).toContain("Delete all history");
  expect(findConfirm().disabled).toBe(false);
});

it("polls circuit breaker states on an interval only while its topic is active", async () => {
  const { wrapper } = await setup("/config/settings#server");
  api.listCircuitStates.mockClear();
  expect(api.listCircuitStates).not.toHaveBeenCalled();

  vi.useFakeTimers();
  const circuitTopic = wrapper
    .findAll("nav button")
    .find((button) => button.text() === "Circuit Breaker")!;
  await circuitTopic.trigger("click");
  await vi.advanceTimersByTimeAsync(0);
  expect(api.listCircuitStates).toHaveBeenCalledTimes(1);

  await vi.advanceTimersByTimeAsync(10000);
  expect(api.listCircuitStates).toHaveBeenCalledTimes(2);

  const serverTopic = wrapper
    .findAll("nav button")
    .find((button) => button.text() === "Log Management")!;
  await serverTopic.trigger("click");
  await vi.advanceTimersByTimeAsync(0);
  const callsAfterLeaving = api.listCircuitStates.mock.calls.length;
  await vi.advanceTimersByTimeAsync(30000);
  expect(api.listCircuitStates).toHaveBeenCalledTimes(callsAfterLeaving);
});

it("does not auto-save or show the page error banner while editing Web Search", async () => {
  const { wrapper } = await setup("/config/settings#webSearch");
  vi.useFakeTimers();
  api.updateGenericConfig.mockClear();

  const toggle = wrapper.get('#webSearch [role="switch"][aria-label="Enable Web Search"]');
  await toggle.trigger("click");
  await vi.advanceTimersByTimeAsync(1000);

  expect(api.updateGenericConfig).not.toHaveBeenCalled();
  expect(wrapper.get('[role="status"]').attributes("aria-label")).toBe("Unsaved changes");
  expect(wrapper.find('[role="alert"]').exists()).toBe(false);
});
