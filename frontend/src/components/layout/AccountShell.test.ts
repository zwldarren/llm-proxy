import { enableAutoUnmount, flushPromises, mount } from "@vue/test-utils";
import { afterEach, expect, it, vi } from "vitest";
import { createMemoryHistory, createRouter } from "vue-router";
import AccountShell from "./AccountShell.vue";

vi.mock("vue-i18n", () => ({ useI18n: () => ({ t: (key: string) => key }) }));
vi.mock("./AppLayout.vue", () => ({
  default: { template: '<div><slot name="header" /><slot /></div>' },
}));

enableAutoUnmount(afterEach);

it("keeps one account heading and three keyboard-reachable route links outside the scrolling body", async () => {
  const router = createRouter({
    history: createMemoryHistory(),
    routes: [
      { name: "account", path: "/account", component: {} },
      { name: "preferences", path: "/account/preferences", component: {} },
      { name: "security", path: "/account/security", component: {} },
    ],
  });
  await router.push("/account/preferences");
  const wrapper = mount(AccountShell, {
    global: { plugins: [router] },
    slots: { default: "Settings content" },
  });

  expect(wrapper.findAll("h1")).toHaveLength(1);
  expect(wrapper.get("header h1").text()).toBe("account.title");
  expect(wrapper.get(".config-content").text()).toBe("Settings content");
  const nav = wrapper.get('header nav[aria-label="account.tabsLabel"]');
  const links = nav.findAll("a");
  expect(links.map((link) => link.attributes("href"))).toEqual([
    "/account",
    "/account/preferences",
    "/account/security",
  ]);
  expect(links.every((link) => link.element.tabIndex === 0)).toBe(true);
  expect(nav.get('[aria-current="page"]').text()).toBe("account.tabPreferences");

  await nav.get('a[href="/account/security"]').trigger("click");
  await flushPromises();
  expect(router.currentRoute.value.name).toBe("security");
  expect(nav.findAll('[aria-current="page"]')).toHaveLength(1);
  expect(nav.get('[aria-current="page"]').text()).toBe("account.tabSecurity");
});
