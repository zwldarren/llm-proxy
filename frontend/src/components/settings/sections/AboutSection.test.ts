import { mount } from "@vue/test-utils";
import { describe, expect, it, vi } from "vitest";
import i18n from "@/i18n";
import type { SystemInfo } from "@/services/api/system";
import AboutSection from "./AboutSection.vue";

const systemStore = vi.hoisted(() => ({
  info: null as SystemInfo | null,
  fetchSystemInfo: vi.fn(async () => systemStore.info),
}));

vi.mock("@/stores/system", () => ({ useSystemStore: () => systemStore }));
vi.mock("vue-sonner", () => ({ toast: { success: vi.fn() } }));

function mountAbout(info: Partial<SystemInfo>) {
  systemStore.info = {
    version: "0.7.0",
    update_check_enabled: true,
    latest_version: "0.7.0",
    update_available: false,
    checked_at: null,
    check_failed: false,
    ...info,
  };
  return mount(AboutSection, { global: { plugins: [i18n] } });
}

describe("AboutSection status", () => {
  it("marks a git-describe dev build ahead of its release tag", () => {
    const wrapper = mountAbout({ version: "v0.7.0-2-g40c55091e", latest_version: "v0.7.0" });
    expect(wrapper.get('[data-setting-title="Status"]').text()).toContain(
      "Ahead of latest release"
    );
  });

  it("marks a newer semver version as ahead", () => {
    const wrapper = mountAbout({ version: "0.8.0", latest_version: "0.7.0" });
    expect(wrapper.get('[data-setting-title="Status"]').text()).toContain(
      "Ahead of latest release"
    );
  });

  it("shows the exact available-update label when a newer release exists", () => {
    const wrapper = mountAbout({
      version: "0.6.0",
      latest_version: "v0.7.0",
      update_available: true,
    });
    expect(wrapper.get('[data-setting-title="Status"]').text()).toContain(
      "Update available — v0.7.0"
    );
  });

  it("always renders Up to date for a matching release", () => {
    const wrapper = mountAbout({ version: "0.7.0", latest_version: "0.7.0" });
    expect(wrapper.get('[data-setting-title="Status"]').text()).toContain("Up to date");
  });
});
