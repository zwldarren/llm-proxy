import { mount } from "@vue/test-utils";
import { describe, expect, it } from "vitest";
import { ref } from "vue";
import i18n from "@/i18n";
import { DEFAULT_SECURITY } from "@/constants/defaults";
import type { AutoSaveState } from "@/composables/useSettingAutoSave";
import type { SecurityConfig } from "@/types/schemas";
import SecuritySection from "./SecuritySection.vue";

function mountSection(config: Partial<SecurityConfig> = {}) {
  const state = ref<SecurityConfig>({ ...DEFAULT_SECURITY, ...config });
  const autoSave = {
    state,
    pending: ref(false),
    error: ref(null),
  } as unknown as AutoSaveState<SecurityConfig>;
  return mount(SecuritySection, {
    props: { autoSave },
    global: { plugins: [i18n] },
  });
}

describe("SecuritySection", () => {
  it("keeps /v1/models public by default and lets operators require a key", async () => {
    const wrapper = mountSection();
    const row = wrapper.get('[data-setting-title="Require API Key for /v1/models"]');
    const toggle = row.get('[role="switch"]');
    expect(toggle.attributes("aria-checked")).toBe("false");

    await toggle.trigger("click");
    expect(toggle.attributes("aria-checked")).toBe("true");
  });

  it("places Disable Throttling in a bottom danger zone with the alert above the switch", async () => {
    const wrapper = mountSection({ rate_limit_disabled: false });
    const danger = wrapper.get('section[aria-labelledby="security-danger-zone-heading"]');
    expect(danger.get("h3").text()).toBe("Danger zone");
    expect(danger.find('[role="alert"]').exists()).toBe(false);
    expect(danger.find('[role="switch"]').attributes("aria-label")).toBe("Disable Throttling");

    await danger.find('[role="switch"]').trigger("click");
    const alert = danger.find('[role="alert"]');
    expect(alert.exists()).toBe(true);
    expect(alert.text()).toContain("Throttling is disabled");
    const switchEl = danger.find('[role="switch"]').element;
    expect(
      alert.element.compareDocumentPosition(switchEl) & Node.DOCUMENT_POSITION_FOLLOWING
    ).toBeTruthy();
  });

  it("explains the HSTS Max-Age in human duration units without changing seconds", () => {
    const wrapper = mountSection({ hsts_max_age: 31536000, hsts_enabled: true });
    expect(wrapper.get(".text-data").text()).toBe("31536000 s ≈ 365 days");
  });

  it("renders Allowed Internal Hosts and validates bare hostnames/IPs", async () => {
    const wrapper = mountSection({ allowed_hosts: ["searxng"] });
    const row = wrapper.get('[data-setting-title="Allowed Internal Hosts"]');
    expect(row.text()).toContain("searxng");

    const input = row.get("input");
    await input.setValue("http://bad-host");
    await input.trigger("keydown", { key: "Enter" });
    expect(row.text()).toContain("without http://, port, or path");

    await input.setValue("192.168.1.53");
    await input.trigger("keydown", { key: "Enter" });
    expect(row.text()).toContain("192.168.1.53");
  });
});
