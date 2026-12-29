import { mount } from "@vue/test-utils";
import { describe, expect, it, vi } from "vitest";
import { ref } from "vue";
import { SettingsItem } from "@/components/settings";
import type { AutoSaveState } from "@/composables/useSettingAutoSave";
import type { RateLimitsConfig } from "@/types/schemas";
import RateLimitsSection from "./RateLimitsSection.vue";

vi.mock("vue-i18n", () => ({ useI18n: () => ({ t: (key: string) => key }) }));

function mountSection() {
  const autoSave = {
    state: ref<RateLimitsConfig>({
      limits: { "auth.login": "3/minute", "auth.passkey": "4/minute" },
    }),
    pending: ref(false),
    error: ref(null),
  } as unknown as AutoSaveState<RateLimitsConfig>;
  return { wrapper: mount(RateLimitsSection, { props: { autoSave } }), autoSave };
}

describe("RateLimitsSection", () => {
  it("groups all 15 buckets into Sign-in, Account, and Console with format hints", () => {
    const { wrapper } = mountSection();
    const groups = wrapper.findAll("section[aria-labelledby]");
    expect(groups).toHaveLength(3);
    expect(groups.map((group) => group.find("h3").text())).toEqual([
      "rateLimits.signInGroup",
      "rateLimits.accountGroup",
      "rateLimits.consoleGroup",
    ]);
    expect(groups[0]!.findAllComponents(SettingsItem)).toHaveLength(13);
    expect(groups[1]!.findAllComponents(SettingsItem)).toHaveLength(1);
    expect(groups[2]!.findAllComponents(SettingsItem)).toHaveLength(1);
    expect(wrapper.findAll("#rate-limits-format-note")).toHaveLength(1);
    for (const input of wrapper.findAll("input")) {
      expect(input.attributes("placeholder")).toBe("rateLimits.placeholder");
      expect(input.attributes("aria-describedby")).toContain("rate-limits-format-note");
    }
  });

  it("waits for blur before flagging an empty value and announces the error", async () => {
    const { wrapper, autoSave } = mountSection();
    const input = wrapper.get('input[aria-label="rateLimits.login"]');
    await input.setValue("");

    expect(input.attributes("aria-invalid")).toBeUndefined();
    expect(input.attributes("aria-describedby")).toBe("rate-limits-format-note");
    // The last valid value remains the saved draft while the user edits.
    expect(autoSave.state.value.limits["auth.login"]).toBe("3/minute");

    await input.trigger("blur");
    expect(input.attributes("aria-invalid")).toBe("true");
    const describedBy = input.attributes("aria-describedby")!.split(" ");
    const errorId = describedBy.find((id) => id.endsWith("-error"))!;
    const error = wrapper.get(`#${errorId}`);
    expect(error.attributes("role")).toBe("alert");
    expect(error.text()).toBe("rateLimits.invalidFormat");
  });

  it("resets each bucket to its backend default, including non-seeded buckets", async () => {
    const { wrapper, autoSave } = mountSection();
    await wrapper
      .get('button[aria-label="rateLimits.resetDefault: rateLimits.passkey"]')
      .trigger("click");

    expect(autoSave.state.value.limits["auth.passkey"]).toBe("20/minute");
    expect(
      (wrapper.get('input[aria-label="rateLimits.passkey"]').element as HTMLInputElement).value
    ).toBe("20/minute");
  });
});
