import { mount } from "@vue/test-utils";
import { describe, expect, it, vi } from "vitest";
import SettingsDirectory from "./SettingsDirectory.vue";
import { resolveTopic, topics } from "./topics";

vi.mock("vue-i18n", () => ({ useI18n: () => ({ t: (key: string) => key }) }));

function directory() {
  const content = document.createElement("div");
  content.innerHTML = `<div id="security"><div data-setting-title="HSTS Max Age"><input value="confidential" /></div></div>`;
  return mount(SettingsDirectory, { props: { active: resolveTopic("", null), content } });
}

describe("settings navigation", () => {
  it("preserves bookmarks and falls back safely for unrelated query strings", () => {
    expect(resolveTopic("#about", "advanced").id).toBe("about");
    expect(resolveTopic("#cors", "general").id).toBe("cors");
    expect(resolveTopic("", "advanced").id).toBe("requestPolicy");
    expect(resolveTopic("#unknown", "proxy").id).toBe("server");
  });

  it("lists every topic once and filters by group, field or topic without matching secrets", async () => {
    const wrapper = directory();
    expect(wrapper.findAll("nav button")).toHaveLength(13);
    expect(new Set(topics.map((topic) => topic.id)).size).toBe(13);
    expect(wrapper.get('[aria-current="location"]').text()).toBe("settings.serverLogs");
    const input = wrapper.get("input");
    await input.setValue("groupRouting");
    expect(wrapper.findAll("nav button")).toHaveLength(3);
    await input.setValue("confidential");
    expect(wrapper.get('[role="status"]').text()).toBe("common.noResults");
    await input.setValue(" hsts ");
    expect(wrapper.findAll("nav button").map((b) => b.text())).toEqual([
      "security.title",
      "HSTS Max Age",
    ]);
    await input.trigger("keydown", { key: "Enter" });
    const [topic, field] = wrapper.emitted("select")![0];
    expect(topic).toEqual(resolveTopic("#security", null));
    expect((field as HTMLElement).dataset.settingTitle).toBe("HSTS Max Age");
    expect(wrapper.findAll("nav button")).toHaveLength(13);
  });
});
