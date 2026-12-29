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
  it("resolves fragment, topic-id query, and legacy General/Advanced links safely", () => {
    expect(resolveTopic("#about", "advanced").id).toBe("about");
    expect(resolveTopic("#cors", "general").id).toBe("cors");
    expect(resolveTopic("", "advanced").id).toBe("requestPolicy");
    expect(resolveTopic("", "security").id).toBe("security");
    expect(resolveTopic("#unknown", "proxy").id).toBe("server");
  });

  it("lists all 13 topics and follows the active scroll-spy prop", async () => {
    const wrapper = directory();
    expect(wrapper.findAll("nav button")).toHaveLength(13);
    expect(new Set(topics.map((topic) => topic.id)).size).toBe(13);
    expect(wrapper.get('[aria-current="location"]').text()).toBe("settings.serverLogs");

    await wrapper.setProps({ active: resolveTopic("#security", null) });
    expect(wrapper.get('[aria-current="location"]').text()).toBe("security.title");
    expect(wrapper.get('[aria-current="location"]').attributes("aria-current")).toBe("location");
  });

  it("filters by group, field or topic without matching secrets and emits field jumps", async () => {
    const wrapper = directory();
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
    expect((input.element as HTMLInputElement).value).toBe("");
    expect(wrapper.findAll("nav button")).toHaveLength(13);
  });
});
