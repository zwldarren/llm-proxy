import { mount } from "@vue/test-utils";
import { afterEach, describe, expect, it, vi } from "vitest";
import { h } from "vue";

vi.mock("vue-i18n", () => ({ useI18n: () => ({ t: (key: string) => key }) }));

vi.mock("@/components/common/JsonViewer.vue", () => ({
  default: {
    props: ["data"],
    setup(props: { data: unknown }) {
      return () => h("pre", { "data-test": "json-viewer" }, JSON.stringify(props.data));
    },
  },
}));

import RunInspector from "./RunInspector.vue";

afterEach(() => {
  document.body.innerHTML = "";
});

describe("RunInspector", () => {
  it("shows wire-accurate JSON without undefined keys and closes on Escape", async () => {
    const wrapper = mount(RunInspector, {
      attachTo: document.body,
      global: {
        stubs: {
          RouterLink: { props: ["to"], setup: () => () => h("a") },
        },
      },
      props: {
        open: true,
        status: "ok",
        endpoint: "/v1/chat/completions",
        model: "gpt-5",
        startedAt: Date.now(),
        requestId: "req-inspect-1",
        payload: { model: "gpt-5", tool_choice: undefined, nested: { keep: 1, drop: undefined } },
      },
    });
    await new Promise((r) => setTimeout(r, 30));

    const pre = document.querySelector<HTMLElement>("[data-test='json-viewer']");
    expect(pre).toBeTruthy();
    expect(JSON.parse(pre!.textContent || "{}")).toEqual({
      model: "gpt-5",
      nested: { keep: 1 },
    });

    document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
    await new Promise((r) => setTimeout(r, 20));
    expect(wrapper.emitted("close")).toBeTruthy();
    wrapper.unmount();
  });
});
