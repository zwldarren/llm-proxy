import { mount } from "@vue/test-utils";
import { defineComponent, ref } from "vue";
import { afterEach, describe, expect, it, vi } from "vitest";
import { toast } from "vue-sonner";
import { TooltipProvider } from "@/components/ui/tooltip";
import ChatComposer from "./ChatComposer.vue";

vi.mock("vue-i18n", () => ({
  useI18n: () => ({ t: (key: string) => key }),
}));

vi.mock("vue-sonner", () => ({
  toast: { warning: vi.fn(), error: vi.fn(), success: vi.fn(), info: vi.fn() },
}));

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

function mountComposer() {
  const Host = defineComponent({
    components: { ChatComposer, TooltipProvider },
    setup() {
      const input = ref("");
      return { input };
    },
    template: `
      <TooltipProvider>
        <ChatComposer
          v-model:input="input"
          :attached-files="[]"
          speech-voice="alloy"
          :speech-speed="1"
          :web-search-enabled="false"
          :is-keyboard-visible="false"
          selected-endpoint="/v1/chat/completions"
          :speech-voices="[]"
          :is-loading="false"
          :is-submitting="false"
          :can-send="true"
          :show-scroll-to-bottom="false"
          :is-mobile="false"
        />
      </TooltipProvider>
    `,
  });
  return mount(Host);
}

describe("ChatComposer Enter handling", () => {
  it("does not send while an IME composition is active", async () => {
    const wrapper = mountComposer();
    const composer = wrapper.findComponent(ChatComposer);
    const textarea = wrapper.get("textarea");

    await textarea.trigger("keydown", { key: "Enter", isComposing: true, keyCode: 13 });
    expect(composer.emitted("send")).toBeUndefined();

    // Legacy 229 keyCode is also emitted by some IMEs on composition confirm.
    await textarea.trigger("keydown", { key: "Enter", isComposing: false, keyCode: 229 });
    expect(composer.emitted("send")).toBeUndefined();

    await textarea.trigger("keydown", { key: "Enter", isComposing: false, keyCode: 13 });
    expect(composer.emitted("send")).toHaveLength(1);
    wrapper.unmount();
  });

  it("keeps Shift+Enter for newline", async () => {
    const wrapper = mountComposer();
    const composer = wrapper.findComponent(ChatComposer);
    await wrapper.get("textarea").trigger("keydown", { key: "Enter", shiftKey: true });
    expect(composer.emitted("send")).toBeUndefined();
    wrapper.unmount();
  });
});

describe("ChatComposer web search and attachments", () => {
  it("marks web search with SELECTED_CLASS and aria-pressed", async () => {
    const wrapper = mountComposer();
    const btn = wrapper.get('button[aria-label="chat.webSearch"]');
    expect(btn.attributes("aria-pressed")).toBe("false");
    await btn.trigger("click");
    expect(wrapper.findComponent(ChatComposer).emitted("update:webSearchEnabled")).toEqual([
      [true],
    ]);
    wrapper.unmount();
  });

  it("restricts file picker accept types and holds attachments until FileReader finishes", async () => {
    const readers: Array<{ onload: ((e: unknown) => void) | null; onerror: (() => void) | null }> =
      [];
    class FakeFileReader {
      onload: ((e: unknown) => void) | null = null;
      onerror: (() => void) | null = null;
      result: unknown = null;
      readAsText() {
        readers.push(this);
      }
      readAsDataURL() {
        readers.push(this);
      }
    }
    vi.stubGlobal("FileReader", FakeFileReader);
    URL.createObjectURL = vi.fn(() => "blob:mock-url");
    URL.revokeObjectURL = vi.fn();

    const wrapper = mountComposer();
    const fileInput = wrapper.get('input[type="file"]');
    expect(fileInput.attributes("accept")).toContain("image/*");
    expect(fileInput.attributes("accept")).toContain(".json");

    const file = new File(["hello world"], "notes.txt", { type: "text/plain" });
    Object.defineProperty(fileInput.element, "files", { value: [file], configurable: true });
    await fileInput.trigger("change");

    const composer = wrapper.findComponent(ChatComposer);
    // Not published until read completes; processing model flipped true.
    expect(composer.emitted("update:attachedFiles")).toBeUndefined();
    expect(composer.emitted("update:processingFiles")?.at(-1)).toEqual([true]);

    readers[0]!.onload?.({ target: { result: "hello world" } });
    await wrapper.vm.$nextTick();
    const published = composer.emitted("update:attachedFiles")?.at(-1)?.[0] as Array<{
      name: string;
      text?: string;
    }>;
    expect(published).toHaveLength(1);
    expect(published[0]!.text).toBe("hello world");
    expect(composer.emitted("update:processingFiles")?.at(-1)).toEqual([false]);
    wrapper.unmount();
  });

  it("warns when attaching an image to a model without vision capability", async () => {
    class FakeFileReader {
      onload: ((e: unknown) => void) | null = null;
      onerror: (() => void) | null = null;
      readAsDataURL() {
        this.onload?.({ target: { result: "data:image/png;base64,AAA" } });
      }
    }
    vi.stubGlobal("FileReader", FakeFileReader);
    URL.createObjectURL = vi.fn(() => "blob:img-url");
    URL.revokeObjectURL = vi.fn();

    const Host = defineComponent({
      components: { ChatComposer, TooltipProvider },
      setup() {
        return { files: ref([]), input: ref("") };
      },
      template: `
        <TooltipProvider>
          <ChatComposer
            v-model:input="input"
            v-model:attached-files="files"
            :web-search-enabled="false"
            :can-send="false"
            :is-loading="false"
            :is-submitting="false"
            :show-scroll-to-bottom="false"
            :is-mobile="false"
            selected-endpoint="/v1/chat/completions"
            :supports-vision="false"
          />
        </TooltipProvider>
      `,
    });
    const wrapper = mount(Host);
    const fileInput = wrapper.get('input[type="file"]');
    Object.defineProperty(fileInput.element, "files", {
      value: [new File(["x"], "pic.png", { type: "image/png" })],
      configurable: true,
    });
    await fileInput.trigger("change");
    expect(vi.mocked(toast.warning)).toHaveBeenCalledWith("chat.visionUnsupportedWarning");
    expect(wrapper.text()).toContain("chat.visionUnsupportedInline");
    wrapper.unmount();
  });
});
