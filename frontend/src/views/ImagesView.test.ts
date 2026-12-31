import { mount } from "@vue/test-utils";
import { createPinia, setActivePinia } from "pinia";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { defineComponent, h } from "vue";

vi.mock("vue-i18n", () => ({
  useI18n: () => ({ t: (key: string) => key }),
  createI18n: vi.fn(() => ({})),
}));

vi.mock("vue-router", () => ({
  useRouter: () => ({ push: vi.fn() }),
  RouterLink: {
    props: ["to"],
    setup(_, { slots }) {
      return () => h("a", { class: "router-link" }, slots.default?.());
    },
  },
}));

vi.mock("@/router", () => ({
  default: { beforeEach: vi.fn(), afterEach: vi.fn(), currentRoute: { value: {} } },
}));

vi.mock("vue-sonner", () => ({
  toast: { success: vi.fn(), error: vi.fn(), warning: vi.fn(), info: vi.fn() },
}));

const catalogMock = vi.hoisted(() => ({ getModels: vi.fn() }));
vi.mock("@/services/api/catalog", () => ({
  catalogApi: { getModels: catalogMock.getModels },
}));

vi.mock("@/services/api/images", () => ({
  imagesApi: { generateImage: vi.fn(), editImage: vi.fn() },
}));

vi.mock("@/stores/models", () => ({
  useModelStore: () => ({ models: [], fetchModels: vi.fn().mockResolvedValue(undefined) }),
}));

vi.mock("@/stores/auth", () => ({
  useAuthStore: () => ({ isAdmin: true, isAuthenticated: true }),
}));

import { HttpError } from "@/services/http";
import { imagesApi } from "@/services/api/images";
import { toast } from "vue-sonner";
import { TooltipProvider } from "@/components/ui/tooltip";
import ImagesView from "./ImagesView.vue";

const AppLayoutStub = defineComponent({
  name: "AppLayout",
  setup(_, { slots }) {
    return () => h("div", [slots.header?.(), slots.default?.()]);
  },
});

function render() {
  const Host = defineComponent({
    components: { ImagesView, TooltipProvider },
    template: `<TooltipProvider><ImagesView /></TooltipProvider>`,
  });
  return mount(Host, {
    attachTo: document.body,
    global: {
      plugins: [createPinia()],
      stubs: {
        AppLayout: AppLayoutStub,
        ImagesSettings: true,
        RunInspector: true,
      },
    },
  });
}

async function flush(ms = 20) {
  await new Promise((r) => setTimeout(r, ms));
}

async function uploadToInput(input: HTMLInputElement | undefined, name: string) {
  const file = new File(["pixels"], name, { type: "image/png" });
  Object.defineProperty(input!, "files", { value: [file], configurable: true });
  input!.dispatchEvent(new Event("change", { bubbles: true }));
  await flush(30);
}

beforeEach(() => {
  setActivePinia(createPinia());
  localStorage.clear();
  vi.clearAllMocks();
  catalogMock.getModels.mockResolvedValue([
    { name: "gpt-image-1.5", provider_names: ["OpenAI"], capabilities: ["image_generation"] },
  ]);
});

afterEach(() => {
  document.body.innerHTML = "";
});

describe("ImagesView parameter truth and lifecycle", () => {
  it("renders a header picker and endpoint chip that share one surface metric", async () => {
    const wrapper = render();
    await flush();

    const header = wrapper.find("header");
    expect(header.find("h1").classes()).toContain("sr-only");
    const picker = header.find("[data-slot='select-trigger']");
    const endpoint = header.find("div[title='chat.protocolEndpoint']");
    expect(picker.exists()).toBe(true);
    expect(endpoint.exists()).toBe(true);
    for (const el of [picker, endpoint]) {
      expect(el.classes()).toContain("h-9");
      expect(el.classes()).toContain("bg-transparent");
      expect(el.classes()).toContain("dark:bg-transparent");
      expect(el.classes()).toContain("px-2.5");
      expect(el.classes()).toContain("text-xs");
    }
    wrapper.unmount();
  });

  it("blocks a mask-only submit and explains the missing reference image", async () => {
    const wrapper = render();
    await flush();
    await wrapper.find("textarea").setValue("replace the sky");

    const fileInputs = wrapper.findAll<HTMLInputElement>("input[type='file']");
    await uploadToInput(fileInputs[1].element, "mask.png");

    expect(wrapper.find("[data-test='mask-needs-base-hint']").exists()).toBe(true);
    const create = wrapper.find<HTMLButtonElement>("[data-test='image-create-button']");
    expect(create.element.disabled).toBe(true);
    await create.trigger("click");
    expect(imagesApi.editImage).not.toHaveBeenCalled();
    expect(imagesApi.generateImage).not.toHaveBeenCalled();
    wrapper.unmount();
  });

  it("sends the mask to the edits endpoint once a reference image is present", async () => {
    vi.mocked(imagesApi.editImage).mockResolvedValue({ created: 1, data: [] });
    const wrapper = render();
    await flush();
    await wrapper.find("textarea").setValue("replace the sky");

    const fileInputs = wrapper.findAll<HTMLInputElement>("input[type='file']");
    await uploadToInput(fileInputs[0].element, "base.png");
    await uploadToInput(fileInputs[1].element, "mask.png");

    await wrapper.find("[data-test='image-create-button']").trigger("click");
    await flush();
    expect(imagesApi.editImage).toHaveBeenCalledTimes(1);
    const [body] = vi.mocked(imagesApi.editImage).mock.calls[0];
    expect(body.mask?.image_url).toMatch(/^data:/);
    expect(imagesApi.generateImage).not.toHaveBeenCalled();
    wrapper.unmount();
  });

  it("aborts an in-flight generation from the Stop button and settles to stopped", async () => {
    vi.mocked(imagesApi.generateImage).mockImplementation(
      (_body, options) =>
        new Promise((_resolve, reject) => {
          options?.signal?.addEventListener("abort", () => {
            reject(new DOMException("Aborted", "AbortError"));
          });
        })
    );
    const wrapper = render();
    await flush();
    await wrapper.find("textarea").setValue("a lighthouse");

    await wrapper.find("[data-test='image-create-button']").trigger("click");
    await flush(0);
    const stop = wrapper.find("[data-test='image-stop-button']");
    expect(stop.exists()).toBe(true);

    await stop.trigger("click");
    await flush();
    expect(wrapper.find("[data-test='image-stopped-card']").exists()).toBe(true);
    expect(wrapper.find("[data-test='image-error-card']").exists()).toBe(false);
    wrapper.unmount();
  });

  it("renders HTTP status, request id, logs link and retry on failure without a duplicate toast", async () => {
    vi.mocked(imagesApi.generateImage).mockImplementation(async (_body, options) => {
      options?.onHeaders?.({ httpStatus: 502, requestId: "req-img-9" });
      throw new HttpError(502, "Bad Gateway", {
        error: { message: "Provider timeout after 120s: upstream gateway unreachable" },
      });
    });
    const wrapper = render();
    await flush();
    await wrapper.find("textarea").setValue("a lighthouse");

    await wrapper.find("[data-test='image-create-button']").trigger("click");
    await flush();

    const card = wrapper.find("[data-test='image-error-card']");
    expect(card.exists()).toBe(true);
    expect(card.text()).toContain("Provider timeout after 120s: upstream gateway unreachable");
    expect(card.text()).toContain("HTTP 502");
    expect(card.text()).toContain("req-img-9");
    expect(wrapper.find("[data-test='image-retry-button']").exists()).toBe(true);
    expect(toast.error).not.toHaveBeenCalled();
    wrapper.unmount();
  });

  it("preserves non-square output geometry with object-contain instead of square cropping", async () => {
    vi.mocked(imagesApi.generateImage).mockResolvedValue({
      created: 1,
      data: [{ b64_json: btoa("fake-image-bytes") }],
    });
    const wrapper = render();
    await flush();
    await wrapper.find("textarea").setValue("wide banner");

    await wrapper.find("[data-test='image-create-button']").trigger("click");
    await flush();

    const img = wrapper.find("section[aria-labelledby='images-results-heading'] img");
    expect(img.classes()).toContain("object-contain");
    Object.defineProperty(img.element, "naturalWidth", { value: 1536 });
    Object.defineProperty(img.element, "naturalHeight", { value: 1024 });
    await img.trigger("load");

    const previewButton = wrapper.find("button[aria-label='images.previewImage']");
    expect(previewButton.exists()).toBe(true);
    expect(previewButton.attributes("style") ?? "").toContain("aspect-ratio: 1536 / 1024");
    wrapper.unmount();
  });
});
