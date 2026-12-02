import { mount } from "@vue/test-utils";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { defineComponent, h } from "vue";
import { useForm, type FormContext } from "vee-validate";
import { createProviderFormSchema, type ProviderFormValues } from "./providerForm";
import { zodTypedSchema } from "./typedSchema";

/**
 * Regression guard for the provider sheet's validation wiring.
 *
 * vee-validate treats a plain validator function as an object schema with no
 * keys, so the sheet submitted an empty payload and the console's first
 * interaction with a new instance was an HTTP 422. These tests run the real
 * `useForm` + adapter pair: the empty form must never reach the submit handler,
 * and the error must land on the `name` path the input renders.
 */
const submitSpy = vi.fn();
let formErrors: FormContext<ProviderFormValues>["errors"];
let setFieldValue: FormContext<ProviderFormValues>["setFieldValue"];

const Harness = defineComponent({
  setup() {
    const {
      handleSubmit,
      errors,
      setFieldValue: setValue,
    } = useForm<ProviderFormValues>({
      validationSchema: zodTypedSchema(createProviderFormSchema((key) => key)),
      initialValues: {
        name: "",
        type: "openai",
        api_key: "",
        base_url: "",
        icon_url: null,
      },
    });
    formErrors = errors;
    setFieldValue = setValue;
    return () => h("form", { onSubmit: handleSubmit(submitSpy) }, [h("input", { id: "name" })]);
  },
});

async function submit() {
  const wrapper = mount(Harness);
  await wrapper.get("form").trigger("submit");
  await new Promise((resolve) => setTimeout(resolve, 30));
  return wrapper;
}

describe("provider form validation", () => {
  beforeEach(() => {
    submitSpy.mockClear();
  });

  it("blocks an empty submit and reports the name error", async () => {
    await submit();
    expect(submitSpy).not.toHaveBeenCalled();
    expect(formErrors.value.name).toBe("errors.validation.nameRequired");
  });

  it("blocks a whitespace-only name", async () => {
    const wrapper = mount(Harness);
    setFieldValue("name", "   ");
    await wrapper.get("form").trigger("submit");
    await new Promise((resolve) => setTimeout(resolve, 30));
    expect(submitSpy).not.toHaveBeenCalled();
  });

  it("rejects a malformed base URL", async () => {
    const wrapper = mount(Harness);
    setFieldValue("name", "openrouter");
    setFieldValue("base_url", "not-a-url");
    await wrapper.get("form").trigger("submit");
    await new Promise((resolve) => setTimeout(resolve, 30));
    expect(submitSpy).not.toHaveBeenCalled();
    expect(formErrors.value.base_url).toBe("providers.urlInvalid");
  });

  it("submits a valid form", async () => {
    const wrapper = mount(Harness);
    setFieldValue("name", "openrouter");
    await wrapper.get("form").trigger("submit");
    await new Promise((resolve) => setTimeout(resolve, 30));
    expect(submitSpy).toHaveBeenCalledTimes(1);
  });
});
