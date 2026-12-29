import { mount } from "@vue/test-utils";
import { beforeEach, describe, expect, it, vi } from "vitest";
import TeamCreateMemberSheet from "./TeamCreateMemberSheet.vue";
import TeamInviteMemberSheet from "./TeamInviteMemberSheet.vue";

vi.mock("vue-i18n", async (importOriginal) => {
  const actual = await importOriginal<typeof import("vue-i18n")>();
  return {
    ...actual,
    useI18n: () => ({ t: (key: string) => key }),
  };
});
vi.mock("@/components/ui/sheet", () => ({
  Sheet: { inheritAttrs: false, template: "<div><slot /></div>" },
  SheetContent: { inheritAttrs: false, template: "<div><slot /></div>" },
  SheetHeader: {
    inheritAttrs: false,
    template: "<div><slot name='title' /><slot name='description' /></div>",
  },
  SheetFooter: { inheritAttrs: false, template: "<div><slot /></div>" },
}));
vi.mock("@/components/ui/select", () => ({
  Select: { inheritAttrs: false, template: "<div><slot /></div>" },
  SelectContent: { inheritAttrs: false, template: "<div><slot /></div>" },
  SelectItem: { inheritAttrs: false, props: ["value"], template: "<div><slot /></div>" },
  SelectTrigger: { inheritAttrs: false, template: "<button type='button'><slot /></button>" },
  SelectValue: { inheritAttrs: false, template: "<span />" },
}));
vi.mock("@/components/common/AccessScopePicker.vue", () => ({
  default: { inheritAttrs: false, template: "<div />" },
}));

const baseCreateProps = {
  open: true,
  username: "",
  password: "",
  confirmPassword: "",
  role: "viewer" as const,
  models: null,
  roleOptions: ["admin", "viewer"] as const,
  roleLabel: (r: string) => r,
  availableModels: [],
  isCreating: false,
};

describe("TeamCreateMemberSheet field errors (F26/F39)", () => {
  beforeEach(() => {
    document.body.innerHTML = "";
  });

  it("marks only the invalid field and leaves other inputs aria-valid", () => {
    const wrapper = mount(TeamCreateMemberSheet, {
      props: { ...baseCreateProps, fieldErrors: { password: "Too short" } },
      attachTo: document.body,
    });

    expect(wrapper.find("#create-username").attributes("aria-invalid")).toBe("false");
    expect(wrapper.find("#create-password").attributes("aria-invalid")).toBe("true");
    expect(wrapper.find("#create-password").attributes("aria-describedby")).toBe(
      "create-password-error"
    );
    expect(wrapper.find("#create-username-error").exists()).toBe(false);
    expect(wrapper.text()).toContain("Too short");
    // Required markers on API-required fields
    const stars = wrapper.findAll("label .text-status-error");
    expect(stars.length).toBeGreaterThanOrEqual(4);
    wrapper.unmount();
  });

  it("renders server errors only in the footer alert, not on inputs", () => {
    const wrapper = mount(TeamCreateMemberSheet, {
      props: { ...baseCreateProps, fieldErrors: {}, serverError: "Username already taken" },
      attachTo: document.body,
    });

    expect(wrapper.find("#create-username").attributes("aria-invalid")).toBe("false");
    expect(wrapper.find("#create-password").attributes("aria-invalid")).toBe("false");
    expect(wrapper.text()).toContain("Username already taken");
    wrapper.unmount();
  });
});

describe("TeamInviteMemberSheet email error (F27)", () => {
  it("renders the email error inline under the email field with aria wiring", () => {
    const wrapper = mount(TeamInviteMemberSheet, {
      props: {
        open: true,
        email: "",
        role: "viewer",
        models: null,
        budgetUsd: null,
        budgetPeriod: "none",
        budgetResetDay: 1,
        roleOptions: ["admin", "viewer"],
        roleLabel: (r: string) => r,
        availableModels: [],
        normalizedBudget: null,
        inviteUrl: "",
        error: null,
        emailError: "Invalid email",
        isInviting: false,
      },
      attachTo: document.body,
    });

    const input = wrapper.find("#invite-email");
    expect(input.attributes("aria-invalid")).toBe("true");
    expect(input.attributes("aria-describedby")).toBe("invite-email-error");
    expect(wrapper.find("#invite-email-error").attributes("role")).toBe("alert");
    expect(wrapper.find("#invite-email-error").element.nextElementSibling).not.toBe(input.element);
    wrapper.unmount();
  });
});
