import { z } from "zod";

/** i18n lookup, passed in so validation copy follows the active locale. */
type Translate = (key: string) => string;

const isHttpUrl = (value: string | null | undefined) => !value || /^https?:\/\/.+/.test(value);

/**
 * Schema for the provider sheet.
 *
 * Built from a translate function rather than module scope: the messages are
 * user-facing (they render inline under the field), so they must follow the
 * active locale like the rest of the form.
 */
export function createProviderFormSchema(t: Translate) {
  const urlError = t("providers.urlInvalid");
  return z.object({
    name: z
      .string()
      .trim()
      .min(1, t("errors.validation.nameRequired"))
      .max(255, t("providers.nameTooLong")),
    type: z.string().min(1, t("providers.typeRequired")),
    api_key: z.string().optional().default(""),
    base_url: z.string().optional().default("").refine(isHttpUrl, urlError),
    icon_url: z.string().optional().nullable().refine(isHttpUrl, urlError),
    native_web_search: z.boolean().optional().default(false),
  });
}

export type ProviderFormSchema = ReturnType<typeof createProviderFormSchema>;
export type ProviderFormValues = z.infer<ProviderFormSchema>;
