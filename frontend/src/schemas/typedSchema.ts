import type { TypedSchema } from "vee-validate";
import type { z } from "zod";

/**
 * Adapt a Zod schema to vee-validate's TypedSchema contract.
 *
 * vee-validate only recognises a typed schema (Yup-shaped or its own
 * `VVTypedSchema`). A plain validator function passed as `validationSchema` is
 * treated as an object schema with no keys, so every submit passes and the
 * invalid payload reaches the API — the bug this adapter exists to prevent.
 * `@vee-validate/zod` is not used because it still reads Zod v3 internals
 * (`_def.defaultValue()`), which Zod v4 removed.
 */
export function zodTypedSchema<TSchema extends z.ZodType>(
  schema: TSchema
): TypedSchema<z.input<TSchema>, z.output<TSchema>> {
  return {
    __type: "VVTypedSchema",
    async parse(values) {
      const result = await schema.safeParseAsync(values);
      if (result.success) {
        return { value: result.data, errors: [] };
      }
      return {
        // `path` is dotted because vee-validate maps an error back to the field
        // path it registered (`base_url`, not `["base_url"]`).
        errors: result.error.issues.map((issue) => ({
          path: issue.path.map(String).join("."),
          errors: [issue.message],
        })),
      };
    },
  };
}
