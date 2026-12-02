/**
 * One audit action label for every surface that shows an audit row.
 *
 * The list card, the table and the detail panel used to derive the object three
 * different ways — the list from the last endpoint segment, the detail from the
 * backend's `resource_type` — so the same event read as "Create Pricing" in one
 * place and "Create Config" in another. Both payloads now carry
 * `resource_type`, and this helper is the only place the label is composed.
 */

/** HTTP-method verbs for legacy rows that predate the backend classification. */
const METHOD_VERBS: Record<string, string> = {
  GET: "logs.audit.verbView",
  POST: "logs.audit.verbCreate",
  PUT: "logs.audit.verbUpdate",
  PATCH: "logs.audit.verbUpdate",
  DELETE: "logs.audit.verbDelete",
};

/** The minimal audit fields shared by a list row and a full log. */
export interface AuditActionSource {
  method: string;
  endpoint: string;
  action_category?: string | null;
  resource_type?: string | null;
}

export interface AuditActionLabels {
  translate: (key: string) => string;
  formatActionCategory: (value: string | null | undefined) => string;
  formatResourceType: (value: string | null | undefined) => string;
}

const titleCase = (value: string): string =>
  value.charAt(0).toUpperCase() + value.slice(1).replace(/-/g, " ");

/**
 * Object name from the path, for rows written before `resource_type` existed.
 * Numeric and UUID tail segments are ids, not resources, so they are skipped.
 */
export function resourceFromEndpoint(endpoint: string): string | null {
  const parts = endpoint.split("?")[0]?.split("/").filter(Boolean) ?? [];
  for (let index = parts.length - 1; index >= 0; index -= 1) {
    const part = parts[index];
    if (!part || /^\d+$/.test(part) || /^[0-9a-f-]{16,}$/i.test(part)) continue;
    return titleCase(part);
  }
  return null;
}

/**
 * Human-readable audit action ("Create Provider"), preferring the backend's
 * curated classification and falling back to the HTTP method + path.
 */
export function auditActionLabel(log: AuditActionSource, labels: AuditActionLabels): string {
  if (log.action_category) {
    const verb = labels.formatActionCategory(log.action_category);
    const object = log.resource_type ? labels.formatResourceType(log.resource_type) : null;
    return object ? `${verb} ${object}` : verb;
  }

  const verbKey = METHOD_VERBS[log.method.toUpperCase()];
  const verb = verbKey ? labels.translate(verbKey) : log.method;
  const resource = resourceFromEndpoint(log.endpoint);
  return resource ? `${verb} ${resource}` : verb;
}
