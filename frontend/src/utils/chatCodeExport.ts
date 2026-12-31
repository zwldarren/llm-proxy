/**
 * Client-side copy snippets for RunInspector. Both snippets read the secret
 * from `LLM_PROXY_API_KEY` rather than embedding cookies or pasted API keys.
 */

export interface CodeSnippetInput {
  baseUrl: string;
  endpoint: string;
  payload: Record<string, unknown>;
}

/** Normalize `/chat/completions` and `/v1/chat/completions` to `/v1/...`. */
export function normalizeV1Path(endpoint: string): string {
  const trimmed = endpoint.trim().replace(/^\/+/, "");
  const rest = trimmed === "v1" ? "" : trimmed.startsWith("v1/") ? trimmed.slice(3) : trimmed;
  return rest ? `/v1/${rest}` : "/v1";
}

export function buildCurlSnippet({ baseUrl, endpoint, payload }: CodeSnippetInput): string {
  const url = `${baseUrl.replace(/\/+$/, "")}${normalizeV1Path(endpoint)}`;
  // In POSIX single-quoted strings a quote closes the string, escapes, reopens.
  const shellJson = JSON.stringify(payload, null, 2).replace(/'/g, "'\\''");
  const flags = payload["stream"] !== false ? "-N -sS" : "-sS";
  return [
    `curl ${flags} -X POST "${url}" \\`,
    `  -H "Authorization: Bearer $LLM_PROXY_API_KEY" \\`,
    `  -H "Content-Type: application/json" \\`,
    `  -d '${shellJson}'`,
  ].join("\n");
}

/** Render a JSON value as an editable Python literal (True/False/None). */
export function toPythonLiteral(value: unknown, indent = 0): string {
  const pad = "  ".repeat(indent);
  const childPad = "  ".repeat(indent + 1);
  if (value === null || value === undefined) return "None";
  if (typeof value === "boolean") return value ? "True" : "False";
  if (typeof value === "number") return Number.isFinite(value) ? String(value) : "None";
  if (typeof value === "string") {
    // JSON.stringify uses double quotes and escapes valid in Python strings.
    return JSON.stringify(value).replace(/\\u2028|\\u2029/g, " ");
  }
  if (Array.isArray(value)) {
    if (value.length === 0) return "[]";
    const items = value.map((v) => `${childPad}${toPythonLiteral(v, indent + 1)}`);
    return `[\n${items.join(",\n")}\n${pad}]`;
  }
  const entries = Object.entries(value as Record<string, unknown>);
  if (entries.length === 0) return "{}";
  const lines = entries.map(
    ([k, v]) => `${childPad}${toPythonLiteral(k)}: ${toPythonLiteral(v, indent + 1)}`
  );
  return `{\n${lines.join(",\n")}\n${pad}}`;
}

export function buildPythonSnippet({ baseUrl, endpoint, payload }: CodeSnippetInput): string {
  const url = `${baseUrl.replace(/\/+$/, "")}${normalizeV1Path(endpoint)}`;
  const header = [
    "import json",
    "import os",
    "import requests",
    "",
    `url = ${JSON.stringify(url)}`,
    'api_key = os.environ["LLM_PROXY_API_KEY"]',
    'headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}',
    `payload = ${toPythonLiteral(payload)}`,
    "",
  ];

  if (payload["stream"] === true) {
    return [
      ...header,
      "with requests.post(url, headers=headers, json=payload, stream=True, timeout=(15, 300)) as response:",
      "    response.raise_for_status()",
      "    for raw_line in response.iter_lines(decode_unicode=True):",
      "        if not raw_line or not raw_line.startswith('data:'):",
      "            continue",
      "        data = raw_line[5:].strip()",
      "        if data == '[DONE]':",
      "            break",
      "        print(json.dumps(json.loads(data), ensure_ascii=False))",
    ].join("\n");
  }

  return [
    ...header,
    "response = requests.post(url, headers=headers, json=payload, timeout=(15, 180))",
    "response.raise_for_status()",
    "print(json.dumps(response.json(), ensure_ascii=False, indent=2))",
  ].join("\n");
}
