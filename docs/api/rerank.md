---
pageClass: api-reference kicker-rerank
aside: false
title: "Rerank Documents (/v1/rerank)"
description: "Cohere v1-compatible POST /v1/rerank endpoint for document reranking across Cohere, OpenRouter, Jina and compatible upstreams."
---

# Rerank documents

Score a document list against a query and get the most relevant documents back,
highest score first. Cohere-compatible.

::: endpoint POST /v1/rerank
:::

`POST /v1/rerank` is the only client route. Cohere's v2 wire (`POST /v2/rerank`)
differs from this normalized v1-shaped contract (string-only documents, usage in
`meta`, no `return_documents`), so `/v2/rerank` is not registered as an alias and
Cohere's v2 SDK is not a drop-in client for this endpoint.

```bash [Request]
curl http://localhost:8080/v1/rerank \
  -H "Authorization: Bearer $LLM_PROXY_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "cohere/rerank-v3.5",
    "query": "What is the capital of France?",
    "documents": [
      "Paris is the capital of France.",
      "Berlin is the capital of Germany."
    ],
    "top_n": 1
  }'
```

```json [Response]
{
  "id": "gen-rerank-1234567890-abc",
  "model": "cohere/rerank-v3.5",
  "provider": "Cohere",
  "results": [
    {
      "index": 0,
      "relevance_score": 0.98,
      "document": {"text": "Paris is the capital of France."}
    }
  ],
  "usage": {"total_tokens": 150, "search_units": 1, "cost": 0.001}
}
```

## Request fields

`model` (required), `query` (required), `documents` (required, non-empty).

- `query` is a string, or a structured `{text?, image?}` object for multimodal
  models such as Jina `jina-reranker-m0`. A `cohere` provider rejects a non-string
  query with `400`.
- `documents` entries are plain strings, or structured objects with `text` and/or
  `image` (a remote URL or base64 data URI) for multimodal rerankers. A document
  object without either is rejected with a `422`.
- `top_n` (`≥ 1`) caps how many documents come back. A value larger than the
  document count is clamped to the document count. Omitted, the upstream's own
  default applies.
- `return_documents`: `false` omits `document` from every result (indexes and
  scores only); `true` guarantees each result carries its document, using the
  upstream echo or filling it from the request's `documents` by index. Omitted,
  the upstream's own default applies. This projection is applied by the proxy
  and not forwarded upstream.
- `user` is accepted and forwarded to providers that document it for this
  endpoint (OpenRouter); providers that do not (Cohere) never receive it.

OpenRouter also documents `provider` (its routing block), `session_id` and
`trace`; Jina documents `max_doc_length` and `return_embeddings`. They are
accepted here and forwarded only to the providers that document them (the Jina
options are exempted when the rerank upstream host is `jina.ai`).

Cohere's v2-only knobs are accepted and forwarded to a `cohere` provider:
`max_tokens_per_doc` (truncate long documents), `priority` (admission order) and
`relevant_spans` (`{mode: enabled|disabled, threshold?, max_spans?}`, Rerank 5
and newer; enable it to receive the spans that drove each score on
`results[].relevant_spans`). Cohere v1-only ranking controls (`rank_fields`,
`max_chunks_per_doc`) are declared on the wire for v1-compatible upstreams, and a
`cohere` provider rejects them with `400` instead of silently dropping ranking
semantics.

Structured documents are open-ended: extra keys documented by the upstream are
passed through.

## Response

`results` carries `index` (position in the request's `documents` list),
`relevance_score` (higher is better) and, unless suppressed, the `document`
echoed by the upstream. When the request enabled `relevant_spans` and the
upstream reported them, `relevant_spans` is included verbatim as the upstream's
`{start, end, score}` objects. `id` appears when the upstream reports one, and
`provider` when a router (OpenRouter) names the provider that answered.
`results[].embedding` is echoed when the upstream returns embeddings (for
example Jina with `return_embeddings: true`).

`usage` is reported when the upstream sends one, in one vocabulary across
providers: `total_tokens`, `search_units` and, on a provider that reports it,
the billed `cost` (including a legitimate `cost: 0`). OpenRouter states those
keys itself; Cohere's `meta.tokens`, `meta.billed_units` (billed input tokens
fallback) and `meta.billed_units.search_units` are mapped onto them, and any
other key a provider adds to its usage block is omitted from the client
response. When the upstream is Cohere, its raw `meta` block is also echoed.

There is no streaming variant: rerank answers in a single JSON body. Errors on
this path use Cohere's top-level `{"message": ...}` envelope. A provider-reported
`cost` is used for billing in preference to the proxy's own price estimate.

## Provider support

`cohere` (its native `/v2/rerank`, e.g. `rerank-v3.5`, `rerank-v5.0-pro`),
`openrouter` (its `/api/v1/rerank` route, e.g. `cohere/rerank-v3.5`,
`cohere/rerank-4-fast`, `cohere/rerank-4-pro`) and the `openai-compatible`
family, whose `/rerank` route is resolved from the provider's base URL (or a
`rerank` entry in its `endpoint_base_urls`), such as vLLM, SGLang, Jina or a
self-hosted Cohere-compatible server. Native Cohere v2 refuses image-only or
structured documents, structured queries and v1-only ranking controls with
`400`. See the
[capability matrix](endpoints.md#capability-matrix).

The named model must carry the `supports_rerank` flag; a request naming a model
without it is rejected with a `400 invalid_request_error` before any provider is
called.

## Related

- [Errors & Rate Limits](errors.md)
