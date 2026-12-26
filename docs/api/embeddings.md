---
pageClass: api-reference kicker-embeddings
aside: false
title: Create Embeddings (/v1/embeddings)
description: "OpenAI-compatible POST /v1/embeddings endpoint with usage accounting and fallback across embedding providers."
---

# Create embeddings

Text embedding vectors, OpenAI-compatible.

::: endpoint POST /v1/embeddings
:::

```bash [Request]
curl http://localhost:8080/v1/embeddings \
  -H "Authorization: Bearer $LLM_PROXY_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "text-embedding-model", "input": ["hello", "world"]}'
```

```python [Request — OpenAI SDK]
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="sk-your-proxy-key")
emb = client.embeddings.create(model="text-embedding-model", input=["hello", "world"])
print(len(emb.data[0].embedding))
```

```json [Response]
{
  "object": "list",
  "data": [
    {"object": "embedding", "index": 0, "embedding": [0.012, -0.031, "…"]},
    {"object": "embedding", "index": 1, "embedding": [0.008, 0.044, "…"]}
  ],
  "model": "text-embedding-model",
  "usage": {"prompt_tokens": 4, "total_tokens": 4}
}
```

## Request fields

`model` (required), `input` (non-empty string, 1–2048 strings, one token-id array,
or 1–2048 token-id arrays), `encoding_format` (`float` default, or `base64`),
`dimensions` (`≥ 1`), `user`.

- `input`: text inputs are converted per provider. Token-id arrays are forwarded
  as-is to OpenAI-compatible upstreams that accept them; text-only providers
  (`gemini`, `ollama`, `cohere`) reject them with a `400 invalid_request_error`
  instead of splitting them into text inputs.
- Gemini sends multi-item input as a single `batchEmbedContents` call, falling back to
  per-item `embedContent` calls only on HTTP 400/401/403/404/405.
- `encoding_format` always matches the client request on the response side: `float`
  returns number arrays and `base64` returns little-endian float32 base64 strings,
  including for providers that only expose one representation.
- Provider-specific controls (for example OpenRouter `input_type`, `provider`,
  `session_id`, `trace`; Ollama `keep_alive`, `truncate`, `options`; Cohere
  `input_type`) are collected from unknown request fields and forwarded only to
  providers that document them. `user` is accepted but not forwarded.

## Response

`{"object":"list","data":[{"object":"embedding","embedding":…,"index":…}],
"model": <alias>}` plus `usage` when the provider reports it. No streaming variant.

`usage` is a documented proxy relaxation from OpenAI's required `usage` object
when the upstream reports no token counts at all: the proxy omits it rather than
fabricating zero tokens (ADR-0043). OpenRouter `usage.cost`, `cost_details` and
`is_byok` are preserved in provider metadata for billing, with `cost: 0` echoed
as zero.

## Provider support

`openai`, the `openai-compatible` family (including DeepSeek, Kimi, MiniMax,
Moonshot, Qwen, xAI, vLLM, SGLang, Chutes, Mistral, NanoGPT, OpenRouter), `gemini`,
and `ollama`. See the [capability matrix](endpoints.md#capability-matrix).

## Related

- [Errors & Rate Limits](errors.md)
