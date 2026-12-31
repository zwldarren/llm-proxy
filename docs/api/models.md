---
pageClass: api-reference kicker-models
aside: false
title: List Models (/v1/models)
description: "List the proxy's models via GET /v1/models. Public by default; enable Require API Key for /v1/models to require an API key and filter the list by its allowlist."
---

# List models

List the models configured on the proxy.

::: endpoint GET /v1/models
Public by default: no credential is required and every configured model is
listed. Enable **Require API Key for /v1/models** under **Settings → Security
Policy** to require an API key and filter the list by that key's model
allowlist. `/v1/*` never accepts a console JWT; the rule applies when
authentication is enabled for this route.
:::

```bash [Request]
curl http://localhost:8080/v1/models
```

With **Require API Key for /v1/models** enabled:

```bash [Request — authenticated]
curl http://localhost:8080/v1/models \
  -H "Authorization: Bearer $LLM_PROXY_KEY"
```

```python [Request — OpenAI SDK]
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="sk-your-proxy-key")
for model in client.models.list():
    print(model.id)
```

```json [Response]
{
  "object": "list",
  "data": [
    {"id": "my-model", "provider": "openai-prod", "object": "model"},
    {"id": "auto", "provider": "routing", "object": "model"}
  ]
}
```

## Response

- `provider` is the highest-priority provider for that model.
- With **Require API Key for /v1/models** enabled, the list is filtered by the API
  key's allowlist (`null` = all, `[]` = nothing). With the setting off (the
  default), the list contains every configured model regardless of any credential
  sent.
- `auto`, `fast`, `best` appear with `"provider": "routing"` when smart routing is
  enabled.
- No `created`/`owned_by` fields and no pagination.

## Related

- [Virtual Models & Routing](routing.md): the `auto` / `fast` / `best` virtual models
- [Endpoint Index](endpoints.md): every route, including `GET /v1/protocols`
