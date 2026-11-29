---
pageClass: api-openapi
aside: false
---

# OpenAPI Specification

Machine-readable OpenAPI specification for the client-facing `/v1` endpoints.

::: info Scope
This specification covers the `/v1` HTTP API only. Admin endpoints (`/api/*`), the MCP
proxy (`/servers/*`), and compatibility path aliases (`/v1/v1/...`, trailing slashes) are
excluded. WebSocket endpoints (`WS /v1/responses`, `WS /v1/realtime`) are not part of
OpenAPI. See [Streaming](streaming.md) and the [Endpoint Index](endpoints.md).
:::

<OASpec groupByTags hideBranding />
