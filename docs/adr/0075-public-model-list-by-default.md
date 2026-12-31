# The model list is public by default

## Status

Accepted (2026-12). Amends ADR-0064's rules that a read keeps every gate step and
that no path allowlist may bypass the gate, for `GET`/`HEAD /v1/models` only.

## Context

The model list is the first request most clients make. Some clients (and simple
deployment checks) assume model discovery needs no credential, so a proxy that
answers 401 there looks unreachable even though its LLM endpoints are fine.

Until now `GET /v1/models` required an API key and filtered the list by that key's
allowlist. ADR-0064 had rejected path allowlists and bypassing the gate on reads:
a budget cap has to keep checking every request that can spend, and a read still
has to authenticate and rate limit. That ruling protected spend and auth; it did
not decide whether model discovery is a public page.

## Decision

**`GET`/`HEAD /v1/models` is public by default. The operator can require an API
key with `SecurityParams.models_endpoint_auth_required` (off by default).**

- The policy is one predicate, `models_endpoint_is_public(method, config_manager)`
  in `api/models_endpoint.py`, consulted by both the `/v1/*` auth middleware and
  the route dependency `require_models_endpoint_auth`. The middleware matches
  `/v1/models` and its trailing-slash redirect variant; `GET` and `HEAD` both
  count as reads.
- With the setting off, the middleware lets the request through before key
  extraction, so authentication, rate limit, lockout and rejection rows are
  skipped, and the handler lists every configured model (plus the virtual routing
  models). The list is not keyed, so no allowlist filters it.
- With the setting on, `/v1/models` runs the same `GET`/`HEAD` read policy as every
  other read: key verification, per-key RPM, IP lockout and the last-used claim
  run, the budget step stays off (ADR-0064), and the list is filtered by the
  presenting key's model allowlist. A request without a valid key is rejected by
  the gate, or by the route dependency when the middleware is absent.
- The route dependency reads the required `config_manager()` service, not
  `config_manager_or_none()`: a missing lifespan raises instead of resolving the
  code default (public) and admitting anonymous traffic.
- The published OpenAPI document marks the operation's security as optional:
  `[{}, {"ApiKeyBearer": []}, {"ApiKeyHeader": []}]`.

## Alternatives rejected

- **Leaving `/v1/models` authenticated but returning the full catalogue to any
  key.** Operators who disable authentication want discovery without credentials;
  a keyed list that ignores the allowlist makes the security model murkier than
  either mode.
- **Making the endpoint unconditionally public.** A deployment exposed to
  untrusted networks needs to require a key without patching the proxy; the
  setting is the existing Security Policy section's job.
- **Exempting every `GET`/`HEAD` route.** Reads such as stored responses, files
  and batch listings are per-key data and must stay behind authentication;
  ADR-0064 keeps them inside the gate.

## Consequences

- An unauthenticated caller can read the configured model names and providers.
  That is the price of public discovery; the list carries no keys or spend data.
  Enable **Require API Key for /v1/models** on instances reachable from untrusted
  networks.
- While public, `/v1/models` is outside the per-key rate limit, IP lockout and
  audit rejection logging, and it answers an invalid key the same way as no key.
- `HEAD /v1/models` follows the same public policy as `GET`, matching the read
  policy's method set. The route registers only `GET`, so an anonymous `HEAD`
  gets 405 from routing instead of 401 from the gate.
- ADR-0064's statements that reads keep every auth step and that no path
  allowlist may bypass the gate no longer apply to `/v1/models`; they still govern
  every other read and every other path.
