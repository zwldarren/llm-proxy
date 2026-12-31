---
description: "Issue, rotate, and revoke SHA-256 hashed proxy API keys with model allowlists, USD spending budgets, and per-key RPM/TPM rate limits."
---

# API Keys

Applications use API keys to call the proxy. Create one per client, service, or
environment so you can revoke, budget, and rate-limit them independently.

![API keys screen](../screenshots/api-keys.png)

## Creating a key

**API Keys → Create API Key**. Fields:

| Field | Meaning |
| --- | --- |
| **Name** | Unique identifier for the key (1–255 chars), for example `prod-backend` |
| **Allowed models** | No selection allows all models; an explicitly empty selection denies all. For non-admins, the selection must be a subset of the user's own model allowlist |
| **Allowed MCP servers** | No selection allows all MCP servers. **Admin only**; for viewers this field is ignored (all servers allowed) |
| **Expires at** | Optional ISO 8601 timestamp; leave empty for no expiry |
| **Budget** | Optional USD cap with a period: `daily`, `weekly`, `monthly`, or lifetime (no period, counts since the last reset) |
| **Budget reset day** | 1–31, only for monthly budgets; default is the 1st (UTC) |
| **Rate limit (RPM)** | Optional per-key requests-per-minute cap. **Admin only**; setting it as a viewer returns 403. To cap a member's keys, use the account rate limit in [Team](users.md#account-rate-limits) |

The plaintext key (`sk-` followed by 64 hex characters) is shown **once**, in a
dialog that requires you to confirm "I have saved the key". The proxy does not store
the plaintext key; if you lose it, delete the key and create a new one.

::: warning Keys are owner-scoped
Even admins see only their own keys in **API Keys**. To manage another user's
access, use [Team](users.md) or ask them to create their own key.
:::

## Budgets

Budgets are enforced at request time. When the current window's spend reaches the
cap, further requests fail with **HTTP 429** and error code `budget_exceeded` (an
admin-configured account budget returns `user_budget_exceeded`).

Only requests that can incur spend are checked. Other read requests (`GET`/`HEAD`
under `/v1/*`, such as stored responses, files, and batch listings) still
authenticate and count against rate limits, but never fail for budget.
`GET /v1/models` is public by default; when **Require API Key for /v1/models** is
enabled, the same read rules apply, so a spent-out key can still list models.

Window semantics are UTC calendar-based:

| Period | Window start |
| --- | --- |
| `daily` | 00:00 UTC |
| `weekly` | Monday 00:00 UTC (ISO week) |
| `monthly` | The configured reset day (default 1st), clamped to the end of shorter months |
| lifetime (`null`) | Since the last manual reset, or since the key was created |

The effective window start is the later of the calendar boundary and the last manual
reset. Budget checks fail closed: if spend cannot be read, the request is rejected.

- Reset: clicking **Reset** on a key stamps the reset time so the window counts only
  usage after that point, unblocking a budget-limited key. Key budgets are
  self-service: the owner can raise, lower, clear, or reset them at any time.
- Account budgets: an admin can also set a per-user cap that spans all of that
  user's keys. Account budgets can only be reset from **Team**; see
  [Users & Roles](users.md#account-budgets).

::: note Reporting range vs enforced window
The usage sheet lets you pick a date range for inspection; the budget itself always
follows the UTC calendar window above.
:::

## Rate limits, expiry, and allowlists

- **Rate limit (RPM)** applies a sliding-window requests-per-minute limit per key.
  Admins set it on their own keys; member-wide caps are configured in
  [Team](users.md#account-rate-limits).
- **Expires at** disables the key automatically once the timestamp passes.
- **Allowed models** and **Allowed MCP servers** are checked per request. A model
  outside the allowlist is rejected before any upstream call. The allowlist also
  filters `GET /v1/models` when **Require API Key for /v1/models** is enabled. The
  MCP allowlist is enforced per server, not per tool: once a server is allowed, its
  tool calls are forwarded verbatim.

## Managing keys

| Action | Effect |
| --- | --- |
| **Edit** | Update name, allowlists, expiry, budget, rate limit, or active status |
| **Disable** | Requests with the key are rejected immediately |
| **Delete** | Permanent; usage history is retained |

::: tip Rotation
Create the replacement key, update your client, then delete the old key. The old
key keeps working until it is disabled or deleted, so rotation needs no downtime.
:::

## Related

- [Users & Roles](users.md): account budgets and model allowlists per user
- [Errors & Rate Limits](../api/errors.md): the exact 429 responses clients see
- [Cost Control](../guides/cost-control.md): a practical budgeting workflow
