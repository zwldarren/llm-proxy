---
description: "Explore the LLM Proxy Vue 3 admin console: usage dashboards, request logs, playground, providers, model mappings, API keys, MCP servers, and settings."
---

# Admin Console Overview

The admin console is served directly by the proxy. Open `http://localhost:8080`
(or your proxy's URL) in a browser. This page summarizes each screen; every
configuration screen has its own documentation page.

![Settings screen](../screenshots/settings.png)

## Signing in

| Situation | What you see |
| --- | --- |
| No account exists yet | **Create Admin Account** (`/setup`). Choose any username; the account is created with the `admin` role |
| Normal sign-in | **Sign in to LLM Proxy** (`/login`) |
| Admin created your account, or reset your password | **Set a New Password** (`/force-change-password`). Other screens stay blocked until you change it |

Passwords must be 8–72 characters with at least one uppercase letter, one lowercase
letter, one digit, and one special character. Failed logins are throttled per IP.
Account lockout is available and **off by default** (see
[Server Settings](settings.md#security-rate-limiting)).

::: info Two different credentials
Your console login works only on `/api/*` endpoints. When the Chat and Images
playgrounds call `/v1/*`, they use a short-lived session API key managed
automatically by the browser. Client traffic uses the API keys you create in
**API Keys**. See [API Keys](api-keys.md).
:::

## What each role can do

| Capability | `admin` | `viewer` |
| --- | --- | --- |
| Usage dashboard | Everything | Only their own usage |
| Logs | All rows, **Audit Logs** tab, integrity verification | Only their own rows |
| Models screen | Model management, bulk import and batch edit | Read-only catalog |
| Providers, MCP Servers, Team | Full control | Hidden (403 on the API) |
| API keys | Own keys, all fields | Own keys; MCP allowlist allowed, no per-key rate limit |
| Account rate limit | Set per member in Team | Enforced, read-only |
| Settings | All sections | Hidden (admin only) |
| Account (profile, preferences, sign-in & security) | Own | Own |
| Playgrounds (Chat, Images) | Yes | Yes |

## Navigation map

| Screen | What you do there |
| --- | --- |
| **Search** (`⌘K` / `Ctrl K`) | Command palette: jump to any console page or a recent log |
| **Usage** (`/`) | Spend, tokens, success rate, latency, throughput, and cache savings in the browser's local timezone; trends, provider and model breakdowns, a compact plans & quota summary strip (admin), and links into Logs that keep the selected date range and model. Until the first request, a four-step checklist replaces the dashboard |
| **Logs** (`/logs`) | Inspect individual requests with keyboard navigation, the audit trail, MCP calls, web-search calls, and routing-judge calls |
| **Models** (`/models`) | Model mappings, capability flags, context sizes, pricing, metadata/pricing sync, bulk import from an upstream provider, and batch edit/delete |
| **Providers** (`/config/providers`) | Add and edit upstream providers, API keys, base URLs, custom headers, endpoint overrides; review full **Plans & quota** windows and balances above the list (admin) |
| **API Keys** (`/config/api-keys`) | Create and manage keys for your clients: budgets, limits, allowlists, expiry |
| **MCP Servers** (`/config/mcp-servers`) | Attach MCP servers (stdio or HTTP) and expose their tools to models |
| **Team** (`/team`) | Create members, assign roles, per-user model allowlists, account budgets, and account rate limits |
| **Chat** (`/chat`) | Playground: test any model with streaming, tools, vision, and reasoning |
| **Images** (`/images`) | Playground: image generation and edits |
| **Instance sign-in** (`/config/console-auth`) | Instance-wide sign-in policy: public URL, email delivery (SMTP or Resend), OIDC providers, forced admin 2FA |
| **Settings** (`/config/settings`) | Logging, web search, and all server-wide policy sections (admin only) |
| **Account** (`/account`) | Your identity: username, email, role, budget, and current session |
| **Preferences** (`/account/preferences`) | Theme and language (stored in this browser) and your own tracing backends |
| **Sign-in & security** (`/account/security`) | Your passkeys, password, two-factor authentication, linked providers, and current session |
| **Settings → About** | Version and update check |

![Chat playground](../screenshots/chat.png)

## Logs tabs

| Tab | Contents |
| --- | --- |
| **Proxy Logs** | One row per request: timestamp, key/user, model, provider, status, TTFT, duration, tokens, cost |
| **Audit Logs** | Admin operations and security events, with **Verify Integrity** (hash-chain check, admin only) |
| **MCP Calls** | MCP server, operation, resource, status, duration |
| **Web Search** | Query, provider, result count, status, duration |
| **Judge Calls** | Routing-judge calls: judge model, provider, resolved upstream model, tokens, cost, status, duration |

## Keyboard shortcuts

| Shortcut | Where | Action |
| --- | --- | --- |
| `⌘K` / `Ctrl K` | Everywhere | Open the command palette (pages and recent logs) |
| `/` | Logs | Focus the search box |
| `j` / `k`, `↓` / `↑` | Logs | Move focus through rows; the arrows act once a row is focused |
| `j` / `k`, `]` / `[` | Log detail sheet | Previous or next log in the current filtered list |
| `Esc` | Dialogs, sheets, palette | Close |

## Configuration changes are hot-reloaded

Everything you change on the Providers, Models, API Keys, MCP, Team, and Settings
screens is saved and applied immediately. No restart is needed. The only settings
that require a restart are the [environment variables](../reference/environment.md)
read at startup.

::: warning Destructive actions
Deleting an API key, provider, MCP server, model, or team member is permanent.
**Log cleanup** in Settings → Log Management permanently deletes log rows older
than the chosen age. The console asks for confirmation before each of these.
:::

To configure an instance, start with [Providers](providers.md), then
[Models & Pricing](models.md), then [API Keys](api-keys.md).
