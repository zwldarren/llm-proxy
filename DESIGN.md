---
name: LLM Proxy
description: Flight-Plate Telemetry admin console for a self-hostable multi-provider LLM gateway.
colors:
  # Dark-first Flight-Plate system. Values below are the dark-mode (primary) hex;
  # canonical HSL tokens + light-mode equivalents are documented in §Colors.
  surface: "#0F1624"          # --background    hsl(222 41% 10%)
  ink: "#EDF2F7"              # --foreground    hsl(214 32% 95%)
  card: "#162033"             # --card / --popover  hsl(222 36% 13.5%)
  sidebar: "#0B111E"          # --sidebar       hsl(223 47% 8%)
  sidebar-accent: "#1B2740"   # --sidebar-accent  hsl(221 38% 17%) — active nav step
  sidebar-ink: "#D8E0EB"      # --sidebar-foreground  hsl(215 26% 88%)
  sidebar-accent-ink: "#F0F4FA"  # --sidebar-accent-foreground  hsl(214 38% 96%)
  sidebar-border: "#202B40"   # --sidebar-border  hsl(222 30% 18%)
  secondary: "#1D283D"        # --secondary     hsl(222 32% 17%)
  muted: "#1E293E"            # --muted         hsl(222 30% 17%)
  muted-ink: "#96A5BC"        # --muted-foreground  hsl(216 20% 66%)
  accent: "#23324D"           # --accent        hsl(221 34% 21%)
  border: "#2A374E"           # --border / --input  hsl(222 28% 23%)
  ring: "#3B82F6"             # --ring          hsl(217 91% 60%)
  primary: "#256BEF"          # --primary (Aviation Cobalt for CTAs & active controls)  hsl(219 86% 54%)
  primary-foreground: "#FFFFFF"  # --primary-foreground  hsl(0 0% 100%)
  primary-ink: "#79ADF6"      # --primary-ink (small-text cobalt, AA on every surface) hsl(215 88% 72%)
  destructive-ink: "#F28F88"  # --destructive-ink (small-text destructive) hsl(4 80% 74%)
  corridor-magenta: "#EC65A8" # --corridor-magenta (exclusive to fallback corridors & handoffs) hsl(330 78% 66%)
  destructive: "#DC3428"      # --destructive   hsl(4 72% 51%)
  action-blue: "#65A4EC"      # GET             hsl(212 78% 66%)
  action-violet: "#B198EB"    # POST            hsl(258 68% 76%)
  action-amber: "#E6AC56"     # PUT / PATCH     hsl(36 74% 62%)
  action-teal: "#56CAD2"      # embedding / tokens  hsl(184 58% 58%)
  status-success: "#44CF95"   # --status-success hsl(156 58% 54%)
  status-warning: "#EDAA45"   # --status-warning hsl(36 82% 60%)
  status-error: "#F28F88"     # --status-error   hsl(4 80% 74%)
  status-unknown: "#8F9BAE"   # --status-unknown hsl(216 16% 62%)
  json-string: "#73DEAB"      # --json-string   hsl(152 62% 66%)
  json-number: "#75B4F0"      # --json-number   hsl(212 80% 70%)
  json-boolean: "#F07EB7"     # --json-boolean  hsl(330 80% 72%)
  json-null: "#8B9AB2"        # --json-null     hsl(216 20% 62%)
  json-key: "#C2CEE0"         # --json-key      hsl(215 30% 82%)
  json-keyword: "#BAA0F2"     # --json-keyword  hsl(258 76% 78%)
  json-function: "#6CC6EF"    # --json-function hsl(198 82% 68%)
  code-bg: "#0C121F"          # --code-bg       hsl(223 44% 8.5%)
  code-header-bg: "#131C2B"   # --code-header-bg hsl(222 38% 12%)
  code-border: "#243043"      # --code-border   hsl(222 30% 20%)
  overlay: "#000000"          # --overlay      hsl(0 0% 0%) — modal/sheet scrim
  error-light: "#E66F67"      # --error-light   hsl(4 72% 66%)
  error-dark: "#F28B82"       # --error-dark    hsl(4 80% 74%)
  success-light: "#38BC85"    # --success-light hsl(156 54% 48%)
  success-dark: "#44CF95"     # --success-dark  hsl(156 58% 54%)
typography:
  display:
    fontFamily: "Space Grotesk, Space Grotesk Fallback, Noto Sans SC, Manrope, sans-serif"
    fontSize: "1.25rem–1.5rem (responsive page titles)"
    fontWeight: 600
    lineHeight: 1.25
    letterSpacing: "-0.02em"
  headline:
    fontFamily: "Space Grotesk, Space Grotesk Fallback, Noto Sans SC, sans-serif"
    fontSize: "2rem"
    fontWeight: 400
    lineHeight: 1.1
    letterSpacing: "-0.02em"
  title:
    fontFamily: "Manrope, Noto Sans SC, sans-serif"
    fontSize: "1.125rem"
    fontWeight: 600
    lineHeight: 1.375
    letterSpacing: "0"
  body:
    fontFamily: "Manrope, Manrope Fallback, Noto Sans SC, sans-serif"
    fontSize: "1rem"
    fontWeight: 400
    lineHeight: 1.5
    letterSpacing: "0"
  secondary:
    fontFamily: "Manrope, Noto Sans SC, sans-serif"
    fontSize: "0.875rem"
    fontWeight: 400
    lineHeight: 1.5
    letterSpacing: "0"
  label:
    fontFamily: "Manrope, Noto Sans SC, sans-serif"
    fontSize: "0.75rem"
    fontWeight: 500
    lineHeight: 1.25
    letterSpacing: "0.02em"
  metric-hero:
    fontFamily: "IBM Plex Mono, JetBrains Mono, ui-monospace, monospace"
    fontSize: "1.75rem"
    fontWeight: 700
    lineHeight: 1.05
    letterSpacing: "-0.02em"
    fontVariantNumeric: "tabular-nums slashed-zero"
  mono:
    fontFamily: "IBM Plex Mono, IBM Plex Mono Fallback, JetBrains Mono, ui-monospace, monospace"
    fontSize: "0.875rem"
    fontWeight: 400
    lineHeight: 1.5
    letterSpacing: "0"
  data:
    fontFamily: "IBM Plex Mono, IBM Plex Mono Fallback, JetBrains Mono, ui-monospace, monospace"
    fontSize: "0.875rem"
    fontWeight: 500
    lineHeight: 1.5
    letterSpacing: "0"
    fontVariantNumeric: "tabular-nums"
  metric:
    fontFamily: "IBM Plex Mono, JetBrains Mono, ui-monospace, monospace"
    fontSize: "1.5rem"
    fontWeight: 700
    lineHeight: 1
    letterSpacing: "-0.01em"
    fontVariantNumeric: "tabular-nums slashed-zero"
rounded:
  sm: "8px"     # calc(--radius - 4px)
  md: "10px"    # calc(--radius - 2px) — buttons, inputs, nav items, popovers
  lg: "12px"    # --radius (0.75rem) — segmented-control track, toasts, code utility
  xl: "16px"    # calc(--radius + 4px) — cards, panels, dialogs, sheets, icon containers
  pill: "9999px" # tags, status chips, the range thumb
spacing:
  "2": "8px"
  "3": "12px"
  "4": "16px"
  "5": "20px"
  "6": "24px"
  "8": "32px"
  "10": "40px"
  "12": "48px"
  "16": "64px"
components:
  button-primary:
    backgroundColor: "{colors.primary}"
    textColor: "{colors.primary-foreground}"
    typography: "{typography.label}"
    rounded: "{rounded.md}"
    padding: "0 16px"
    height: "40px"
  button-destructive:
    backgroundColor: "{colors.destructive}"
    textColor: "#FFFFFF"
    typography: "{typography.label}"
    rounded: "{rounded.md}"
    padding: "0 16px"
    height: "40px"
  button-outline:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.ink}"
    typography: "{typography.label}"
    rounded: "{rounded.md}"
    padding: "0 16px"
    height: "40px"
  button-ghost:
    backgroundColor: "transparent"
    textColor: "{colors.ink}"
    typography: "{typography.label}"
    rounded: "{rounded.md}"
    padding: "0 16px"
    height: "40px"
  input:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.ink}"
    typography: "{typography.body}"
    rounded: "{rounded.md}"
    padding: "8px 14px"
    height: "40px"
  auth-input:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.ink}"
    typography: "{typography.body}"
    rounded: "{rounded.md}"
    padding: "8px 14px"
    height: "44px"
  time-input:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.ink}"
    typography: "{typography.data}"
    rounded: "{rounded.md}"
    padding: "8px 14px"
    height: "32px"
  card:
    backgroundColor: "{colors.card}"
    textColor: "{colors.ink}"
    rounded: "{rounded.xl}"
    padding: "20px"
  badge-status:
    backgroundColor: "hsl(150 42% 58% / 0.15)"
    textColor: "{colors.status-success}"
    typography: "{typography.label}"
    rounded: "{rounded.pill}"
    padding: "2px 8px"
  nav-item:
    backgroundColor: "transparent"
    textColor: "{colors.sidebar-ink}"
    typography: "{typography.label}"
    rounded: "{rounded.md}"
    padding: "8px"
    height: "32px"
  nav-item-active:
    backgroundColor: "{colors.sidebar-accent}"
    textColor: "{colors.sidebar-accent-ink}"
    typography: "{typography.label}"
    rounded: "{rounded.md}"
    padding: "8px"
    height: "32px"
  segmented-control:
    backgroundColor: "{colors.muted}"
    rounded: "{rounded.lg}"
    padding: "3px"
  segmented-control-item:
    backgroundColor: "transparent"
    textColor: "{colors.muted-ink}"
    typography: "{typography.label}"
    rounded: "{rounded.md}"
    padding: "6px 12px"
    height: "30px"
  segmented-control-item-active:
    backgroundColor: "{colors.accent}"
    textColor: "{colors.ink}"
    typography: "{typography.label}"
    rounded: "{rounded.md}"
    padding: "6px 12px"
    height: "30px"
  dialog:
    backgroundColor: "{colors.card}"
    textColor: "{colors.ink}"
    rounded: "{rounded.xl}"
    padding: "24px"
  code-block:
    backgroundColor: "{colors.code-bg}"
    textColor: "{colors.ink}"
    typography: "{typography.mono}"
    rounded: "{rounded.xl}"
    padding: "16px"
---

# Design System: LLM Proxy

## Overview

**Creative North Star: "Flight-Plate Telemetry"**

LLM Proxy's admin UI is a multi-provider routing switchboard modeled after an aeronautical flight-plate telemetry console — a deep night-chart indigo-slate surface an operator reads mid-incident and trusts on the first glance. It pairs editorial typography (Space Grotesk display, Manrope body, IBM Plex Mono for every number and code value) with committed color discipline: Aviation Cobalt (`--primary`) owns interactive controls and active selection, while Aviation Magenta (`--corridor-magenta`) is strictly reserved for fallback corridors and route handoffs. Translucent sticky bars (`backdrop-blur-md`), 1px specular top edges on elevated dark overlays, and a quiet cobalt/magenta horizon wash replace flat wireframe monochrome and grid-line backgrounds.

Dark mode is the primary night-chart experience (`#0F1624` work surface, `#0B111E` navigation rail); light mode is a crisp chart-ivory translation (`#F7F8FA` surface, `#EDEFF5` rail) with identical semantic discipline. This system rejects generic cream/sand AI templates, loud SaaS gradients, two-axis grid-line backgrounds, playful consumer affordances, and flat equal-weight KPI grids.

**Key Characteristics:**
- Dark-first night-chart indigo-slate (`hsl(222 41% 10%)`) with crisp chart-ivory light mode (`hsl(220 20% 97.5%)`).
- Committed action/route accents: Aviation Cobalt (`--primary`) strictly for interactive CTAs and active states; Aviation Magenta (`--corridor-magenta`) strictly for fallback corridors and route handoffs.
- Editorial type pairing: Space Grotesk display + Manrope body + IBM Plex Mono (`tabular-nums slashed-zero` for metrics and data).
- Tactile surface hierarchy: translucent sticky console headers (`bg-background/85 backdrop-blur-md`), 1px top specular sheen (`inset 0 1px 0`) on elevated dark overlays/panels, and proportional inline row fills on usage breakdowns.
- Two-tier Usage dashboard hierarchy: 4 hero KPIs (`28px` mono) above a compact 4-column secondary telemetry strip and horizontal route-corridor summary.
- High-contrast AA error ink (`--status-error`: `#F28F88` dark / `#A92C23` light) across all inline validation messages and destructive alerts.
- Quiet horizon-wash atmosphere on `body::before` and `.login-bg::before` — zero two-axis grid-line backgrounds.

## Colors

A two-theme Flight-Plate Telemetry system built on a night-chart indigo-slate (hue 222°) surface. Dark mode is canonical (first value); light mode is a crisp chart-ivory translation (second value). All tokens are HSL in source (`hsl(H S% L%)`); hex is the sRGB rendering. **The HSL token is the source of truth; edit the token, not the hex.**

### Primary & Corridor Accents
- **Aviation Cobalt** (`--primary`): the committed interactive accent for primary CTAs, active tabs, switches, and selected controls. Dark `hsl(219 86% 54%)` `#256BEF` / Light `hsl(221 83% 50%)` `#1659E9`. Primary owns interactive affordance; never use it as a decorative section background.
- **Cobalt Ink** (`--primary-ink`): cobalt as **small text**, which `--primary` cannot be — it reaches only 3.80:1 on the dark page, 3.52:1 on a card and 3.21:1 on `--sidebar-accent`, all below AA for 14px copy. Dark `hsl(215 88% 72%)` `#79ADF6` (7.85 / 7.28 / 8.15 / 6.64 on background / card / sidebar / sidebar-accent) / Light `hsl(220 90% 40%)` `#0A47C2`. Fills, borders, rings and icons stay on `--primary`; only text takes the ink.
- **Destructive Ink** (`--destructive-ink`): the same split for destructive text — the sidebar logout row and inline errors. Dark `hsl(4 80% 74%)` `#F28F88` (8.10:1 on the rail, against 4.08:1 for `--destructive`) / Light `hsl(4 66% 44%)` `#BA3026`.
- **Primary Foreground** (`--primary-foreground`): pure white ink on `--primary` (`hsl(0 0% 100%)` `#FFFFFF`).
- **Aviation Magenta** (`--corridor-magenta`): strictly reserved for fallback corridors, route handoffs, and fallback triage controls. Dark `hsl(330 78% 66%)` `#EC65A8` / Light `hsl(330 76% 38%)` `#AB1761`. It is never a chart category, a generic feature tint, or the DELETE method color.
- **Vestibule Glow**: on the auth screens `--primary` becomes a quiet horizon light source (`primary/0.12 → corridor-magenta/0.06 → transparent`).

### Neutral
- **Night-Chart Void / Chart Ivory** (`--background`): the page surface. Dark `hsl(222 41% 10%)` `#0F1524` / Light `hsl(220 20% 97.5%)` `#F7F8FA`.
- **Crisp Ink** (`--foreground`): body text and icon ink. Dark `hsl(214 32% 95%)` `#EEF2F6` / Light `hsl(222 45% 11%)` `#0F1729`.
- **Raised Flight Plate** (`--card`, `--popover`): cards, popovers, dialogs. Dark `hsl(222 36% 13.5%)` `#161D2F` / Light `hsl(0 0% 100%)` `#FFFFFF`.
- **Navigation Rail** (`--sidebar`): the recessed left rail. Dark `hsl(223 47% 8%)` `#0B101E` / Light `hsl(222 30% 94.5%)` `#EDEFF5`. Carries its own ink pair (`--sidebar-foreground`, `--sidebar-accent-foreground`) and active tonal step (`--sidebar-accent` Dark `#1B2740` / Light `#DFE6F5`).
- **Muted Slate** (`--muted`): secondary fills, table hover, segmented-control tracks. Dark `hsl(222 30% 17%)` `#1E2638` / Light `hsl(220 22% 93%)` `#E9ECF1`.
- **Soft Slate** (`--muted-foreground`): secondary text, captions, metadata. Dark `hsl(216 20% 66%)` `#97A5BA` / Light `hsl(220 18% 39%)` `#525D75`. Tuned for WCAG AA against both surfaces.
- **Hairline Slate** (`--border`, `--input`): every 1px divider and input stroke. Dark `hsl(222 28% 23%)` `#2A344B` / Light `hsl(220 20% 85%)` `#D1D6E0`.
- **Scrim Black** (`--overlay`): modal and sheet scrim, `hsl(0 0% 0%)` at dialog-managed opacity.

### Action & HTTP Method Tints (Tertiary — semantic only)
Muted but perceptible hues used to disambiguate HTTP methods, action types, and navigation controls. They are never section backgrounds, primary button fills or chart series. The categorical chart palette is separate and cycles its own ten slots.

**The plaza groups capabilities by hue; it does not identify them by hue.** Sixteen model capabilities share four tints (`--action-violet`, `--action-blue`, `--action-amber`, `--action-teal`), so a hue recurs: STT sits with vision and realtime on blue, and `structured_output` sits with embedding, rerank, tool-call and open-weights on teal. That is the design, not a collision to fix by minting a fifth hue: every capability badge carries its own icon and its own label, and tint is the redundant third signal. A fifth hue would have to come out of the 60–305° band the categorical chart palette already owns, or out of the magenta corridor reserved for fallback.
- **Muted Azure** (`--action-blue` / `--http-get`, GET): Dark `hsl(212 78% 66%)` `#65A4EC` / Light `hsl(214 68% 40%)` `#215DAB`.
- **Pale Iris** (`--action-violet` / `--http-post`, POST): Dark `hsl(258 68% 76%)` `#B198EB` / Light `hsl(258 55% 44%)` `#5832AE`.
- **Muted Amber** (`--action-amber` / `--http-put`, PUT/PATCH): Dark `hsl(36 74% 62%)` `#E6AC56` / Light `hsl(34 65% 30.5%)` `#80551B`. Both tokens resolve to the same value per theme so a method label is distinguished by its text, not by a second amber.
- **Destructive Red** (`--http-delete`, DELETE): Dark `hsl(4 72% 66%)` `#E7726A` / Light `hsl(4 66% 40%)` `#A92C23`. DELETE shares the error family; corridor magenta is reserved for fallback and must not encode an HTTP method.
- **Muted Teal** (`--action-teal`, embedding): Dark `hsl(184 58% 58%)` `#56CAD2` / Light `hsl(184 62% 26%)` `#19666B`. It is one of the semantic capability tints in the model plaza.

### Status Tints (Tertiary — semantic only)
Desaturated but recognizable; always rendered as a tinted badge (`bg/15 text border/30`) with a text label. The badge is a static label, so it carries no live region: a table of hundreds of rows must not mint hundreds of `role="status"` announcers. Live feedback belongs to the one `role="status"` region that reports the result count. Success and error pair across themes via light/dark aliases — `--status-success` resolves to `--success-light` in light mode and `--success-dark` in dark mode; `--status-error` resolves to `--error-light` / `--error-dark`. Surface code consumes the resolved `--status-*` token only: the light/dark halves exist to define it, never as a second encoding alongside it.
- **Sage Mint** (`--status-success`): Dark `hsl(156 58% 54%)` `#46CE97` / Light `hsl(156 60% 25.75%)` `#1A694A`.
- **Muted Gold** (`--status-warning`): Dark `hsl(36 82% 60%)` `#EDAA45` / Light `hsl(32 70% 30.5%)` `#845117`.
- **Salmon Rose** (`--status-error`): Dark `hsl(4 80% 74%)` `#F28F88` / Light `hsl(4 66% 40%)` `#A92C23`.
- **Neutral Slate** (`--status-unknown`): Dark `hsl(216 16% 62%)` `#8F9BAE` / Light `hsl(220 14% 38.5%)` `#545E70`.
- **Destructive Red** (`--destructive`): destructive actions and the logout hover. Dark `hsl(4 72% 51%)` `#DC3428` / Light `hsl(4 66% 44%)` `#BA3026`.

### Syntax & Code Palette (code surfaces only)

A separate low-chroma family for code and payload surfaces — JSON viewers, highlighted snippets, and chat code blocks. It differentiates structure for scanning, never decoration, and never leaks into badges or chart series.
- **JSON syntax tokens** (`--json-string`, `--json-number`, `--json-boolean`, `--json-null`, `--json-key`, `--json-keyword`, `--json-function`): the highlighting palette behind `JsonViewer` and the client-side highlighter (`.text-json-*`). Strings and numbers split green/azure (`--json-string` Dark `hsl(152 62% 66%)` `#73DEAC` / Light `hsl(152 60% 32%)` `#218355`; `--json-number` Dark `hsl(212 80% 70%)` `#75AEF0` / Light `hsl(214 75% 42%)` `#1B60BB`), booleans and keywords carry violet-rose warmth (`--json-keyword` Dark `hsl(258 76% 78%)` `#B69CF2` / Light `hsl(258 62% 46%)` `#582DBE`), keys stay near-neutral (`--json-key` Dark `hsl(215 30% 82%)` `#C3CFDF` / Light `hsl(222 32% 24%)` `#2A3551`), and comments fall back to `--muted-foreground` italic.
- **Code block tokens** (`--code-bg`, `--code-header-bg`, `--code-border`): the progressive-gray surfaces behind code blocks (chat messages, request/response payloads) — a `rounded-xl` wrapper with a header bar one step lighter than the body. Dark `hsl(220 10% 8%)` `#121416` / header `hsl(220 10% 11.5%)` `#1A1C20` / border `hsl(220 10% 18%)` `#292C32`; Light `hsl(220 6% 96%)` `#F4F5F5` / header `hsl(220 6% 92.5%)` `#EBEBED` / border `hsl(220 8% 86%)` `#D8DADE`.

### Named Rules
**The Monochrome-First Rule.** Black, white, and the cool-neutral slate ramp carry most of any screen. Action/status tints stay on badges, icon containers, metric values, hover glows and chart series; never section backgrounds and never primary button fills. The Usage chart plus its model-filter dots is the one sanctioned concentration of categorical color, and magenta stays out of that scale.

**The Tint, Not the Hue Rule.** Status and HTTP colors render at low alpha (`/15` background, `/25–30` border) with the full token as text. The badge is a labeled chip, not a swatch. Color is redundant information; the text label is the primary signal, and the chip is static — never a live region.

**The Cool-Neutral Undertone Rule.** Every surface, border, and mid-tone neutral carries hue 220° at very low chroma (3–14%). The extreme ink tokens (`--foreground`, `--primary`, `--ring`, `--sidebar-foreground`) may resolve to `0 0%` because hue is imperceptible at those lightnesses; those are the only true-gray values. Never introduce a true-gray mid-surface or a warm-neutral (`hue 30–100`) — both break the cool-console atmosphere and edge toward the cream/SaaS default this system rejects.

**The Quiet Syntax Rule.** The JSON and code palettes differentiate structure at low chroma for scanning — and only on code surfaces (JSON viewers, highlighted snippets, code blocks). Never reuse syntax tokens for badges, chart series, or fills; a rainbow syntax theme is a defect, not a feature.

## Typography

**Display Font:** Space Grotesk (with Noto Sans SC + Manrope fallback, metric-matched)
**Body Font:** Manrope (with Noto Sans SC fallback, metric-matched)
**Mono Font:** IBM Plex Mono (with JetBrains Mono / ui-monospace fallback, metric-matched)

**Character:** A geometric-grotesk display paired with a humanist body and a purpose-built data mono. The display carries page identity at small sizes (in-app titles, not marketing heroics); the body is workhorse UI text; the mono is the voice of the product's data — every number, token, code value, HTTP method, and timestamp is set in IBM Plex Mono with `tabular-nums` so columns align and values don't dance.

### Font Fallbacks (Metric-Matched)
To minimize layout shift during font loading, metric-adjusted fallbacks are defined as `@font-face` families:
- **Manrope Fallback**: `Segoe UI` / `Arial` with `size-adjust: 103.5%`, `ascent-override: 92%`, `descent-override: 24%`.
- **Space Grotesk Fallback**: `Segoe UI` / `Arial` with `size-adjust: 106%`, `ascent-override: 88%`, `descent-override: 22%`.
- **IBM Plex Mono Fallback**: `Consolas` / `Monaco` with `size-adjust: 98%`, `ascent-override: 94%`, `descent-override: 22%`.

### Hierarchy
The scale is a 1.25 (Major Third) modular scale on a 16px base, expressed in fixed `rem` so app UI stays spatially predictable.

- **Display** (Space Grotesk, 600, `text-xl`/`text-2xl` 1.25–1.5rem, line-height 1.25, tracking −0.02em): page titles via `.brand-heading`. In-app weight is 600 (not 400); display weight 400 is reserved for rare marketing headlines only. Floor tracking is −0.04em.
- **Headline** (Space Grotesk, 400, 2rem, line-height 1.1, tracking −0.02em): large display headlines, rarely used in-app.
- **Title** (Manrope, 600, 1.125rem, line-height 1.375): card titles and form-section headings (`text-lg font-semibold`).
- **Body** (Manrope, 400, 1rem, line-height 1.5): primary reading text (`text-base`). Max line length ~65–75ch (`max-w-[65ch]`).
- **Secondary** (Manrope, 400, 0.875rem, line-height 1.5): descriptions, secondary text (`text-sm`, usually `text-muted-foreground`).
- **Label** (Manrope, 500, 0.75rem, tracking 0.02em): captions, metadata, badges, form labels (`text-xs font-medium`).
- **Label Rail** (Manrope, 600, 11px, tracking 0.05em, uppercase): the in-panel micro-heading — the label row above a spec-sheet value, a log-detail panel heading, a segmented view toggle. The nav groups raise it to `tracking-[0.14em]`.
- **Mono** (IBM Plex Mono, 400, 0.875rem): code and JSON payloads (`.text-code`; `.text-code-xs` at 0.75rem for dense rows and table cells). No `tabular-nums` — these values are read, not compared down a column.
- **Data** (IBM Plex Mono, 500, 0.875rem, `tabular-nums`): the technical value a label rail names — an id, a cost, a latency (`.text-data`; `.text-data-xs` is the 0.75rem compact form in telemetry chips and log rows). The 500 weight is what separates a *value* from a *payload*: `.text-code` is something you copy, `.text-data` is something you compare.
- **Metric** (IBM Plex Mono, 700, 1.5rem, `tabular-nums slashed-zero`, line-height 1): large stats (`.text-metric`).
- **Metric Hero** (IBM Plex Mono, 700, 1.75rem, `tabular-nums slashed-zero`, line-height 1.05): the primary Usage KPI tier (`.text-metric-hero`); it reads once above the compact secondary telemetry rail and never repeats inside every panel.
- **Tracking tightens with size**, and only here: `.text-metric` is `-0.015em` at 24px and `.text-metric-hero` is `-0.02em` at 28px. A larger size takes the tighter value, so the two tiers read as one family. Do not apply hero tracking to `text-metric`, or invent a third value between them.

### Dark-Mode Readability Adjustments
Dark mode adds 0.05 to body line-height for light-on-dark readability: `.dark body` → 1.55.

### Named Rules
**The Three Voices Rule.** Space Grotesk + Manrope + IBM Plex Mono is the whole system. Never introduce a fourth family. A number or code value set in Manrope is a defect, not a stylistic choice.

**The Mono-Data Rule.** Every numeric value — tokens, cost, latency, counts, timestamps, status codes, HTTP methods — is set in IBM Plex Mono with `tabular-nums`. Use `.text-data` inline and `.text-metric` for large stats.

**The Display Restraint Rule.** Display weight is 600 in-app, sizes cap at `text-2xl` (1.5rem) for page titles, and emphasis comes from weight + size in a single solid color — never from `background-clip: text` or a gradient.

**The Label-Rail Rule.** The 11px tracked uppercase label is a *rail*, not a *kicker*: it may sit **inside** a panel to name the value beneath it (spec-sheet cells, log-detail headings, segmented toggles, nav groups), and it never sits **above** a page or a page section to introduce content. If deleting it would leave the heading unable to say what follows, it was a kicker and does not belong. The `.brand-kicker` utility in `main.css` is unused legacy from before this rule — do not revive it.

## Layout

A fixed left-rail / fluid-`main` app shell built for scan-first density, not marketing space.

- **App shell:** `flex h-screen overflow-hidden`. Fixed `NavSidebar` (desktop `hidden md:flex`, mobile `Sheet` drawer) + `main` on a faint `bg-muted/5` page tint with responsive padding `px-4 sm:px-6 pt-4 pb-5 sm:pb-6`. A `full` layout mode (no padding, child-managed) drives the console pages.
- **Mobile header:** below `md` the app renders a 56px translucent bar (`h-14`, `bg-background/85 backdrop-blur-md`, `border-b border-border/70`) holding the sidebar trigger, the current route's title in `.brand-heading`, and the command-palette button (44px, `icon-sm`). It replaces the sidebar rather than duplicating it, so the title is the only place a phone user sees where they are. It is the same surface treatment as `config-header-bar`, one step tighter because a phone row is 56px, not 64.
- **Sidebar:** `16rem` expanded / `3rem` icon-collapsed (`--sidebar-width` → `--sidebar-width-icon`), `bg-sidebar` on a `border-r border-sidebar-border` rail. The rail slides on `transform`; collapsed labels appear as immediate tooltips. The 64px brand header carries the mark/name lockup and the version chip; the footer carries the account menu.
- **Page header:** one per page, the consistent anchor — `flex` row with an `.icon-container` at its `.icon-container-sm` page-header size (tinted tile, top sheen), a `.brand-heading` title (`text-xl sm:text-2xl`, `#page-title`), a `text-muted-foreground text-xs max-w-2xl` description, and an `actions` slot (`animate-in fade-in duration-300`, optionally in a `.flight-card` toolbar).
- **Control metrics (signature):** two heights, one per row type. A page-header action row is **36px** (`h-9`; icon buttons `icon-sm`), a toolbar band is **40px** (`h-10`). Every control in a row takes its row's metric, whether it is a picker, a popover trigger or a plain button — the shared strings live in `frontend/src/lib/controlMetric.ts`. A row that mixes 32/36/40px controls reads as an accident: the Usage header had a 36px model picker beside a 40px date button, the Logs header a 40px refresh beside a 36px filter toggle, and the console toolbars a 44px search field beside a 38px view switch. Below `sm` and on a coarse pointer both metrics lift to 44px (the `max-sm` rules on the primitives plus the `pointer: coarse` floor in `main.css`), so density is a fine-pointer property only.
- **Grids:** Tailwind grid utilities, composed per surface — `grid-cols-1 lg:grid-cols-2` (gap 4/6), `md:grid-cols-3` (gap 4), `grid-cols-2 lg:grid-cols-4` (gap 4).
- **Spacing rhythm:** one 4px grid, two tiers of step. **Page and section rhythm** uses the coarse scale — 8 / 12 / 16 / 20 / 24 / 32 / 40 / 48 / 64px — and page sections are `space-y-4 md:space-y-6`. **Component internals** may take a half-step (6 / 10 / 14 / 28 / 30px: `gap-1.5`, `p-2.5`, `gap-3.5`, `size-7`, `ml-7.5`) where the coarse jump is too wide for the object being composed: a 28px icon tile sits between 24 and 32, a chip row needs 6px between label and value. A half-step is a composition decision inside a component; using one for the gap between two page sections is a defect.
- **Console layout (signature — management pages):** the "card wrapping card" anti-pattern is explicitly rejected. Providers, Models, API Keys, MCP Servers, Team and the read-only catalog use a flush console: `config-header-bar` (sticky `bg-background/85 backdrop-blur-md` + `border-b/70`) + `config-toolbar` (flush `bg-background/80 backdrop-blur-md` + `border-b/70`) + `config-content` (scrollable) with a pinned `config-thead` (`bg-background`, header cells `bg-muted/50 border-b-2 border-border/70`). One seamless surface separated only by hairlines; table rows sit on the faint page tint. **The gutter belongs to the classes** — `px-4 sm:px-6` lives in `.config-header-bar` and `.config-toolbar`, not in the eighteen call sites that used to repeat it — while vertical padding stays per page (`py-4` for a header with a description, `pt-4` for the Logs header that stacks a tab strip, `h-14` for the playground's compact rows). The thead treatment is likewise one rule: no page paints its own top sheen on `config-thead`.
- **Configuration-form layout (signature — Settings and instance policy):** the standard full-width `config-header-bar` stays on the shared `px-4 sm:px-6` gutter, but the body is one centered reading column of stacked cards — `max-w-4xl` for Settings, `max-w-3xl` for `/config/console-auth`. Settings puts a two-segment General / Advanced `SegmentedControl` in the header beside a compact section-jump dropdown; the trigger names the section currently in view, not the menu, so the scrollspy drives the label (`Request Policy`, `Circuit Breaker`) and `Sections` survives only as the button's `title` and as the stem of its accessible name (`Sections: Request Policy`). General is a flat option list; Advanced groups its sections under Routing & models / Resilience & delivery / Access & limits. The page is instance-wide and admin-only: theme, language and per-user tracing are personal settings and live in the account workspace instead. There is no second left rail and no full-width navigation band above the content; the section menu is available from the persistent header without competing with the first section.
- **Log Management grouping:** the settings panel divides its decisions into **Capture** (body/raw capture and masking), **Retention** (retention and manual cleanup), and **Audit** (body and audit sampling, size and retention). Each group exposes at most four primary controls; grouping changes reading order only, never the auto-save contract.
- **Model list-row column grammar (signature — Models page, both roles):** list and table modes are one column grammar. List rows carry fixed-width data columns (`.model-col-ctx` 80px, `.model-col-price` 96px, `.model-col-tier` 80px, `.model-col-actions` 76px) under a pinned `ModelListHead` (sticky, `bg-muted/50` + the 2px bottom rule, same gutter/gap/widths as the rows) whose cells repeat the table's sort controls — so list mode sorts and scans exactly like the table. The name cell is indented by the icon footprint (`pl-11`); model names are mono `text-[13px]` in every mode (they are API identifiers, the Mono-Data Rule). Collapse is by tier: the full grammar shows at `lg`; `sm–lg` keeps IN/OUT only (CACHED lives in either's pricing popover); below `sm` columns hide and each row's meta line carries context inline.
- **Tables:** dense, hairline-separated, `whitespace-nowrap` by default; touch cells are `min-h-11 min-w-11` (44px).
- **Auth layout (signature — "The Vestibule"):** every pre-console screen — login, first-run setup, force-change-password, invite acceptance, OAuth completion, email verification — renders through `AuthShell`; see §Components → Auth Screen for the full spec.
- **Personal-settings layout (Account):** one shared Account shell — a centered `max-w-4xl` column whose page header carries a three-segment **Profile / Preferences / Sign-in & security** tab strip (the same segmented control grammar as Settings). `/account`, `/account/preferences` and `/account/security` remain deep-linkable routes; the shell, not a per-page action button, is the navigation between them. Profile is identity only — a summary with editable username/email rows; Preferences holds what is personal but not identity (appearance: theme and language, stored in the browser; per-user tracing backends); Sign-in & security is every credential in strength order (passkeys → password → two-factor → linked providers → current session). See §Components → Personal-Settings Panels for the panel spec; personal settings are read top-to-bottom, not scanned as a grid.
- **Instance sign-in (admin form):** `/config/console-auth` is instance-wide login policy, not personal security. It uses the single-form variant: the standard full-width `config-header-bar` stays on the shared console gutter, with one centered `max-w-3xl` form column, stacked panels and a sticky save bar. No section index; the security tab links admins here instead of merging the two scopes.
- **Measure:** long-form body capped at 65ch (`max-w-[65ch]`), prose at 70ch (`max-w-[70ch]`).
- **Responsive:** mobile-first; `sm:640 md:768 lg:1024 xl:1280 2xl:1536`. Container queries (`@sm/@md/@lg`) exist for component-level responsiveness.
- **Atmosphere layer:** one quiet fixed `body::before` horizon wash (soft cobalt top-left and magenta bottom-right radial glints, `z-index: -2`, `pointer-events: none`) with zero two-axis grid-line backgrounds. Browser surfaces (`::selection`, `caret-color`, custom scrollbars) are themed from the Flight-Plate palette.

### Named Rules
**The One-Console Rule.** Management pages are one seamless surface — sticky header, flush toolbar, scrollable body — separated only by `border-b/60` hairlines. Never wrap a console table in an outer Card; never compete with the table's own thead.

**The Page-Header Anchor Rule.** Every route opens with exactly one `.page-header` (tinted icon container + `.brand-heading` title + muted description + actions). It is the consistent entry point a stranger trusts cold.

**The Task-Shape Rule.** Structure follows the task, not the page: management tables are one flush console; instance configuration is a centered form column under the console header; personal settings are stacked hairline panels; auth is containerless. Four grammars, one per task shape — never two on one screen.

## Elevation & Depth

Flat-by-default. Depth is conveyed by **tonal background steps** (`--card` over `--background`, the `--muted/5` page tint, `--muted/50` table hover) and **1px hairline borders**, not by structural drop shadows. Shadows, when they appear, are ambient and state-driven, never decorative.

### Shadow Vocabulary
- **Rest card sheen** (`shadow-card`): the panel surface, `.flight-card` — a 1px `border-border/65`, `bg-card/85`, and a lit top edge `inset 0 1px 0 foreground/0.06` that only the dark theme supplies, because on a white card there is no light to catch. Callers reach it through `frontend/src/components/common/FlightCard.vue` (`card` / `rail` / `bare`), never by re-spelling the class string. No wide drop shadow.
- **Overlay sheen** (`shadow-overlay`): every detached surface — popover, select, dropdown menu, tooltip, dialog, sheet and alert dialog — carries one shadow: a soft ambient drop plus the same lit edge. It replaced a `[data-slot=…]` list in `@layer components`, which lost to the `shadow-md` those same primitives carried, so the sheen was silently dead wherever it mattered.
- **Button lift** (`shadow-xs`): primary buttons, the sidebar collapse handle.
- **Toast shadow** (`shadow-lg`): toasts only, the single surface allowed a wide, soft shadow with no tonal step beneath it.
- **Hover glow** (`0 0 20px -6px hsl(<color> / 0.35–0.4)`): `.hover-glow-primary/-blue/-amber/-success` — a constrained ambient halo on interactive elements in the matching semantic color.
- **Input highlight** (`inset 0 1px 0 hsl(var(--background) / 0.9)`): the same lit edge inside a field, where the ground is the input's own fill rather than `--card`.
- **Auth-mark shadow** (`0 18px 36px -20px hsl(var(--primary) / 0.55)` + inset): the floating vestibule mark — the single place where a shadow is ambient rather than state-driven, because the mark floats on the atmosphere instead of on a surface.
- **Auth-field focus** (`border-color` → `hsl(var(--primary) / 0.65)`, then `0 0 0 1px primary/0.55` and `0 0 0 2px primary/0.12`): the vestibule field's focus signal — the border itself sharpens into a crisp line with a faint glow, in place of the console's 3px `ring-ring/50`. A sign-in screen is allowed exactly one loud object (the cobalt CTA); the field is not it.
- **Anchor flash** (`0 0 0 2px hsl(var(--primary) / 0.32)`): the 900ms `anchor-target-flash` ring that marks a section reached by a deep link, holding as a static 2px ring under reduced motion.

### Named Rules
**The Flat-By-Default Rule.** Surfaces are flat at rest. Shadows appear only as a response to state (hover, elevation, focus) or as the constrained auth-mark and toast exceptions. Never pair a 1px border with a 16px+ blur drop shadow on the same element (the ghost-card pattern) — pick a tonal step or `shadow-xs`, never a wide decorative shadow.

**The Tonal-Step Rule.** When you need to separate two surfaces, step the background token (`--background` → `--card` → `--muted`) before reaching for a shadow. A 1px `--border` hairline plus a tonal step is the default depth recipe.

## Shapes

Rounded, restrained, and tiered by component class. Corners never get loud.

- **Base radius** (`--radius`): 0.75rem (12px). All other radii derive from it.
- **Cards, panels, dialogs, sheets, code blocks, icon containers, identity tiles** (`rounded-xl`, 16px): the largest radius in the system. Cap for cards and panels is 16px — no 20/24/28/32/40px card radii.
- **Buttons, inputs, nav items, menu/popover/tooltip surfaces** (`rounded-md`, 10px): the control radius.
- **Segmented-control tracks, toasts, the legacy code-container utility** (`rounded-lg`, 12px): the mid-size shell radius.
- **Tags, status chips, the range thumb** (`rounded-full` / pill, 9999px): full-pill is reserved for tags and status chips, never for cards or buttons.
- **Identity tiles** (`rounded-xl`, 16px): the 48px `auth-mark` and the 56px account initials tile take the card corner, never the pill — an identity mark is a panel, not a chip.
- **Control heights:** 36 / 40 / 44 / 48px — `h-9` compact, `h-10` default, `h-11` for auth fields, the auth CTA, and every touch target; `h-12` for the MFA code field. Phones lift to 44px through `max-sm`; a touch-first viewport — a coarse *primary* pointer — gets the same 44px floor. A desktop merely fitted with a digitizer is still a mouse-driven console, keeps its density, and its compact controls (28–36px) stay above the 24px WCAG 2.5.8 floor.
- **Borders:** 1px `--border` everywhere by default. The only >1px rules are neutral 2px bottom rules on the pinned console header cells (`config-thead` / `ModelListHead`, `border-b-2 border-border/70`). A colored `border-left/right` accent stripe on cards, list items, or alerts is prohibited: active state is a tonal step, never a stripe.

### Named Rules
**The Radius Cap Rule.** Cards and panels cap at `rounded-xl` (16px). Save full-pill for tags and status chips; nav items use the control radius `rounded-md` (10px). No 24/28/32/40px card radii, no pill buttons.

**The No-Stripe Rule.** A colored >1px stripe never marks state anywhere in the system — active nav items are a filled `--sidebar-accent` step plus `font-medium`, and the only >1px rules are the neutral 2px console header bottom rules. The Logs tab strip's 2px cobalt underline is the single functional exception, because it marks the active log view. Never use a colored `border-left/right` accent stripe on cards, list items, or alerts.

## Components

For each component, the character line first, then shape, color, states, and distinctive behavior.

### Buttons
Tactile and confident, but quiet — the primary CTA is the highest-contrast object on screen, everything else recedes.
- **Shape:** `rounded-md` (10px), `h-10 px-4 py-2` default; `text-sm font-semibold tracking-[0.01em]`; `transition-[color,background-color,border-color,box-shadow] 200ms`.
- **Primary:** `bg-primary text-primary-foreground shadow-xs hover:bg-primary/90` — cobalt with white ink in dark mode, and cobalt with white ink in light mode. Never invert to foreground ink.
- **Destructive:** `bg-destructive text-white shadow-xs hover:bg-destructive/90`; focus ring is `ring-destructive/20` (`/40` dark).
- **Outline:** `border border-border/80 bg-background/80 shadow-xs backdrop-blur-sm hover:border-primary/35 hover:bg-accent/70` — the one place `backdrop-blur` appears on a button, a deliberate constrained set. Dark mode uses `bg-input/30 border-input`.
- **Secondary:** `bg-secondary/85 text-secondary-foreground hover:bg-secondary`.
- **Ghost:** `hover:bg-accent/70 hover:text-accent-foreground` — no border, no fill at rest.
- **Link:** `text-primary-ink underline-offset-4 hover:underline` — the ink token, because a link *is* small cobalt text.
- **Focus (all):** `focus-visible:border-ring focus-visible:ring-ring/50 focus-visible:ring-[3px]` — a 3px ring, the strongest focus signal in the system. `aria-invalid` switches the ring to `ring-destructive/20` (`/40` dark) and the border to `destructive`.
- **Sizes:** default `h-10`; `sm` `h-9`; `lg` `h-11`; `icon` `size-10`; `icon-sm` `size-9`; `icon-lg` `size-11`. Default, `sm`, `icon` and `icon-sm` lift to a 44px floor on phones (`max-sm:h-11` / `max-sm:size-11`); on a coarse primary pointer the shared control-slot floor enforces 44px across all sizes. Icons scale to `size-4` by default.
- **The page CTA:** a page offers exactly one Add action, and it is the same object whether it renders in the page header or in the empty state — `default` variant, `sm` size. `sm` is not a demotion here: the page-header action row is a 36px metric, and an empty state's CTA must not be 4px taller than the same button in the header, or the page's primary action changes weight when the collection stops being empty. While the collection is empty the empty state owns the CTA and the header hides its copy, so the first step is never split across two identical buttons. Header actions that merely compete for the row stay `outline`. There is no `.btn-action` helper: it restated the base's transition utilities.
- **Auth CTA:** primary, `h-11 w-full gap-2` (with `.btn-press`) — 44px tall, full column width. The vestibule shows exactly one primary button: the passkey button when the account has one, otherwise the password submit; whichever loses becomes `outline`.
- **Press:** `.btn-press:active { transform: scale(0.98) }` (100ms), neutralized under reduced motion.

### Header Chip and Header Icon Button
One surface for the controls a page header carries, so a picker and a popover trigger read as the same object.
- **Chip:** `h-9 cursor-pointer gap-2.5 whitespace-nowrap rounded-md border border-border/60 bg-transparent px-2.5 text-sm font-normal text-foreground shadow-none backdrop-blur-none transition-colors hover:border-border/80 hover:bg-muted/10`, focus `ring-1 ring-foreground`; the hover is restated under `dark:` because the primitives beneath carry their own `dark:hover:bg-*` at higher specificity. Used by the model picker (mono `text-[11px]` for the id), the Usage date range, the Chat/Images protocol endpoint, and the model-picker fallback while the catalog loads or is missing. A **read-only** chip keeps the surface without the hover (`hover:border-border/60 hover:bg-transparent`) and carries no chevron — a disabled trigger that shows one promises a menu it cannot open.
- **Icon button:** `h-9 w-9 rounded-lg text-muted-foreground hover:bg-muted/50 hover:text-foreground` (`size="icon-sm"`). Refresh, settings, pause. A destructive icon (`hover:text-destructive hover:bg-destructive/10`) is the one variant.
- **On-state:** `bg-muted text-foreground` — the tonal step, never inverted ink. A switched-on toggle that fills itself with `--foreground` out-shouts the primary CTA beside it. This is deliberately *not* the selected-state recipe: a settings or refresh toggle reports "this panel is open", where a selected segment reports "this one is the chosen value out of these". Cobalt tint is for the second.
- **Selected and read-only are different signals:** the on-state says "this panel is open", the chip border says "this opens something". Neither is a color accent.
- **Source:** `frontend/src/lib/controlMetric.ts` (`HEADER_CHIP_CLASS`, `HEADER_ICON_BUTTON_CLASS`, `HEADER_ACTIVE_CLASS`); metrics are stated under §Layout → Control metrics.

### Status Badge (signature)
A labeled chip, not a swatch. Color is redundant; the text label is the signal, and the chip is static so it carries no live region.
- **Shape:** `rounded-full border px-2 py-0.5 text-xs font-medium`, `Badge variant="outline"`, slot `truncate`. No `role="status"` on the chip; a table of hundreds of rows must not mint hundreds of announcers. The single result-count region owns live feedback.
- **State:** rendered as `bg-<token>/15 text-<token> border-<token>/25–30`. Two families: `status` (success/warning/error/unknown) and `http` (`GET`→`--http-get`, `POST`→`--http-post`, `PUT`/`PATCH`→`--http-put`, `DELETE`→`--http-delete`). HTTP methods read their own tokens, not the action tints: `--action-rose` was retired, and DELETE belongs to the error family rather than to a rose that no longer exists.
- **Base badge variants** (non-status): `default` (primary), `secondary`, `destructive`, `warning` (`amber-500/15 text-amber-600 dark:text-amber-400`), `outline` (text-only, hover bg-accent).
- **Voice:** chips carrying a **technical token** — HTTP method, status code, duration — set their slot in mono (`font-mono tabular-nums`); chips carrying a **word** — "Admin", "Viewer", "Success" — keep the sans voice. A word label in mono reads as a code value and is a defect.

### Cards / Containers
Flat raised slates, hairline-edged, tonally stepped above the void. `.flight-card` is the recipe's single definition; `frontend/src/components/common/FlightCard.vue` is how callers reach it.
- **Recipe:** `.flight-card` (`rounded-xl border border-border/65 bg-card/85 shadow-card`), with `p-5 sm:p-6` when the panel is a page body, `px-4 py-3` for a compact row group.
- **Variants:** `FlightCard` takes `card` (the panel above), `rail` (a lighter `bg-card/55` ground for the strip of secondary instruments under the KPI band) and `bare` (no surface, for a panel that hides itself). It also takes `as`, because panels are sections and inline surfaces are divs. Geometry stays with the caller — `p-4`, `overflow-hidden`, `divide-y` merge onto the root.
- **Why a component and not only a class:** the two telemetry rails re-spelled `rounded-xl border border-border/60 bg-card/55` by hand and both omitted `flight-card`, so they lost the dark lit edge and sat flatter than the cards above them. A variant cannot drift that way.
- **Panel header:** `frontend/src/components/common/PanelHeader.vue` owns the band — tinted icon, title, trailing controls over `border-b border-border/55`. It reserves 56px (`height="band"`) so a row of panels shares one canvas baseline even when only some carry controls; `height="inline"` lets a header match its neighbour. Trailing controls are a slot because a segmented control, a legend and a monospace subtotal are all legitimate second columns.
- **Corner:** `rounded-xl` (16px).
- **Background:** `bg-card/85` over `--background`; in dark mode the 1px inset top sheen supplies the lit edge.
- **Shadow:** none at rest. The hairline border and tonal step carry depth; hover tightens the border only.
- **Hover:** the border tightens (`hover:border-border/80`). Never a shadow lift.

### Inputs / Fields
A lit-edge control with the strongest focus signal in the system.
- **Style:** `h-10 rounded-md border border-input/80 bg-background/75 px-3.5 py-2 text-base md:text-sm`, `shadow-[inset_0_1px_0_hsl(var(--background)/0.9)]` (the inset top highlight), `backdrop-blur-sm`, `transition-[color,box-shadow,border-color,background-color]`. Dark mode lifts the fill to `dark:bg-input/40` so the field reads as a recess in the slate rather than a hole in it; phones grow it to `h-11`, and the shared touch-target floor keeps it at 44px on tablets.
- **Focus:** `focus-visible:border-ring focus-visible:ring-ring/50 focus-visible:ring-[3px]` — a 3px primary ring, the strongest focus signal in the system.
- **Invalid:** `aria-invalid:border-destructive` + `ring-destructive/20`.
- **Known AA gap (unresolved):** WCAG 1.4.11 asks a field's boundary to reach 3:1 against what surrounds it. `--input` measures **1.44:1** dark (against `--background`; 1.34:1 against `--card`) and **1.38:1** light (1.46:1 against `--card`), and the `bg-input/30–40` fill is too faint to identify the field on its own. The 3px `ring-ring/50` focus ring does clear the bar (5.49:1) once a field is focused, so the gap is on the *resting* stroke. Closing it means either lifting `--input` to roughly `hsl(220 20% 60%)` light / `hsl(222 28% 45%)` dark — which visibly changes every field in the product — or giving fields a fill that reaches 3:1 by itself. Both are open design decisions; this paragraph records the measurement so the gap is a decision rather than an unnoticed failure. `--border` is a separate token and its 1.4:1 is not a defect: a divider separates content, it does not outline a control.
- **Placeholder:** `text-muted-foreground` (tuned for AA contrast, not lightened).
- **Auth input (login/setup):** the standard `Input` at `h-11` — same fill, same inset sheen — or `h-12 text-center font-mono text-lg tracking-[0.35em]` for the MFA code field. `.auth-input` in `main.css` changes only the **state** signals, and it is declared **outside `@layer components` on purpose**: `Input.vue` sets the same properties as utilities, and a utility layer outranks every earlier layer no matter how specific the selector is, so an in-layer version never reached the screen. What it owns: focus (`border-color` → `primary/0.65`, plus a 1px `primary/0.55` line and a 2px `primary/0.12` glow, with the `inset 0 1px 0 background/0.9` sheen restated so it survives), hover (`primary/0.28`, guarded with `:not(:disabled):not(:focus-visible):not([aria-invalid="true"])`), and invalid-while-focused (`destructive` border with the same glow shape). Every property the block overrides is restated inside it — hand one back to the utilities and the red error border silently disappears on all six auth screens. Never patch it with `!important`.

### Time Field (`TimeInput`, signature field)
A typed 24-hour clock, so a schedule reads the same on every machine.
- **Why not `type="time"`:** the native control follows the browser locale. On an en-US browser it renders a 12-hour clock with an AM/PM picker and cannot be asked to do otherwise, while the wire format the proxy stores and displays is 24-hour `HH:MM`. One field type, one clock.
- **Shell:** the standard `Input` at its compact metric — `h-8 text-xs` inside a pricing band — with `text-data` so clock columns align, `inputmode="numeric"`, `maxlength="5"`, and no `autocomplete` or `spellcheck`.
- **Editing:** focus selects the whole value, and while the field is focused it holds the operator's own text rather than a normalized rewrite — typing `1` must not become `01:00` under the caret. Typing `9`, `930` or `09:30` and leaving the field commits `09:30`.
- **Commit and revert:** blur normalizes and emits only when the clock actually changed; `Enter` commits and releases focus; `Esc` restores the stored value. Input the parser cannot read reverts to the stored clock instead of reaching the form, so an unreadable time never turns into a validation error the operator has to decode.
- **Rule:** a clock is a `TimeInput`. A native time input, a free-text field validated on submit, or a 12-hour format is a defect — the operator reads these next to timestamps that are already 24-hour.
- **Source:** `frontend/src/components/ui/time-input/TimeInput.vue`, parsing in `frontend/src/utils/clock.ts`.

### Auth Screen — "The Vestibule" (signature surface)
One centered column, no card, one primary action. Every screen before the console opens renders through `AuthShell`: login, first-run setup, force-change-password, invite acceptance, OAuth completion, email verification, forgot-password, and reset-password.
- **Shell:** `min-h-dvh` column, `px-4 py-8 sm:py-10`; block `max-w-sm` centered; the `.auth-enter` entrance (500ms `cubic-bezier(0.16, 1, 0.3, 1)`, a 14px rise plus fade, from an already-visible default).
- **Atmosphere:** `.login-bg` — one horizon wash: a cobalt radial at `50% 14%` plus a quieter magenta radial at `76% 86%`, with a blurred ambient glow behind the mark. No two-axis grid. The wash sits behind the form and takes no pointer events.
- **Header — identity lockup:** the 48px `.auth-mark` (`rounded-xl`, `ring-1 ring-primary/25`, a 28px logo) sits **beside** the product name (`brand-heading text-sm text-foreground`, `gap-3`), so mark and name read as one lockup. The screen title follows as `.brand-heading mt-6 text-xl sm:text-2xl`, then an optional `mt-2 max-w-sm text-sm text-muted-foreground` description. The product name is never a stacked line above the title: a small label in that position is an eyebrow, and the system does not use one.
- **Fields:** `.auth-input h-11` inside `flex flex-col gap-4` groups (`gap-1.5` within a group); labels `text-sm font-medium text-foreground/90`. The field keeps the console's fill and sheen; only its state signals are the vestibule's own — hover lifts the border to `primary/0.28`, focus sharpens it to `primary/0.65` with a faint glow instead of taking the 3px ring, so the cobalt CTA stays the loudest object on the screen. A password field carries its recovery entry inline, right-aligned in the label row (`text-xs text-muted-foreground`, `hover:text-foreground hover:underline`), a trailing `w-11` reveal button (`Eye`/`EyeOff`, `aria-pressed`, `aria-label` naming the action), and a `text-xs text-muted-foreground` Caps Lock note while the hardware key is down.
- **Credential order:** the passkey action leads — **primary** `h-11 w-full gap-2` with a `Fingerprint` `size-4` glyph on a browser that has proven a passkey, **outline** otherwise — then the hairline divider, then the **whole** password path (identifier, password, submit). The divider opens one branch and never splits the identifier off above it. The password submit is the **outline** twin when the passkey button is primary and **primary** otherwise; OIDC providers follow as `variant="outline" h-11 w-full gap-2` rows. The credential the operator is most likely to hold sits highest, and exactly one cobalt CTA follows it — never two primary buttons on one screen.
- **Dividers:** `h-px flex-1 bg-border` on either side of a `text-xs text-muted-foreground` label — a hairline with a word in it, never a bordered band.
- **Utility row:** theme and language sit in a footer under the form (`mt-10`), held apart by space and a single `h-4 w-px` hairline — no rule across the column, no card. Both use the compact variant of their selector: `ThemeSelector compact` is icon-only (`Sun`/`Moon`/`Monitor`, 30px segments, `title` plus an `sr-only` label, active item on a `bg-muted` step) and `LanguageSelector compact` drops its border and height (`h-9`, borderless trigger). Both grow to 44px under `md`. The labelled forms stay in Account → Preferences.
- **MFA challenge:** one `h-12` code field (`required` is semantic only — the form is `novalidate`), plus text-link actions at `h-8 px-0 text-xs text-muted-foreground` — the only `link` buttons in the vestibule. "Use a different account" and "go back" both return to the same column, never to a new screen.
- **Errors and empty fields:** the server's verdict is a destructive `Alert` above the form (`mb-4`, `CircleAlert` glyph, `animate-in fade-in slide-in-from-top-2 duration-300`), and the session-ended notice takes the same shape with `Info`. A field the operator left empty is not an alert: it gets `aria-invalid`, focus, and a `text-xs text-status-error` hint beneath it, id-referenced from `aria-describedby`. Every auth form is `novalidate`, so the browser's own bubbles never mix with these. Editing a field retires both — a stale verdict never sits under corrected text.
- **Loading copy:** a submit in flight names its action — "Signing in…", "Verifying…", "Waiting for passkey…" — never a generic "Loading…".
- **Motion:** the block entrance is the screen's only authored moment; the error alert is the one nested arrival. Everything else is a spinner, and the global `prefers-reduced-motion` rule neutralizes both.

### Navigation (`NavSidebar`)
A recessed rail; items are quiet at rest and marked by a filled tonal step when active.
- **Shell:** `--sidebar-width` 16rem / icon-collapsed 3rem / mobile drawer 18rem, `bg-sidebar`, `border-r border-sidebar-border` (left side), fixed `inset-y-0`. Collapse slides the full-width rail on `transform` (200ms linear) while the desktop gap snaps to the new width once; width, `left` and `right` are never animated. A 24px circular handle straddles the rail edge and carries `shadow-xs`; it keeps that 24px disc at every pointer type and only its hit area grows (to 44px) on coarse pointers, so the handle never looks different on a touchscreen. The rail sits above page chrome (`z-30`) because a sticky page header also uses `z-10` and would otherwise paint over the half of the handle that crosses the edge. The inner shell is a `role="complementary"` landmark so the brand header and account footer (which sit outside the inner `<nav>`) stay reachable by landmark navigation.
- **Items:** shadcn `SidebarMenuButton` — `rounded-md p-2 text-sm`, `min-h-8` (`max-md:min-h-11` for touch), `SidebarMenu` `gap-0.5`, `transition-colors`. Navigation rows are **exempt from the global touch-target 44px floor** — that floor is for form and action controls, and applying it to the rail turns the menu into a scrolling band on a touch-first device; the `max-md` floor covers phones. Section seams are `p-2` groups tightened to `py-1` inside a `gap-1` column (plus `py-3` on the scroll area), so a break reads as `4 + 4 + 4` rather than a 24px band. Active: `data-[active=true]:bg-sidebar-accent` (`#22252B` in dark) + `text-sidebar-accent-foreground` + `font-medium`, and the link itself is `aria-current="page"` — the tonal step plus the label carries the state, never a stripe. Hover uses the same step. Collapsed state shows the label as an immediate tooltip.
- **Brand header / account footer:** the version chip is a mono `text-[10px]` badge on `border-sidebar-border/60`, with a `bg-status-warning` dot plus `sr-only` text when an update is available. The wordmark is `shrink-0` and the chip truncates, so the two never overlap at 16rem. Collapsed, the brand drops the 32px tile and shows the bare mark at the rail's 16px glyph size — a 32px box would run into the handle parked on the edge. The footer is the account menu: a 32px `rounded-md bg-muted` initials tile + `text-xs font-semibold` name + `text-[11px]` role, opening an upward `DropdownMenu` (`w-56`, `slide-in-from-bottom-2 150ms`) that carries **Account**, **Preferences** and **Sign-in & security** as its first group, then logout as `text-destructive focus:bg-destructive/10`. The account workspace lives here, not in the nav sections — it is identity, not configuration.
- **Section labels:** `text-[11px] font-semibold tracking-[0.14em] uppercase text-sidebar-foreground/70` — the label rail at its widest tracking, used **only** for the nav section groups (Overview / Catalog for viewers / Playground / Access / Configuration). Access covers who may call the proxy (own API keys for everyone; Team and Instance sign-in for admins); Configuration is the admin-only instance surface (Providers, Models, MCP Servers, Settings). No group carries a single item whose name repeats the label.

### Personal-Settings Panels (Account)
Read top-to-bottom, not scanned: one centered `max-w-4xl` column under the Account shell's Profile / Preferences / Sign-in & security tabs, made of stacked hairline panels, one topic each, ordered by task frequency and factor strength.
- **Panel:** the standard panel recipe (§Cards / Containers), one topic per panel, ordered by task frequency and factor strength; anchor targets carry `scroll-mt-6`. Heading `font-medium` (the identity name is `text-lg font-semibold`), optional status/count badge beside it, description `mt-1 text-xs text-muted-foreground`, muted topic icon at the trailing edge, body `mt-4`. The header tab strip is the only navigation between the identity, preference and credential halves; do not add a second in-page menu or a pair of cross-links.
- **Instance sign-in:** the admin-only `/config/console-auth` page keeps the same panel recipe in a centered `max-w-3xl` form column with a sticky save bar (§Layout → Instance sign-in) — instance policy stays visually and structurally separate from personal credentials. SMTP and Resend details appear only when their delivery block is enabled, saved OIDC providers start collapsed, and the form provides field-level errors, discard and dirty-leave protection.
- **Rows:** definition rows `flex flex-wrap items-center justify-between gap-3 py-3` inside a `divide-y divide-border/50` `<dl>`; list rows `rounded-lg border border-border/50 px-3 py-2.5`; empty states reuse that hairline row with a `bg-muted/15` step and centered muted copy. Every row control clears `min-h-11` on touch.
- **Identity tile:** a 56px `rounded-xl border border-border/50 bg-muted` initials tile, `text-lg font-semibold text-muted-foreground`, `aria-hidden`, beside a `truncate text-lg font-semibold` username and a `truncate text-xs text-muted-foreground` email.
- **Values:** identifiers, dates, and counts in mono (`.text-data`, `text-xs font-mono`); prose in Manrope. A username or ID in the display face is a defect.

### Spec-Sheet Cell (`MetricCell`, signature pattern)
The log-details metric grid is the densest thing in the product, and its cell is reused verbatim instead of re-declared per view.
- **Cell:** `bg-card p-3 sm:p-4 flex flex-col gap-1.5 sm:gap-2 min-w-0`. The parent grid owns the hairline dividers; cells never draw their own.
- **Label rail:** `text-[11px] font-semibold uppercase tracking-wider text-muted-foreground`, with a trailing icon slot.
- **Value:** `.text-data` inline; `.text-metric` when the cell is the hero of its row. The value takes a semantic color (`text-status-success`, `text-action-blue`, …) only when the value *is* a category, never to decorate a plain count. There is no `.metric-*` family: it was five classes that restated `.text-metric` plus one ink, and by the end nothing referenced them.

### Segmented Control
Mutually-exclusive views chosen in place: page tabs, list/table switches, chart metrics, theme and scope pickers. One `SegmentedControl` / `SegmentedControlItem` pair owns the grammar.
- **Track:** `raised` is the default — `flex items-center gap-0 bg-muted/60 p-[3px] rounded-lg border border-border/55`, 36px tall with `md` segments. `quiet` drops the track for the icon-only theme switcher; `fill` stretches every segment to the available width.
- **Size:** `md` is the default 30px segment with `text-xs`; `sm` is the compact 11px form used by chart and log toggles; `icon` is a 32px square (`size-8`) for glyph-only controls. The 32px is chosen for the row it lives in, not for the glyph: 32 + 6px of track padding + 2px of border lands the switch on the 40px toolbar-band metric, so an icon view toggle sits on the baseline of the search field beside it. `md` stays 30px because its tab strips live in page headers, where the metric is 36px. Every size clears 44px on a coarse primary pointer through the shared `.touch-target` floor.
- **Segment:** `rounded-md border transition-all duration-200`, `px-3 py-1.5 text-xs` at `md` (`max-md:min-h-11 max-md:px-4` for phones); `caps` opts into uppercase tracking for compact mode toggles. Both states carry a border — active `border-primary/45 bg-primary/15 text-foreground font-semibold`, inactive `border-transparent text-muted-foreground hover:bg-primary/8 hover:text-foreground` — so the label never shifts by a pixel when the selection moves. The `quiet` variant is trackless: active `bg-primary/15 text-foreground`, inactive `text-muted-foreground hover:bg-primary/8 hover:text-foreground`.
- **State:** `aria-pressed` for toggles, `aria-current="page"` for route tabs. The selected segment wears the system selected-state recipe (see **The One-Selection Rule**), not a tonal step: a cobalt tint and a cobalt edge over the track. `bg-background` on the pill is a defect — on this page `--background` *is* the page, so the selected segment would render identical to the surface behind the track.
- **The tint carries it:** `bg-primary/15` over the `raised` track clears the 3:1 non-text floor against its own track, so the state reads without a drop shadow. The label also moves from `text-muted-foreground` to `text-foreground`.
- **Rule:** callers use the primitive and its variants; a local button group or page-specific track class is a defect.

**The One-Selection Rule.** Cobalt owns interaction, so every control that reports "this one is selected" wears one recipe: `border-primary/45 bg-primary/15`, label in `text-foreground` (`SELECTED_CLASS` in `frontend/src/lib/controlMetric.ts`). Segmented controls, tabs, quick-filter chips, provider-strategy cards, current-page pagination, selected reasoning keys and batch-edit capability rows all read from it. A control inside an already-tonal track drops the border and keeps the tint (`SELECTED_QUIET_CLASS`). The tonal `bg-accent`/`bg-muted` step is for containers lifting off the page, never for reporting selection. The Logs tab strip's 2px cobalt underline is the one sanctioned exception, because a tab strip arrives already understood.

### Role-Switched Routes
One route may render different views by role when both roles work on the same data: `/models` renders the management UI for admins and the read-only catalog for viewers. Rules for this pattern:
- The role switch must be **synchronous** (derived from the auth store's JWT, never async) so there is no flash of the wrong view.
- Nav placement and command-palette grouping follow **each role's mental model** (Catalog for viewers, Configuration for admins) while pointing at the same route; legacy URLs redirect by route name.
- Keep this pattern rare — admin tools otherwise live under `/config/*` with an `adminOnly` route guard.

### Pricing Time Bands (signature form pattern)
One card is a *band* — a timezone, the weekdays its ranges start on, and the rates they all share — so "peak is 01:00–04:00 and 06:00–10:00 UTC" is stated once instead of re-entering the timezone, the days and the rates per range. Storage stays the flat one-window-per-range list the API accepts; the band exists in the editor only.
- **Shell:** a `rounded-lg border bg-muted/10` fieldset inside the model or provider form's own panel, `space-y-2.5` between bands, `px-3` internal gutter. This is a form inside a form: the band is a nested surface one tonal step above the panel, never a card with its own shadow, and never a second panel recipe.
- **Identity row** (`flex flex-wrap items-center gap-2 px-3 py-2`): the timezone `Input` at `h-8 w-40 text-data text-xs`, a `text-[11px]` muted preposition, then the weekday toggles — seven `rounded px-1.5 py-0.5 text-[11px]` buttons carrying `aria-pressed`, selected filled `bg-foreground text-background` and unselected `text-muted-foreground hover:bg-muted`. The inverted fill is the one place a selected control may use full ink: these are 11px glyph cells inside a form body, not a header toggle competing with a primary CTA. Days are chosen once per band and the range rows below inherit them; the band's summary follows as `text-[11px]` muted.
- **Range rows:** `TimeInput` start, a `text-[11px]` muted `→`, `TimeInput` end, then a ghost `X` at `p-1`. Adding a range proposes the band's next free hour (an overnight `22:00–08:00` for a new band), so the control never hands back a collision it already knows about. Deleting a band's last range deletes the band — a band *is* its ranges.
- **Rates:** a `grid-cols-2 sm:grid-cols-4 gap-2` grid of `text-[11px]` muted labels over `h-8 text-data text-xs` `NumberInput`s for the primary dimensions, with the remaining dimensions behind a chevron disclosure that opens itself whenever one of those rates is already set. An empty rate means "inherit" and shows the inherited placeholder.
- **Validation in place:** overlapping ranges mark the offending start and end fields `aria-invalid` and turn that band's border to `border-status-warning/60`; a timezone the platform cannot resolve is marked the same way. Each failure adds one `text-[11px] text-status-warning` sentence under the list, never a toast — the field is where the operator has to act.
- **Empty state:** a `rounded-md border border-dashed border-border` strip with one muted `text-[11px]` line. No illustration, no centered icon tile.
- **Repeated controls carry repeated names:** every rate input's `aria-label` appends the band's clocks and timezone (`Input rate · 01:00–04:00, 06:00–10:00 · UTC`), because one field label appears once per band.
- **Source:** `frontend/src/components/models/PricingTimeWindowEditor.vue`, grouping in `frontend/src/utils/pricingTiers.ts`.

### Color-Tinted Icon Container (signature)
`.icon-container` (and its `.icon-container-sm` page-header size, `h-8 w-8 rounded-md`): `p-2.5 rounded-xl min-h-11 min-w-11`, `bg-linear-to-br from-primary/20 via-primary/10 to-action-blue/12`, `ring-1 ring-primary/30`, `inset 0 1px 0 primary/0.26`. The signature treatment for the icon beside a page title or section heading — a flat, tinted, lightly-ringed tile with a top sheen.

### Brand Tile (`BrandMark`)
The tile that carries a model or provider logo in lists, pickers, log rows and the config sheets.
- **Two surfaces, one shape:** a logo sits on `bg-card` with a 1px `--border`; when nothing resolves, the tile switches to the muted identity surface (`bg-muted`, `border-border/50`) and shows the name's first letter in `font-semibold uppercase text-muted-foreground`. A missing logo is an initial, never a generic glyph and never an empty hole.
- **Sizes:** `xs` 16px `rounded` (log rows, pickers), `sm` 28px `rounded-md` (table rows), `md` 32px `rounded-lg` (list rows), `lg` 36px `rounded-lg` (provider tiles, sheet preview), `xl` 48px `rounded-xl` (model form preview). The mark fills 12/18/20/20/32px inside them.
- **Pill variant** exists for the round 16px log chips only; everything else takes the size's radius.
- **Mono marks** are `currentColor` SVGs and take `.icon-mono`, which dark mode inverts. Fixed-palette marks are left as shipped — a configured `icon_url` is always used verbatim and never tinted.
- **Source:** `frontend/src/components/common/BrandMark.vue`, resolution in `frontend/src/utils/icons.ts`.

### Range Slider (signature control)
Used by Smart Routing mode-weight sliders. `appearance-none` + `.range-thumb`; track `0.5rem rounded-full bg-muted`, thumb `1rem rounded-full border-2 bg-background bg-primary` with a `primary/40` shadow; hover `scale(1.12)`, active `scale(0.96)`, focus `0 0 0 2px background, 0 0 0 4px ring`. Reduced-motion removes the thumb transform.

### Tooltip
The label for a control that has no room to say what it is. One line, always a short noun phrase, never a paragraph and never the only place a needed instruction lives.
- **Surface:** `bg-popover text-popover-foreground`, `border border-border/80`, `rounded-md`, `px-3 py-1.5 text-xs`, `shadow-overlay`. No arrow, no caret, no pointer triangle.
- **Behaviour:** appears on hover and on keyboard focus of its trigger; never on click, never persistent. The trigger keeps its own accessible name — a tooltip repeats it, it does not replace it.
- **Size:** a tooltip is not a target. A trigger smaller than 24px does not earn `tabindex` just to reveal one: an indicator that only restates its own `aria-label` stays out of the tab order, and a control that acts grows to the 24px floor instead.
- **Source:** `frontend/src/components/ui/tooltip/`.

### Toasts (vue-sonner)
Top-right, themed via the same tokens; sit on `--background`, hairline `--border`, `shadow-lg`, with the semantic status icons for success/info/warning/error. No celebratory motion.

### Dialog / Sheet
One overlay shell, two families: centered dialogs and edge sheets share the portal, scrim, close control, header and footer grammar.
- **Dialog:** `bg-card`, `border-border/60`, `rounded-xl`, scrim `--overlay`, `shadow-overlay`. The alert dialog is the same shell, so it no longer renders `bg-background` with a `shadow-lg` that this document had already ruled out. Sizes `sm` (28rem), `md` (32rem, default), `lg` (42rem), `xl` (36rem) and `screen` (96vw × 86vh, capped at 1500px). Layout is `padded` (default) or `flush`; the `palette` and `media` variants cover the command palette and image lightbox without per-call positioning classes.
- **Sheet:** side sheets fill the viewport height with `bg-card` and a hairline edge; top and bottom sheets size to content. Horizontal sizes are `sm` 440px, `md` 480px, `lg` 520–600px, `xl` 640–760px and `2xl` 550–1000px. The `sidebar` variant supplies the mobile nav's width and tone; `none` lets any other drawer supply its own width.
- **Header:** Dialogs support `plain`, `band` (padded tonal strip with icon tile and reserved close-button space), `divided` (inline title with a bottom rule) or `sr-only`; Sheets use `band` or `sr-only`. Pass `icon`, `title` and `description`; the header owns the type scale. The shared close control is 44px on a coarse primary pointer.
- **Palette:** the command palette is the `palette` variant with `layout="flush"`, and its search row keeps the top-right corner clear for the shared close control (`pr-12`, `pr-16` on a coarse pointer where that control is 44px) instead of parking a keycap under it. The keys it listens for (↑↓, Esc, ↵) are taught in the footer band, so the corner belongs to the button alone.
- **Footer:** Dialog footers are `plain` actions or `bar` (hairline top, tonal fill, page gutter); sheet footers always use the bar treatment. `justify="between"` splits secondary and primary actions.
- **Layer:** surfaces come in two stacking layers, `base` (`z-50`) and `top` (`z-[100]`), owned by `frontend/src/components/ui/dialog/layers.ts`. A surface opened by a page control uses `base`; a surface that interrupts another one — a confirm over a sheet, a step-up over whatever asked for it — uses `top`. Inside one layer the paint order is declaration order, so a confirm that shares `base` with the sheet it guards is buried the moment a view declares the guard first: the sheet's scrim takes the click and the sheet itself is `pointer-events: none` while the confirm owns the pointer, which reads as a frozen page. `AlertDialogContent` defaults to `top` for that reason; pass `layer` to override.
- **Rule:** callers pass variants, not class strings. A recurring width or layout earns a variant; one-off shell classes belong in the primitive.

### Step-Up Dialog
A reauthentication gate that interrupts without leaving the current page — the one dialog the console opens on its own.
- **Shell:** the standard `Dialog` (`bg-card`, hairline border, `rounded-xl`, scrim `--overlay`), so it reads as a panel lifted off the console rather than a new screen.
- **Body:** `flex flex-col gap-3`, one `Label` + `Input` group at `gap-1.5`, error text `text-xs text-status-error` directly under the field, `DialogFooter` with `gap-2`.
- **Actions:** the passkey path is the outline button (`gap-2`, `Fingerprint` `h-4 w-4`); the password path is the primary submit. Both disable together while either is in flight, with a `Loader2` spinner in the primary.
- **Rule:** a step-up never navigates. Closing it cancels the pending action and leaves the operator exactly where they were.

### Recovery Surface (render crash)
`AppErrorState`, mounted by `App.vue`'s error boundary when a descendant throws during render, in a lifecycle hook or in an event handler. The console chrome goes down with the failing tree, so this is a full-height centered `max-w-md` column with one primary action — the same "one screen, one action" rule as the vestibule.
- **Header:** 48px `rounded-xl` tile on `bg-status-error/10` with `ring-1 ring-status-error/25` and a `CircleAlert size-6 text-status-error`; then `.brand-heading` title (`errors.somethingWrong`), one `text-sm text-muted-foreground` sentence saying the screen failed to render, and the raw `error.message` in `font-mono text-xs text-foreground/70` — the single detail an operator can quote in a bug report.
- **Details:** a `<details>` on `bg-muted/30` with `border-border/60`; the summary row (`text-xs`) carries a ghost `Copy` button, and the `pre` (`max-h-48`, `text-[11px]` mono) opens with `<ComponentName · hook>` before 12 stack frames.
- **Actions:** primary `Back to dashboard` (`router.replace("/")`, clearing the boundary) and outline `Reload`. The raw message stays visible; the stack stays behind the disclosure so the screen still reads as an explanation rather than a crash dump.
- **Rule:** the boundary clears itself whenever the route changes. A redirect (401 → `/login`, forced password change) must never be hidden behind a crash screen belonging to the route the operator already left.

### Code Blocks & JSON Viewer

Code is a quiet, progressive-gray surface — never a dark editor pane, never a rainbow theme.
- **Code block** (chat messages, log payloads): `rounded-xl` wrapper on `--code-bg` with a `border-b border-code-border` header bar on `--code-header-bg` (language label + copy button, `text-xs text-muted-foreground`), then a `p-4` `<pre>` in IBM Plex Mono `text-[13px] leading-relaxed text-foreground/90`.
- **JSON viewer** (`JsonViewer`): `vue-json-pretty` themed through the syntax tokens at 12px mono (`--vue-json-pretty-theme-*`): keys in `--json-key`, strings/numbers/booleans/null in their syntax tokens, property names in `--foreground`.

## Do's and Don'ts

Concrete visual guardrails grounded in the implemented system.

### Do:
- **Do** set every numeric value — tokens, cost, latency, counts, timestamps, status codes — in IBM Plex Mono with `tabular-nums` (`.text-data` inline, `.text-metric` for large stats).
- **Do** convey depth with tonal background steps (`--card` over `--background`, `--muted/5` page tint) and 1px `--border` hairlines; reserve shadow for `shadow-xs` at rest, ambient glow on hover, and the toast overlay exception.
- **Do** render status and HTTP semantics as labeled `StatusBadge` chips at `/15` tint + `/25–30` border, with a text label as the primary signal; keep the chip static and leave live announcements to one result-count region.
- **Do** use the `config-page-reveal` entrance on every page and the `stagger-fast` / `row-stagger` / `list-stagger` cascades on first render — and let the global `prefers-reduced-motion` rule neutralize them.
- **Do** keep display tracking at −0.02em (floor −0.04em), display weight 600 in-app, and page titles at `text-xl sm:text-2xl`.
- **Do** hit WCAG AA on both themes: tune `--muted-foreground` for readability, never lighten muted text "for elegance," and bump dark-mode body line-height to 1.55–1.6.
- **Do** keep touch targets ≥44px (`min-h-11 min-w-11`) on nav, mobile controls, and every touch-first viewport through the shared control-slot floor — tablets must clear 44px, and a mouse-driven desktop must keep its density even when the machine also has a touchscreen.
- **Do** render JSON and code with the syntax palette on code surfaces only — subtle chroma that reads as structure, never a rainbow theme.
- **Do** build every pre-console screen through `AuthShell` and leave it containerless: one centered `max-w-sm` column, a 48px `auth-mark` locked up with the product name, 44px glass fields, and exactly one cobalt CTA — the passkey button when the account has one, the password submit otherwise.
- **Do** pick the structural grammar by task — flush console for management tables, full-width configuration headers with centered form columns for Settings and instance policy, stacked hairline panels in a centered column for personal settings, containerless for auth — and never mix two on one screen.
- **Do** use the label rail *inside* a panel to name the value beneath it, and let a page heading stand without one.
- **Do** type every clock through `TimeInput`, never a native `type="time"`: the native field follows the browser locale and renders 12-hour AM/PM on an en-US machine, while the format the operator reads beside timestamps is 24-hour `HH:MM`. The field commits a normalized clock and reverts on blur rather than passing an unreadable time to the form.

### Don't:
- **Don't** make it playful/consumer — no cute illustrations, mascots, gamification, or celebratory confetti. This is infrastructure. *(PRODUCT.md anti-reference.)*
- **Don't** ship boring/outdated admin panels — no dense gray-on-gray tables, no circa-2008 enterprise chrome, no cluttered "everything on one screen" dashboards. *(PRODUCT.md anti-reference.)*
- **Don't** use loud color accents — no saturated SaaS gradients, no neon, no rainbow status badges. Color is a subtle low-saturation tinting system for semantic differentiation, never decoration. *(PRODUCT.md anti-reference.)*
- **Don't** ship the generic 2026 AI-tool aesthetic — no cream/sand warm-neutral body backgrounds, no gradient-text headlines, no identical icon+heading+text card grids. Usage's four KPI tier is a compact single telemetry band, not the generic oversized hero-metric marketing template. *(PRODUCT.md anti-reference.)*
- **Don't** pair a 1px border with a 16px+ blur drop shadow on the same element (the ghost-card pattern). Pick a tonal step or `shadow-xs`, never a wide decorative shadow. The auth mark and toasts are the only ambient-shadow exceptions.
- **Don't** over-round — cards and panels cap at `rounded-xl` (16px); save full-pill for tags and status chips; nav items use `rounded-md` (10px). No 24/28/32/40px card radii.
- **Don't** use `border-left`/`border-right` greater than 1px as a colored accent stripe on cards, list items, or alerts. State is a tonal step, never a stripe.
- **Don't** use glassmorphism decoratively. `backdrop-blur` has exactly three sanctioned homes: **sticky console bars** (`config-header-bar` / `config-toolbar` at `backdrop-blur-md`, and the mobile header), where the blur is what lets content scroll under a bar that still reads as the page surface; **controls and transient overlays** (`outline` buttons, inputs and input groups, floating tooltips); and **full-screen media lightboxes**. It is never a card treatment, never a decorative panel, and never a second stacked blur. (`auth-mark` carries a gradient and a shadow, not a blur.)
- **Don't** use `background-clip: text` with a gradient. Display emphasis comes from weight and size, in a single solid color.
- **Don't** put a tiny uppercase tracked eyebrow above a page or a page section. The label rail belongs inside a panel, above the *value* it names; a kicker above a heading is the pattern this system does not use. It is also not a form label: a label sitting directly above an input is a **Label** (`text-xs font-medium`), and setting eight of them as eyebrows turns a filter panel into eight micro-headings competing with the values beneath them.
- **Don't** set a metric or number in Manrope, or introduce a fourth type family. Space Grotesk + Manrope + IBM Plex Mono is the whole system.
- **Don't** introduce true-gray (`0 0%`) mid-surfaces or warm-neutral (`hue 30–100`) tokens. Surface, border, and mid-tone neutrals carry the 220° undertone; only extreme ink tokens may sit at `0 0%` where hue is imperceptible.
- **Don't** reuse the JSON/code syntax tokens outside code surfaces — no rainbow syntax themes, no syntax-colored badges or chart series.
- **Don't** animate layout properties. Motion is `transform`/`opacity` only, exponential ease-out (`cubic-bezier(0.16, 1, 0.3, 1)`), 150–500ms, with a reduced-motion alternative on every animation.
- **Don't** give a static status or HTTP chip `role="status"`. A table of hundreds of rows must not mint hundreds of live-region announcers; the result-count region owns that job.
- **Don't** wrap an auth form in a card, panel, or bordered container. The vestibule has no chrome — a card there turns a threshold into an object on a page.
- **Don't** wrap a flush console table in an outer card, and don't give a stacked settings panel the console's sticky header bar. Each grammar is complete on its own.
