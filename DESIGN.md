---
name: LLM Proxy
description: Flight-Plate Telemetry admin console for a self-hostable multi-provider LLM gateway.
colors:
  surface: "#0F1524"
  ink: "#EEF2F6"
  card: "#161D2F"
  sidebar: "#0B101E"
  sidebar-accent: "#1B253C"
  sidebar-ink: "#D8DFE8"
  sidebar-accent-ink: "#F1F4F9"
  sidebar-border: "#20283C"
  secondary: "#1D2639"
  muted: "#1E2638"
  muted-ink: "#97A5BA"
  accent: "#232F48"
  border: "#2A344B"
  ring: "#3C83F6"
  primary: "#256BEF"
  primary-foreground: "#FFFFFF"
  primary-ink: "#79ADF6"
  destructive-ink: "#F28F88"
  corridor-magenta: "#EC65A8"
  destructive: "#DC3428"
  action-blue: "#65A4EC"
  action-violet: "#B198EB"
  action-amber: "#E6AC56"
  action-teal: "#56CAD2"
  status-success: "#46CE97"
  status-warning: "#EDAA45"
  status-error: "#F28F88"
  status-unknown: "#8F9BAE"
  json-string: "#73DEAC"
  json-number: "#75AEF0"
  json-boolean: "#F17EB8"
  json-null: "#8B9AB1"
  json-key: "#C3CFDF"
  json-keyword: "#B69CF2"
  json-function: "#6AC8F0"
  code-bg: "#0C121F"
  code-header-bg: "#131A2A"
  code-border: "#242D42"
  overlay: "#000000"
  error-light: "#E7726A"
  error-dark: "#F28F88"
  success-light: "#38BC88"
  success-dark: "#46CE97"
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
    letterSpacing: "-0.015em"
    fontVariantNumeric: "tabular-nums slashed-zero"
rounded:
  sm: "8px"
  md: "10px"
  lg: "12px"
  xl: "16px"
  pill: "9999px"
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
    backgroundColor: "hsl(156 58% 54% / 0.15)"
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
    backgroundColor: "hsl(219 86% 54% / 0.15)"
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

## Settings and account layout

Settings, Instance Sign-in (Console Auth), and the three Account pages share the console gutter (`px-4 sm:px-6`). Align headers and forms to the same left edge. Limit form width for readability without centering the page. Use flat sections separated by hairlines instead of stacked cards.

- **Settings** shows all topics stacked in one scrollable page with a sticky right-hand grouped directory that highlights the current topic on scroll. Narrow screens replace the side directory with a compact picker and collapse save status to an icon-only indicator. Search matches topic names, group labels, topic ids, and mounted field labels; choosing a result scrolls to and focuses the matching field. General remains a group; there are no General/Advanced tabs. Legacy `?tab=` and fragment links scroll to their topic. Changes save automatically; offer retry and restore on failure.
- **Account** keeps the Profile, Preferences, and Sign-in & security tabs and their individual routes.
- **Instance Sign-in** keeps its sticky manual save bar, separate from personal credentials and Settings autosave.

<!-- impeccable:design-map -->
Name: LLM Proxy
Colors: primary: ring #3C83F6; tertiary: destructive-ink #F28F88; neutral: surface #0F1524; primary: primary #256BEF; primary: primary-foreground #FFFFFF; primary: primary-ink #79ADF6 (+37 more in the sidecar)
Fonts: Space Grotesk (display, headline); Manrope (title, body, secondary, label); IBM Plex Mono (metric-hero, mono, data, metric)
Type sizes: display 1.25rem–1.5rem (responsive page titles), headline 2rem, title 1.125rem, body 1rem, secondary 0.875rem, label 0.75rem, metric-hero 1.75rem, mono 0.875rem, data 0.875rem (+1 more in the frontmatter)
Spacing: 2 8px, 3 12px, 4 16px, 5 20px, 6 24px, 8 32px, 10 40px, 12 48px, 16 64px
Radius: sm 8px, md 10px, lg 12px, xl 16px, pill 9999px
North Star: "Flight-Plate Telemetry"
Rules:
- The Monochrome-First Rule. Black, white, and the cool-neutral slate ramp carry most of any screen.
- (+15 more)
Elevation:
- Rest card sheen: shadow-card
- (+8 more)
Don't:
- Don't make it playful/consumer — no cute illustrations, mascots, gamification, or celebratory confetti.
- Don't ship boring/outdated admin panels — no dense gray-on-gray tables, no circa-2008 enterprise chrome, no cluttered "everything on one screen" dashboards.
- Don't use loud color accents — no saturated SaaS gradients, no neon, no rainbow status badges.
- Don't ship the generic 2026 AI-tool aesthetic — no cream/sand warm-neutral body backgrounds, no gradient-text headlines, no identical icon+heading+text card grids.
- Don't pair a 1px border with a 16px+ blur drop shadow on the same element (the ghost-card pattern).
- Don't over-round — cards and panels cap at `rounded-xl` (16px); save full-pill for tags and status chips; nav items use `rounded-md` (10px).
- Don't use `border-left`/`border-right` greater than 1px as a colored accent stripe on cards, list items, or alerts.
- Don't use glassmorphism decoratively.
- Don't use `background-clip: text` with a gradient.
- (+8 more)
Components (19): Buttons, Status Badge (signature), Navigation (`NavSidebar`), Personal-Settings Panels (Account), Segmented Control, Role-Switched Routes, Brand Tile (`BrandMark`), Tooltip, Toasts (vue-sonner), Step-Up Dialog, Primary Button, Outline Button, Ghost Button, Input, Flight Card, Status Badge, Nav Item, Dialog, Code Block
Map: frontend/src/composables/useTheme.ts
Map: frontend/src/lib/controlMetric.ts
Map: frontend/src/components/common/FlightCard.vue
Map: frontend/src/components/common/PanelHeader.vue
Map: frontend/src/components/ui/time-input/TimeInput.vue
Map: frontend/src/utils/clock.ts
Map: frontend/src/components/models/PricingTimeWindowEditor.vue
Map: frontend/src/utils/pricingTiers.ts
Full: .impeccable/design-full.md (read a section when you need its detail)
