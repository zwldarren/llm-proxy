---
name: LLM Proxy
description: Flight-Plate Telemetry admin console for a self-hostable multi-provider LLM gateway.
colors:
  surface: "#0F1624"
  ink: "#EDF2F7"
  card: "#162033"
  sidebar: "#0B111E"
  sidebar-accent: "#1B2740"
  sidebar-ink: "#D8E0EB"
  sidebar-accent-ink: "#F0F4FA"
  sidebar-border: "#202B40"
  secondary: "#1D283D"
  muted: "#1E293E"
  muted-ink: "#96A5BC"
  accent: "#23324D"
  border: "#2A374E"
  ring: "#3B82F6"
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
  status-success: "#44CF95"
  status-warning: "#EDAA45"
  status-error: "#F28F88"
  status-unknown: "#8F9BAE"
  json-string: "#73DEAB"
  json-number: "#75B4F0"
  json-boolean: "#F07EB7"
  json-null: "#8B9AB2"
  json-key: "#C2CEE0"
  json-keyword: "#BAA0F2"
  json-function: "#6CC6EF"
  code-bg: "#0C121F"
  code-header-bg: "#131C2B"
  code-border: "#243043"
  overlay: "#000000"
  error-light: "#E66F67"
  error-dark: "#F28B82"
  success-light: "#38BC85"
  success-dark: "#44CF95"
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

<!-- impeccable:design-map -->
Name: LLM Proxy
Colors: primary: primary #256BEF; tertiary: destructive #DC3428; neutral: surface #0F1624; primary: primary-ink #79ADF6; tertiary: action-blue #65A4EC; tertiary: action-violet #B198EB (+35 more in the sidecar)
Fonts: Space Grotesk (display, headline); Manrope (title, body, secondary, label); IBM Plex Mono (metric-hero, mono, data, metric)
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
- Don't put a tiny uppercase tracked eyebrow above a page or a page section.
- Don't set a metric or number in Manrope, or introduce a fourth type family.
- Don't introduce true-gray (`0 0%`) mid-surfaces or warm-neutral (`hue 30–100`) tokens.
- (+5 more)
Map: frontend/src/lib/controlMetric.ts
Map: frontend/src/components/ui/time-input/TimeInput.vue
Map: frontend/src/utils/clock.ts
Map: frontend/src/components/models/PricingTimeWindowEditor.vue
Map: frontend/src/utils/pricingTiers.ts
Map: frontend/src/components/common/BrandMark.vue
Map: frontend/src/utils/icons.ts
Map: frontend/src/components/ui/tooltip/
Full: .impeccable/design-full.md (read a section when you need its detail)
