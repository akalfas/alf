# DESIGN.md — Alf Interactive 2D Studio

## Brand Essence
Editorial Nordic field-notebook meets kinetic canine obedience studio. Warm, tactile parchment surfaces frame the hand-drawn continuous ink contours of Alf (Norwegian Elkhound), paired with crisp terracotta training-cone accents and responsive physical controls.

## OKLCH Color System
- `--surface-page`: `oklch(0.955 0.016 84)` — Warm limestone studio background
- `--surface-card`: `oklch(0.985 0.009 85)` — Elevated tactile control deck
- `--surface-subtle`: `oklch(0.932 0.019 82)` — Secondary pill & slider track
- `--ink-primary`: `oklch(0.215 0.016 62)` — Charcoal drawing ink
- `--ink-secondary`: `oklch(0.425 0.020 66)` — Field-notes label ink
- `--border-hairline`: `oklch(0.855 0.022 80)` — Crisp 1px divider
- `--accent-terracotta`: `oklch(0.575 0.158 42)` — Active command & cone highlight
- `--accent-forest`: `oklch(0.465 0.098 152)` — Stay confirmation & reward state
- `--accent-xray`: `oklch(0.520 0.145 235)` — Live 24-bone kinematic X-Ray overlay

## Fluid Typography Scale
- `--font-display`: `'Fraunces', Georgia, serif` — `clamp(1.25rem, 1.05rem + 0.9vw, 1.75rem)`, `-0.02em`
- `--font-sans`: `'Plus Jakarta Sans', system-ui, sans-serif` — `clamp(0.875rem, 0.84rem + 0.2vw, 0.98rem)`
- `--font-mono`: `'JetBrains Mono', ui-monospace, monospace` — `tabular-nums` for FPS, distance, and bone metrics

## Spatial Grid & Layout
- Viewport-fitted single-screen studio layout on desktop (`max-width: 1360px`), stacking cleanly on tablet (`768px`) and mobile (`375px`).
- All command buttons enforce `min-height: 52px` tactile tap targets with visible `:focus-visible` rings and keyboard shortcut badges (`1`–`6`, `Space`, `F`, `X`).

## Motion Choreography & Anti-Slop Guardrails
- Zero neon purple/blue gradients or generic SaaS cards.
- UI micro-transitions use transform/opacity only (`cubic-bezier(0.22, 1, 0.36, 1)`), with full `@media (prefers-reduced-motion: reduce)` support.
