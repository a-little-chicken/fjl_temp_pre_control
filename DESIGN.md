# Design System: FJL Multi-Plant Calciner Control Console
**Project ID:** `fjl-temp-pre-portal` (Local Industrial Console & DeepSeek Harness Embedded Plugin)

## 1. Visual Theme & Atmosphere
The console embodies a **Graphite Precision Control Room** aesthetic—calm, disciplined, low-glare, and engineered to sit seamlessly inside DeepSeek Harness (`dsh`) without visual friction. Rather than flashy consumer gradients or saturated navy dashboards, it uses quiet neutral obsidian and graphite layers separated by hairline borders, allowing only **real operational status** (healthy emerald, review amber, fault coral, active sky) to carry color. Information density is crisp and scannable: operators can read plant health, parameter drift, and weekly model-PK deltas within three seconds while enduring long control-room sessions with minimal eye fatigue.

## 2. Color Palette & Roles
* **Obsidian Canvas (`#111214`)** — Deep neutral primary page background that aligns harmoniously with the `dsh` dark shell and eliminates blue-cast glare.
* **Graphite Panel (`#181a1e`)** — Elevated surface for cards, summary strips, tables, and sticky headers.
* **Elevated Slate (`#202329`)** — Subtle hover surface and nested sub-card background (stage nodes, KPI tiles, segmented control track).
* **Hairline Mist (`rgba(255, 255, 255, 0.08)`)** — Ultra-thin structural dividers and card borders providing clean layering without boxy heaviness.
* **Hairline Focus (`rgba(255, 255, 255, 0.16)`)** — Active/hover border highlight for interactive cards and inputs.
* **Primary Ink (`#f1f3f5`)** — High-contrast crisp off-white for page titles, KPI values, and plant names.
* **Secondary Ink (`#a1a8b3`)** — Neutral cool gray for labels, schedules, units, and body descriptions.
* **Tertiary Ink (`#6b7280`)** — Muted metadata, inactive arrows, timestamps, and empty states.
* **Emerald Signal (`#34d399`)** — Online running state, passed pipeline stage, compliant redline checks, and improved RMSE delta (negative change).
* **Amber Attention (`#fbbf24`)** — Pending Monday morning approval, parameter drift highlights, warnings, and stale data indicators.
* **Coral Fault (`#f87171`)** — Offline/unreachable service, redline violation, failed pipeline step, and degraded RMSE delta (positive change).
* **Cerulean Action (`#38bdf8`)** — Active running indicator, primary drill-down links, and selected tab accent (used sparingly).
* **Indigo Harness (`#a78bfa`)** — Reserved exclusively for the cross-jump link back to the `dsh` AI workbench.

## 3. Typography Rules
* **Primary Font Stack:** `Inter, -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif` — neutral, ultra-legible CJK + Latin pairing.
* **Monospace & Numeric Stack:** `"JetBrains Mono", "SF Mono", ui-monospace, Menlo, monospace` paired globally with **`font-variant-numeric: tabular-nums`** so temperatures, coal flows, latency, and PK deltas align cleanly down every column.
* **Hierarchy:**
  * Page Title: `16px`, SemiBold (`600`), tight tracking (`-0.01em`).
  * Plant Name: `16px`, Bold (`700`), crisp Primary Ink.
  * KPI Headline Figure: `24px`, Bold (`700`), `line-height: 1.1`.
  * Table Headers & Group Titles: `11.5px`, Medium/SemiBold (`500~600`), Secondary Ink.
  * Body & Table Cells: `12.5px`, Regular (`400`), relaxed line-height (`1.5`).

## 4. Component Stylings
* **Sticky Glass Header:** Semi-transparent Graphite Panel (`rgba(24, 26, 30, 0.88)`) with `backdrop-filter: blur(12px)` and a single bottom hairline border. Houses the compact brand mark, title, live sync pill, and a unified **Segmented Control** tab switcher.
* **Segmented Control Tabs:** Recessed Obsidian pill container (`#111214`) with smoothly highlighted active tab (`#262a33` + subtle top inner highlight). Replaces scattered boxy buttons.
* **Cards & Containers:** Gently rounded corners (`12px` for outer cards, `8px` for inner KPI tiles and pipeline stage nodes), flat elevation with hairline borders and whisper-soft ambient shadow (`0 1px 2px rgba(0, 0, 0, 0.28)`). Hover transitions shift border to Hairline Focus with subtle lift (`-1px`).
* **Pipeline Stage Nodes (Retrain View):** Each stage tile carries a `2px` top accent bar matching its status color, a crisp mono stage code (`T1`–`T6`), status dot, and concise Chinese summary. Connected by minimalist SVG chevron arrows.
* **Buttons:** Subtly rounded (`7px`), `6px 12px` padding, hairline stroke, quiet dark fill. Semantic buttons (`批准晋级` emerald tint, `本周跳过` amber tint) use low-opacity tinted fills (`10~14%`) so they read cleanly without shouting.
* **Status Pills:** Compact pill-shaped badges with a `6px` glowing indicator dot, `10~12%` semantic tinted background, and `25~35%` matching border.
* **Tables:** Edge-to-edge clean horizontal dividers only (no vertical prison bars), subtle sticky header (`#14161a`), hover row highlight (`rgba(255,255,255,0.03)`), and amber left-edge accent strictly on drifted parameter cells.

## 5. Layout Principles
* **Edge-to-Edge Breathing Room:** Outer page padding `18px 22px 36px` inside a clean `max-width: 1520px` centered container so wide monitors remain balanced and embedded `dsh` panes feel uncramped.
* **Consistent Vertical Rhythm:** `14px` gap between major bands (header → summary KPI strip → primary matrix/flow cards → history/notes).
* **Responsive Grids:** Auto-fit grids (`minmax(180px, 1fr)` for KPI strips, `minmax(390px, 1fr)` for plant cards) gracefully collapse to single columns inside narrow split panes.
* **Anti-Clutter Principle:** Eliminate redundant nested headers when embedded inside `dsh`; keep explanatory notes muted and compact at the bottom.
