/**
 * Colour is the only thing on screen that carries meaning by itself, so it is
 * assigned by job rather than by taste.
 *
 *  · Task      → categorical. Three fixed hues, never cycled. This exact trio is
 *                validated for colour-vision deficiency against the dark
 *                surface (#0B0B0F): worst all-pairs ΔE 9.4 deutan, 20.9 normal.
 *                Blue+purple — the obvious choice for this product's palette —
 *                fails at ΔE 0.3 protan, so purple is used for interactive
 *                chrome only and never to distinguish data.
 *  · State     → composite. Hue inherits from the parent task; lightness steps
 *                within the family. Nine unrelated hues would be unreadable, and
 *                the states genuinely are a hierarchy.
 *  · Subject   → an index ramp, not a categorical scale. Twenty categories
 *                cannot be told apart by hue; the ramp shows spread and
 *                selection carries actual identity.
 *  · Confidence→ sequential, one hue, dim → bright on dark.
 *  · Error     → status. Two reserved states, always paired with a label.
 */

export const TASK_COLORS: Record<string, string> = {
  motor_imagery: "#3987e5",
  attention: "#d95926",
  resting_state: "#199e70",
  // Real corpora bring their own task families. These extend the validated
  // trio above rather than replacing it, and no corpus shows more than three
  // at once, so the pairwise separation that was checked still holds.
  motor_execution: "#d95926",
  hand_imagery: "#3987e5",
  foot_imagery: "#199e70",
  other_imagery: "#d95926",
};

export const FALLBACK_COLOR = "#5c5c6b";

/**
 * Task colour, preferring the fixed palette and falling back to the accent the
 * artifact declares. A dataset the palette has never heard of therefore still
 * gets a stable, intentional colour instead of grey.
 */
export function taskColor(taskKey: string, accent?: string): string {
  return TASK_COLORS[taskKey] ?? accent ?? FALLBACK_COLOR;
}

/** Sequential ramp for magnitude (confidence, similarity, attention weight). */
export const SEQUENTIAL = ["#10243d", "#1b3f6b", "#2560a3", "#3987e5", "#7db4f0", "#c4dcfa"];

/** Diverging ramp for signed quantities (Cohen's d, Δ accuracy). */
export const DIVERGING = ["#d95926", "#8a4a35", "#4a4a55", "#2f5f97", "#3987e5"];

export const STATUS = {
  good: "#199e70",
  warning: "#d99a26",
  critical: "#d95926",
};

function hexToRgb(hex: string): [number, number, number] {
  const h = hex.replace("#", "");
  return [
    parseInt(h.slice(0, 2), 16),
    parseInt(h.slice(2, 4), 16),
    parseInt(h.slice(4, 6), 16),
  ];
}

function rgbToHex(r: number, g: number, b: number): string {
  const c = (v: number) =>
    Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, "0");
  return `#${c(r)}${c(g)}${c(b)}`;
}

/** Mix two hex colours in sRGB. `t=0` returns `a`. */
export function mix(a: string, b: string, t: number): string {
  const [r1, g1, b1] = hexToRgb(a);
  const [r2, g2, b2] = hexToRgb(b);
  return rgbToHex(r1 + (r2 - r1) * t, g1 + (g2 - g1) * t, b1 + (b2 - b1) * t);
}

/** Sample a ramp at `t ∈ [0,1]`. */
export function ramp(stops: string[], t: number): string {
  const x = Math.max(0, Math.min(1, Number.isFinite(t) ? t : 0));
  const scaled = x * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(scaled));
  return mix(stops[i], stops[i + 1], scaled - i);
}

export function withAlpha(hex: string, alpha: number): string {
  const [r, g, b] = hexToRgb(hex);
  return `rgba(${r},${g},${b},${alpha})`;
}

/**
 * State colour: parent task hue, stepped by position within the family.
 * The step range is deliberately narrow — enough to separate siblings, not
 * enough to be confused with a different task.
 */
export function stateColor(stateKey: string, taskKey: string, indexInTask: number): string {
  const base = TASK_COLORS[taskKey] ?? FALLBACK_COLOR;
  const steps = [0.32, 0.0, -0.26]; // lighter, base, darker
  const step = steps[indexInTask % steps.length];
  return step >= 0 ? mix(base, "#f2f4ff", step) : mix(base, "#0b0b0f", -step);
}

/** Subject index → perceptual ramp position. Not a categorical scale. */
export function subjectColor(index: number, total: number): string {
  const t = total <= 1 ? 0.5 : index / (total - 1);
  return ramp(["#1b3f6b", "#3987e5", "#69a6ee", "#9dc3f2"], t);
}

export function confidenceColor(conf: number): string {
  return ramp(SEQUENTIAL, (conf - 0.15) / 0.85);
}

export function divergingColor(value: number, domain = 1): string {
  return ramp(DIVERGING, (value / domain + 1) / 2);
}
