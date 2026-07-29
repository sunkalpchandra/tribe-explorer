"use client";

import { useEffect, useMemo, useRef, useState } from "react";

import { DIVERGING, SEQUENTIAL, mix, ramp } from "@/lib/colors";

const SURFACE = "#08080b";

/**
 * Scalp topography over a 10-20 / 10-10 montage.
 *
 * The field between electrodes is interpolated with Shepard inverse-distance
 * weighting on a canvas, clipped to the head disc — the standard way EEG
 * topographies are drawn, so the maps read the way an electrophysiologist
 * expects rather than as a generic scatter of coloured dots.
 *
 * `mode` picks how the incoming 0..1 values are read. Attention weights are
 * magnitudes and get the sequential ramp; a band-power contrast is signed, and
 * has to be drawn diverging around 0.5 or a suppression and an enhancement of
 * the same size would look nothing alike.
 */
export default function Topomap({
  channels,
  montage,
  values,
  size = 260,
  showLabels = false,
  onHoverChannel,
  compact = false,
  mode = "sequential",
}: {
  channels: string[];
  montage: Record<string, [number, number]>;
  values: number[];
  size?: number;
  showLabels?: boolean;
  onHoverChannel?: (channel: string | null, value: number) => void;
  compact?: boolean;
  mode?: "sequential" | "diverging";
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [hovered, setHovered] = useState<string | null>(null);

  const points = useMemo(
    () =>
      channels
        .map((c, i) => ({ c, p: montage[c], v: values[i] ?? 0 }))
        .filter((d) => d.p !== undefined),
    [channels, montage, values],
  );

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = size * dpr;
    canvas.height = size * dpr;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, size, size);

    const r = size / 2;
    const grid = compact ? 40 : 84;
    const step = size / grid;
    const power = 3.2;

    for (let gy = 0; gy < grid; gy++) {
      for (let gx = 0; gx < grid; gx++) {
        const px = (gx + 0.5) * step;
        const py = (gy + 0.5) * step;
        // Canvas space → head space (nose at +y).
        const hx = (px - r) / (r * 0.94);
        const hy = -(py - r) / (r * 0.94);
        if (hx * hx + hy * hy > 1.06) continue;

        let num = 0;
        let den = 0;
        for (const { p, v } of points) {
          const d2 = (p[0] - hx) ** 2 + (p[1] - hy) ** 2;
          if (d2 < 1e-6) {
            num = v;
            den = 1;
            break;
          }
          const w = 1 / Math.pow(d2, power / 2);
          num += w * v;
          den += w;
        }
        const value = den > 0 ? num / den : 0;
        // Fade low weights toward the surface so attention reads as where the
        // model looks rather than as a filled disc. The fade is pre-blended
        // against the known background instead of using globalAlpha: cells
        // overlap by a fraction of a pixel to avoid gaps, and translucent
        // overlaps would double-composite into a visible grid.
        //
        // Diverging maps fade from the *centre* instead: "no change" is the
        // quantity that should recede, and both signs are equally salient.
        const magnitude = mode === "diverging" ? Math.abs(value - 0.5) * 2 : value;
        const t = 0.1 + 0.9 * Math.pow(magnitude, 0.85);
        ctx.fillStyle = mix(SURFACE, ramp(mode === "diverging" ? DIVERGING : SEQUENTIAL, value), t);
        ctx.fillRect(px - step / 2, py - step / 2, step + 0.8, step + 0.8);
      }
    }

    // Feather the rim so the disc does not end in a hard pixel edge.
    const grad = ctx.createRadialGradient(r, r, r * 0.9, r, r, r);
    grad.addColorStop(0, "rgba(8,8,11,0)");
    grad.addColorStop(1, "rgba(8,8,11,1)");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, size, size);
  }, [points, size, compact, mode]);

  const r = size / 2;
  const toPx = (p: [number, number]) => [r + p[0] * r * 0.94, r - p[1] * r * 0.94] as const;

  return (
    <div className="relative" style={{ width: size, height: size }}>
      <canvas
        ref={canvasRef}
        style={{
          width: size,
          height: size,
          maskImage: "radial-gradient(circle at 50% 50%, black 94%, transparent 96%)",
          WebkitMaskImage: "radial-gradient(circle at 50% 50%, black 94%, transparent 96%)",
        }}
      />
      <svg width={size} height={size} className="absolute inset-0 overflow-visible">
        {/* Head, nose and ears */}
        <circle
          cx={r}
          cy={r}
          r={r * 0.94}
          fill="none"
          stroke="rgba(255,255,255,0.22)"
          strokeWidth={1}
        />
        <path
          d={`M${r - r * 0.1},${r - r * 0.93} L${r},${r - r * 1.04} L${r + r * 0.1},${r - r * 0.93}`}
          fill="none"
          stroke="rgba(255,255,255,0.22)"
          strokeWidth={1}
        />
        <path
          d={`M${r - r * 0.94},${r - r * 0.12} q${-r * 0.07},${r * 0.12} 0,${r * 0.24}`}
          fill="none"
          stroke="rgba(255,255,255,0.22)"
          strokeWidth={1}
        />
        <path
          d={`M${r + r * 0.94},${r - r * 0.12} q${r * 0.07},${r * 0.12} 0,${r * 0.24}`}
          fill="none"
          stroke="rgba(255,255,255,0.22)"
          strokeWidth={1}
        />

        {points.map(({ c, p, v }) => {
          const [cx, cy] = toPx(p);
          const isHovered = hovered === c;
          return (
            <g key={c}>
              <circle
                cx={cx}
                cy={cy}
                r={compact ? 1.1 : isHovered ? 4 : 2.2}
                fill={compact ? "rgba(255,255,255,0.5)" : "#08080b"}
                stroke={compact ? "none" : "rgba(255,255,255,0.55)"}
                strokeWidth={0.9}
              />
              {!compact && (
                <circle
                  cx={cx}
                  cy={cy}
                  r={8}
                  fill="transparent"
                  onMouseEnter={() => {
                    setHovered(c);
                    onHoverChannel?.(c, v);
                  }}
                  onMouseLeave={() => {
                    setHovered(null);
                    onHoverChannel?.(null, 0);
                  }}
                  style={{ cursor: "crosshair" }}
                />
              )}
              {(showLabels || isHovered) && !compact && (
                <text
                  x={cx}
                  y={cy - 7}
                  textAnchor="middle"
                  style={{
                    fontSize: 8,
                    fill: isHovered ? "#ececf1" : "rgba(255,255,255,0.4)",
                    paintOrder: "stroke",
                    stroke: "#08080b",
                    strokeWidth: 2.5,
                  }}
                >
                  {c}
                </text>
              )}
            </g>
          );
        })}
      </svg>
    </div>
  );
}
