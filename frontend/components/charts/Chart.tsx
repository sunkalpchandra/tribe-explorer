"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { cn, ticks } from "@/lib/utils";

/** Responsive width for SVG figures. */
export function useMeasure<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const [rect, setRect] = useState({ width: 0, height: 0 });

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      setRect((r) => (r.width === width && r.height === height ? r : { width, height }));
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  return [ref, rect] as const;
}

export interface Scale {
  (v: number): number;
  invert: (px: number) => number;
  domain: [number, number];
  range: [number, number];
}

export function linearScale(domain: [number, number], range: [number, number]): Scale {
  const [d0, d1] = domain;
  const [r0, r1] = range;
  const span = d1 - d0 || 1;
  const fn = ((v: number) => r0 + ((v - d0) / span) * (r1 - r0)) as Scale;
  fn.invert = (px: number) => d0 + ((px - r0) / (r1 - r0 || 1)) * span;
  fn.domain = domain;
  fn.range = range;
  return fn;
}

export interface Margins {
  top: number;
  right: number;
  bottom: number;
  left: number;
}

const DEFAULT_MARGINS: Margins = { top: 12, right: 16, bottom: 26, left: 40 };

/**
 * A frame with margins, recessive grid and axes. Every figure in the Explorer
 * is built on this so gridlines, tick type and label placement stay identical
 * across views.
 */
export function ChartFrame({
  width,
  height,
  xDomain,
  yDomain,
  margins,
  xTicks,
  yTicks,
  xFormat = (v) => String(v),
  yFormat = (v) => String(v),
  xLabel,
  yLabel,
  grid = "y",
  children,
  onPointer,
  onLeave,
  className,
}: {
  width: number;
  height: number;
  xDomain: [number, number];
  yDomain: [number, number];
  margins?: Partial<Margins>;
  xTicks?: number[];
  yTicks?: number[];
  xFormat?: (v: number) => string;
  yFormat?: (v: number) => string;
  xLabel?: string;
  yLabel?: string;
  grid?: "x" | "y" | "both" | "none";
  children: (scales: { x: Scale; y: Scale; innerW: number; innerH: number }) => React.ReactNode;
  onPointer?: (info: { x: number; y: number; dataX: number; dataY: number }) => void;
  onLeave?: () => void;
  className?: string;
}) {
  const m = { ...DEFAULT_MARGINS, ...margins };
  const innerW = Math.max(0, width - m.left - m.right);
  const innerH = Math.max(0, height - m.top - m.bottom);
  const x = linearScale(xDomain, [0, innerW]);
  const y = linearScale(yDomain, [innerH, 0]);
  const xt = xTicks ?? ticks(xDomain[0], xDomain[1], 6);
  const yt = yTicks ?? ticks(yDomain[0], yDomain[1], 4);

  const handleMove = useCallback(
    (e: React.MouseEvent<SVGRectElement>) => {
      if (!onPointer) return;
      const rect = e.currentTarget.getBoundingClientRect();
      const px = e.clientX - rect.left;
      const py = e.clientY - rect.top;
      onPointer({ x: px, y: py, dataX: x.invert(px), dataY: y.invert(py) });
    },
    [onPointer, x, y],
  );

  if (width === 0 || height === 0) return null;

  return (
    <svg width={width} height={height} className={cn("overflow-visible", className)}>
      <g transform={`translate(${m.left},${m.top})`}>
        {(grid === "y" || grid === "both") &&
          yt.map((t) => (
            <line key={`gy${t}`} className="grid-line" x1={0} x2={innerW} y1={y(t)} y2={y(t)} />
          ))}
        {(grid === "x" || grid === "both") &&
          xt.map((t) => (
            <line key={`gx${t}`} className="grid-line" x1={x(t)} x2={x(t)} y1={0} y2={innerH} />
          ))}

        {children({ x, y, innerW, innerH })}

        <line className="axis-line" x1={0} x2={innerW} y1={innerH} y2={innerH} />
        {xt.map((t) => (
          <text
            key={`tx${t}`}
            className="tick-label"
            x={x(t)}
            y={innerH + 14}
            textAnchor="middle"
          >
            {xFormat(t)}
          </text>
        ))}
        {yt.map((t) => (
          <text key={`ty${t}`} className="tick-label" x={-8} y={y(t) + 3} textAnchor="end">
            {yFormat(t)}
          </text>
        ))}

        {xLabel && (
          <text className="axis-title" x={innerW} y={innerH + 24} textAnchor="end">
            {xLabel}
          </text>
        )}
        {yLabel && (
          <text className="axis-title" x={-m.left + 2} y={-7} textAnchor="start">
            {yLabel}
          </text>
        )}

        {onPointer && (
          <rect
            width={innerW}
            height={innerH}
            fill="transparent"
            onMouseMove={handleMove}
            onMouseLeave={onLeave}
          />
        )}
      </g>
    </svg>
  );
}

/** Floating tooltip anchored inside the chart container. */
export function ChartTooltip({
  x,
  y,
  containerWidth,
  children,
}: {
  x: number;
  y: number;
  containerWidth: number;
  children: React.ReactNode;
}) {
  const flip = x > containerWidth - 190;
  return (
    <div
      className="pointer-events-none absolute z-20"
      style={{
        left: x + (flip ? -12 : 12),
        top: y,
        transform: `translate(${flip ? "-100%" : "0"}, -50%)`,
      }}
    >
      <div className="panel min-w-[132px] px-2.5 py-2 text-[11px]">{children}</div>
    </div>
  );
}

export function TooltipRow({
  label,
  value,
  color,
}: {
  label: string;
  value: React.ReactNode;
  color?: string;
}) {
  return (
    <div className="flex items-center justify-between gap-4 py-[1px]">
      <span className="flex items-center gap-1.5 text-ink-faint">
        {color && (
          <span className="h-1.5 w-1.5 shrink-0 rounded-full" style={{ background: color }} />
        )}
        {label}
      </span>
      <span className="numeral text-ink-secondary">{value}</span>
    </div>
  );
}

/** Series legend — present whenever more than one series shares an axis. */
export function Legend({
  items,
  className,
}: {
  items: { label: string; color: string; dash?: boolean }[];
  className?: string;
}) {
  return (
    <div className={cn("flex flex-wrap items-center gap-x-4 gap-y-1.5", className)}>
      {items.map((i) => (
        <span key={i.label} className="flex items-center gap-1.5">
          {i.dash ? (
            <span
              className="h-[2px] w-3.5 rounded-full"
              style={{
                background: `repeating-linear-gradient(90deg, ${i.color} 0 3px, transparent 3px 6px)`,
              }}
            />
          ) : (
            <span className="h-[2px] w-3.5 rounded-full" style={{ background: i.color }} />
          )}
          <span className="text-[11px] text-ink-muted">{i.label}</span>
        </span>
      ))}
    </div>
  );
}

/** Reusable cell heatmap with a 2px surface gap between cells. */
export function Heatmap({
  rows,
  cols,
  values,
  color,
  cell = 22,
  gap = 2,
  onHover,
  format,
  rowLabel,
  colLabel,
}: {
  rows: string[];
  cols: string[];
  values: number[][];
  color: (v: number) => string;
  cell?: number;
  gap?: number;
  onHover?: (r: number, c: number, v: number, e: React.MouseEvent) => void;
  format?: (v: number) => string;
  rowLabel?: (r: string) => string;
  colLabel?: (c: string) => string;
}) {
  const w = cols.length * (cell + gap);
  const h = rows.length * (cell + gap);
  const labelW = 92;
  const labelH = 74;

  return (
    <svg width={labelW + w} height={labelH + h} className="overflow-visible">
      <g transform={`translate(${labelW},${labelH})`}>
        {rows.map((r, ri) =>
          cols.map((c, ci) => {
            const v = values[ri]?.[ci] ?? 0;
            return (
              <g key={`${ri}-${ci}`}>
                <rect
                  x={ci * (cell + gap)}
                  y={ri * (cell + gap)}
                  width={cell}
                  height={cell}
                  rx={2}
                  fill={color(v)}
                  onMouseMove={(e) => onHover?.(ri, ci, v, e)}
                  style={{ cursor: onHover ? "crosshair" : "default" }}
                />
                {format && cell >= 26 && (
                  <text
                    x={ci * (cell + gap) + cell / 2}
                    y={ri * (cell + gap) + cell / 2 + 3}
                    textAnchor="middle"
                    className="pointer-events-none"
                    style={{ fontSize: 9, fill: v > 0.5 ? "#08080b" : "#8b8b98" }}
                  >
                    {format(v)}
                  </text>
                )}
              </g>
            );
          }),
        )}
      </g>
      {rows.map((r, ri) => (
        <text
          key={`r${r}`}
          className="tick-label"
          x={labelW - 8}
          y={labelH + ri * (cell + gap) + cell / 2 + 3}
          textAnchor="end"
        >
          {rowLabel ? rowLabel(r) : r}
        </text>
      ))}
      {cols.map((c, ci) => (
        <text
          key={`c${c}`}
          className="tick-label"
          transform={`translate(${labelW + ci * (cell + gap) + cell / 2},${labelH - 8}) rotate(-45)`}
          textAnchor="start"
        >
          {colLabel ? colLabel(c) : c}
        </text>
      ))}
    </svg>
  );
}

/** Continuous colour key for sequential / diverging encodings. */
export function ColorKey({
  stops,
  min,
  max,
  label,
  format = (v) => v.toFixed(2),
  width = 132,
}: {
  stops: string[];
  min: number;
  max: number;
  label?: string;
  format?: (v: number) => string;
  width?: number;
}) {
  return (
    <div>
      {label && <div className="eyebrow mb-1.5">{label}</div>}
      <div className="flex items-center gap-2">
        <span className="numeral text-[10px] text-ink-faint">{format(min)}</span>
        <div
          className="h-2 rounded-full"
          style={{ width, background: `linear-gradient(90deg, ${stops.join(",")})` }}
        />
        <span className="numeral text-[10px] text-ink-faint">{format(max)}</span>
      </div>
    </div>
  );
}

export function useTooltip<T>() {
  const [tip, setTip] = useState<{ x: number; y: number; data: T } | null>(null);
  const show = useCallback((x: number, y: number, data: T) => setTip({ x, y, data }), []);
  const hide = useCallback(() => setTip(null), []);
  return { tip, show, hide };
}

export const memoTicks = ticks;
export { useMemo };
