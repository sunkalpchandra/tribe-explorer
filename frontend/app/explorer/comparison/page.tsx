"use client";

import dynamic from "next/dynamic";
import { useState } from "react";
import { ArrowDown, ArrowUp } from "lucide-react";

import {
  ChartFrame,
  ChartTooltip,
  ColorKey,
  Heatmap,
  Legend as ChartLegend,
  TooltipRow,
  useMeasure,
  useTooltip,
} from "@/components/charts/Chart";
import { SectionLabel } from "@/components/ui/primitives";
import { SEQUENTIAL, TASK_COLORS, ramp } from "@/lib/colors";
import { preRepresentation, primaryRepresentation, useExplorer } from "@/lib/store";
import { cn, pct } from "@/lib/utils";

const MiniUniverse = dynamic(() => import("@/components/comparison/MiniUniverse"), {
  ssr: false,
});

/**
 * Effective dimensionality is reported but not scored: a representation can
 * spend dimensions on noise as easily as on structure, so "higher" is not
 * automatically "better" and marking a winner would be misleading.
 */
const NEUTRAL_METRICS = new Set(["effective_dim"]);

const METRIC_ORDER = [
  "loso_state_accuracy",
  "cross_subject_retrieval",
  "retrieval_at_10",
  "state_silhouette",
  "subject_decodability",
  "subject_silhouette",
  "compactness",
  "within_subject_accuracy",
  "ece",
  "effective_dim",
];

/** Reliability diagram: does the posterior mean what it says? */
function ReliabilityCurve() {
  const data = useExplorer((s) => s.data)!;
  const [ref, { width }] = useMeasure<HTMLDivElement>();
  const { tip, show, hide } = useTooltip<{ conf: number; acc: number; n: number }>();
  const points = data.metrics.reliability.filter((b) => b.acc !== null && b.n > 4);
  const height = 230;

  return (
    <div ref={ref} className="relative w-full">
      <ChartFrame
        width={width}
        height={height}
        xDomain={[0, 1]}
        yDomain={[0, 1]}
        margins={{ top: 12, right: 14, bottom: 30, left: 38 }}
        xTicks={[0, 0.25, 0.5, 0.75, 1]}
        yTicks={[0, 0.25, 0.5, 0.75, 1]}
        xFormat={(v) => v.toFixed(2)}
        yFormat={(v) => v.toFixed(2)}
        xLabel="confidence"
        yLabel="accuracy"
        grid="both"
      >
        {({ x, y, innerH, innerW }) => (
          <>
            <line
              x1={x(0)}
              y1={y(0)}
              x2={x(1)}
              y2={y(1)}
              stroke="rgba(255,255,255,0.22)"
              strokeDasharray="3 3"
            />
            <path
              d={points
                .map((b, i) => `${i ? "L" : "M"}${x(b.conf!)},${y(b.acc!)}`)
                .join(" ")}
              fill="none"
              stroke="#3987e5"
              strokeWidth={2}
              strokeLinecap="round"
            />
            {points.map((b) => (
              <circle
                key={b.bin}
                cx={x(b.conf!)}
                cy={y(b.acc!)}
                r={4}
                fill="#3987e5"
                stroke="#08080b"
                strokeWidth={1.5}
                onMouseMove={(e) => {
                  const r = (e.currentTarget.ownerSVGElement as SVGSVGElement).getBoundingClientRect();
                  show(e.clientX - r.left, e.clientY - r.top, {
                    conf: b.conf!,
                    acc: b.acc!,
                    n: b.n,
                  });
                }}
                onMouseLeave={hide}
                style={{ cursor: "crosshair" }}
              />
            ))}
            <text
              x={innerW - 4}
              y={y(1) + 14}
              textAnchor="end"
              className="tick-label"
              style={{ fill: "rgba(255,255,255,0.3)" }}
            >
              perfect calibration
            </text>
          </>
        )}
      </ChartFrame>
      {tip && (
        <ChartTooltip x={tip.x} y={tip.y} containerWidth={width}>
          <TooltipRow label="Confidence" value={tip.data.conf.toFixed(2)} color="#3987e5" />
          <TooltipRow label="Accuracy" value={tip.data.acc.toFixed(2)} />
          <TooltipRow label="Windows" value={tip.data.n} />
        </ChartTooltip>
      )}
    </div>
  );
}

export default function ComparisonPage() {
  const data = useExplorer((s) => s.data)!;
  const metrics = data.metrics;
  const reps = data.representations;
  const primary = primaryRepresentation(data);
  const [left, setLeft] = useState(primary);
  const [right, setRight] = useState(
    // The most interesting default contrast is the primary against the
    // strongest thing that is not it, which differs per corpus.
    data.representations.find((r) => r.key !== primary && r.key !== preRepresentation(data))
      ?.key ?? preRepresentation(data),
  );
  const { tip, show, hide } = useTooltip<{ r: string; c: string; v: number }>();

  const best = (key: string) => {
    const higher = metrics.higherIsBetter[key];
    const values = reps.map((r) => metrics.byRepresentation[r.key][key]);
    return higher ? Math.max(...values) : Math.min(...values);
  };

  const formatMetric = (key: string, v: number) => {
    if (key === "effective_dim") return v.toFixed(1);
    if (metrics.units[key] === "acc" || metrics.units[key] === "prec") return pct(v, 1);
    return v.toFixed(3);
  };

  return (
    <div className="h-full overflow-y-auto">
      {/* Side-by-side universes */}
      <div className="grid grid-cols-1 gap-px bg-line lg:grid-cols-2">
        {[
          { rep: left, set: setLeft },
          { rep: right, set: setRight },
        ].map(({ rep, set }, i) => {
          const def = reps.find((r) => r.key === rep)!;
          const m = metrics.byRepresentation[rep];
          return (
            <div key={i} className="relative flex h-[420px] flex-col bg-surface-0">
              <div className="absolute inset-0">
                <MiniUniverse representation={rep} interactive />
              </div>
              <div className="pointer-events-none absolute inset-0 bg-[radial-gradient(ellipse_at_center,transparent_40%,rgba(8,8,11,0.8)_100%)]" />

              <div className="relative flex items-start justify-between gap-3 p-4">
                <div className="pointer-events-auto">
                  <select
                    value={rep}
                    onChange={(e) => set(e.target.value)}
                    className="focus-ring h-7 rounded-md border border-line bg-surface-2/90 px-2 text-[12px] text-ink backdrop-blur-md"
                  >
                    {reps.map((r) => (
                      <option key={r.key} value={r.key} className="bg-surface-2">
                        {r.label}
                      </option>
                    ))}
                  </select>
                  <p className="mt-1.5 max-w-[34ch] text-[10px] leading-relaxed text-ink-faint">
                    {def.short}
                  </p>
                </div>
                <div className="panel pointer-events-none px-2.5 py-2 text-right">
                  <div className="numeral text-[17px] font-medium text-ink">
                    {pct(m.loso_state_accuracy, 1)}
                  </div>
                  <div className="text-[10px] text-ink-faint">cross-subject decoding</div>
                </div>
              </div>

              <div className="relative mt-auto p-4">
                <div className="panel inline-flex gap-4 px-3 py-2">
                  {[
                    { label: "subject leakage", value: pct(m.subject_decodability) },
                    { label: "retrieval", value: pct(m.cross_subject_retrieval) },
                    { label: "separation", value: m.state_silhouette.toFixed(3) },
                  ].map((s) => (
                    <div key={s.label}>
                      <div className="numeral text-[12px] text-ink-secondary">{s.value}</div>
                      <div className="text-[10px] text-ink-faint">{s.label}</div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          );
        })}
      </div>

      {/* Metric table */}
      <div className="border-t border-line bg-surface-0 p-5">
        <SectionLabel
          action={
            <ChartLegend
              items={[
                { label: "TRIBE v2", color: "#3987e5" },
                { label: "ablation / baseline", color: "#43434f" },
              ]}
            />
          }
        >
          Evaluation
        </SectionLabel>
        <p className="mt-1.5 max-w-[90ch] text-[11px] leading-relaxed text-ink-faint">
          Every representation is scored on the same 1,000 windows with the same code. Arrows
          mark which direction is better; the highlighted cell in each row is the winner.
        </p>

        <div className="mt-4 overflow-x-auto">
          <table className="w-full min-w-[720px] border-collapse">
            <thead>
              <tr className="border-b border-line">
                <th className="w-[230px] py-2 pr-4 text-left">
                  <span className="eyebrow">Metric</span>
                </th>
                {reps.map((r) => (
                  <th key={r.key} className="px-3 py-2 text-left">
                    <div className="text-[12px] font-medium text-ink">{r.label}</div>
                    <div className="numeral text-[10px] text-ink-faint">{r.dim}-d</div>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {METRIC_ORDER.map((key) => {
                const higher = metrics.higherIsBetter[key];
                const winner = best(key);
                const values = reps.map((r) => metrics.byRepresentation[r.key][key]);
                const max = Math.max(...values.map(Math.abs));
                return (
                  <tr key={key} className="border-b border-line/60">
                    <td className="py-2.5 pr-4">
                      <div className="flex items-center gap-1.5">
                        {NEUTRAL_METRICS.has(key) ? (
                          <span
                            className="h-2.5 w-2.5 text-center text-[10px] leading-[10px] text-ink-faint"
                            title="Reported, not scored — neither direction is strictly better"
                          >
                            ·
                          </span>
                        ) : higher ? (
                          <ArrowUp className="h-2.5 w-2.5 text-ink-faint" />
                        ) : (
                          <ArrowDown className="h-2.5 w-2.5 text-ink-faint" />
                        )}
                        <span className="text-[12px] text-ink-secondary">
                          {metrics.labels[key]}
                        </span>
                      </div>
                    </td>
                    {reps.map((r) => {
                      const v = metrics.byRepresentation[r.key][key];
                      const isBest = !NEUTRAL_METRICS.has(key) && v === winner;
                      return (
                        <td key={r.key} className="px-3 py-2.5">
                          <div className="flex items-center gap-2">
                            <div className="h-[7px] w-16 shrink-0 overflow-hidden rounded-sm bg-white/[0.05]">
                              <div
                                className="h-full rounded-sm transition-[width] duration-700"
                                style={{
                                  width: `${(Math.abs(v) / (max || 1)) * 100}%`,
                                  background: isBest ? "#3987e5" : "#43434f",
                                }}
                              />
                            </div>
                            <span
                              className={cn(
                                "numeral text-[12px]",
                                isBest ? "text-ink" : "text-ink-muted",
                              )}
                            >
                              {formatMetric(key, v)}
                            </span>
                          </div>
                        </td>
                      );
                    })}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Confusion + calibration */}
      <div className="grid grid-cols-1 gap-px border-t border-line bg-line lg:grid-cols-2">
        <div className="relative bg-surface-0 p-5">
          <SectionLabel>TRIBE v2 — confusion</SectionLabel>
          <p className="mb-4 mt-1.5 text-[11px] leading-relaxed text-ink-faint">
            Row-normalised: each row is the distribution of decoded states given the true one.
            The off-diagonal mass concentrates where the neurophysiology overlaps.
          </p>
          <div className="overflow-x-auto">
            <Heatmap
              rows={metrics.confusion.order}
              cols={metrics.confusion.order}
              values={metrics.confusion.matrix}
              cell={30}
              gap={2}
              color={(v) => ramp(SEQUENTIAL, v)}
              format={(v) => (v >= 0.02 ? v.toFixed(2).slice(1) : "")}
              rowLabel={(r) => data.states.find((s) => s.key === r)?.label ?? r}
              colLabel={(c) => data.states.find((s) => s.key === c)?.label ?? c}
              onHover={(ri, ci, v, e) => {
                const rect = (e.currentTarget as SVGRectElement).ownerSVGElement!.getBoundingClientRect();
                show(e.clientX - rect.left, e.clientY - rect.top, {
                  r: metrics.confusion.order[ri],
                  c: metrics.confusion.order[ci],
                  v,
                });
              }}
            />
          </div>
          <div className="mt-3">
            <ColorKey stops={SEQUENTIAL} min={0} max={1} label="P(decoded | true)" />
          </div>
          {tip && (
            <ChartTooltip x={tip.x} y={tip.y} containerWidth={9999}>
              <TooltipRow
                label="True"
                value={data.states.find((s) => s.key === tip.data.r)?.label}
              />
              <TooltipRow
                label="Decoded"
                value={data.states.find((s) => s.key === tip.data.c)?.label}
              />
              <TooltipRow label="Share" value={pct(tip.data.v, 1)} />
            </ChartTooltip>
          )}
        </div>

        <div className="bg-surface-0 p-5">
          <SectionLabel
            action={
              <span className="numeral text-[11px] text-ink-secondary">
                ECE {metrics.byRepresentation[primary].ece.toFixed(3)}
              </span>
            }
          >
            Calibration
          </SectionLabel>
          <p className="mb-3 mt-1.5 text-[11px] leading-relaxed text-ink-faint">
            Accuracy against confidence, binned. Points on the diagonal mean the posterior can
            be read as a probability — which is what makes the uncertainty in the Timeline and
            Latent Space views worth trusting.
          </p>
          <ReliabilityCurve />

          <div className="mt-4 grid grid-cols-2 gap-4 border-t border-line pt-4">
            {data.representations.slice(0, 4).map((r) => (
              <div key={r.key}>
                <div className="flex items-baseline justify-between gap-2">
                  <span className="truncate text-[11px] text-ink-secondary">{r.label}</span>
                  <span className="numeral text-[11px] text-ink">
                    {metrics.byRepresentation[r.key].ece.toFixed(3)}
                  </span>
                </div>
                <div className="mt-1.5 h-[6px] overflow-hidden rounded-sm bg-white/[0.05]">
                  <div
                    className="h-full rounded-sm"
                    style={{
                      width: `${(metrics.byRepresentation[r.key].ece / 0.35) * 100}%`,
                      background: r.key === primary ? "#3987e5" : "#43434f",
                    }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
