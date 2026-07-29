"use client";

import { useMemo, useState } from "react";

import {
  ChartFrame,
  ChartTooltip,
  TooltipRow,
  useMeasure,
  useTooltip,
} from "@/components/charts/Chart";
import { SectionLabel } from "@/components/ui/primitives";
import { useExplorer } from "@/lib/store";
import type { SweepRun } from "@/lib/types";
import { cn, pct, smoothPath } from "@/lib/utils";

/**
 * The real-data counterpart of the training ledger.
 *
 * Nothing was trained here, so there are no losses, no GPU hours and no steps —
 * inventing them would put fiction in the one view a reader is most likely to
 * take at face value. What there is instead is a set of pipelines that were
 * genuinely constructed and scored while the artifact was generated, on the
 * same windows and the same leave-one-subject-out folds, plus a scaling curve
 * measured by actually shrinking the training cohort.
 */

const TAG_STYLE: Record<string, string> = {
  primary: "bg-accent-dim text-accent-soft",
  classical: "bg-surface-3 text-ink-muted",
  weak: "bg-surface-3 text-ink-faint",
};

function chanceLevel(nStates: number): number {
  return nStates > 0 ? 1 / nStates : 0;
}

/** Horizontal bars: accuracy per configuration, against chance and the primary. */
function SweepBars({
  runs,
  chance,
  selected,
  onSelect,
}: {
  runs: SweepRun[];
  chance: number;
  selected: string;
  onSelect: (id: string) => void;
}) {
  const max = Math.max(...runs.map((r) => r.loso + r.losoStd), chance) * 1.08;

  return (
    <div className="space-y-1">
      {runs.map((r) => {
        const w = (r.loso / max) * 100;
        const lo = (Math.max(0, r.loso - r.losoStd) / max) * 100;
        const hi = (Math.min(max, r.loso + r.losoStd) / max) * 100;
        const isPrimary = r.status === "shipped";
        return (
          <button
            key={r.id}
            onClick={() => onSelect(r.id)}
            className={cn(
              "focus-ring flex w-full items-center gap-3 rounded-md px-2 py-1.5 text-left transition-colors",
              selected === r.id ? "bg-surface-2/70" : "hover:bg-surface-2/40",
            )}
          >
            <span
              className={cn(
                "w-[184px] shrink-0 truncate text-[11px]",
                isPrimary ? "text-ink" : "text-ink-secondary",
              )}
            >
              {r.name}
            </span>
            <div className="relative h-[10px] flex-1 rounded-sm bg-white/[0.05]">
              {/* Chance level: every bar has to be read against it. */}
              <span
                className="absolute top-[-3px] h-[16px] w-px bg-white/25"
                style={{ left: `${(chance / max) * 100}%` }}
              />
              <span
                className="absolute top-0 h-full rounded-sm"
                style={{ width: `${w}%`, background: isPrimary ? "#3987e5" : "#43434f" }}
              />
              {/* ± spread across leave-one-subject-out folds. */}
              <span
                className="absolute top-1/2 h-px -translate-y-1/2 bg-white/35"
                style={{ left: `${lo}%`, width: `${Math.max(0, hi - lo)}%` }}
              />
            </div>
            <span className="numeral w-11 shrink-0 text-right text-[11px] text-ink">
              {pct(r.loso, 1)}
            </span>
            <span className="numeral w-12 shrink-0 text-right text-[11px]">
              {r.deltaVsPrimary === 0 ? (
                <span className="text-ink-faint">—</span>
              ) : (
                <span style={{ color: r.deltaVsPrimary > 0 ? "#199e70" : "#d95926" }}>
                  {r.deltaVsPrimary > 0 ? "+" : ""}
                  {(r.deltaVsPrimary * 100).toFixed(1)}
                </span>
              )}
            </span>
          </button>
        );
      })}
    </div>
  );
}

/** Measured, not fitted: accuracy against the number of training subjects. */
function ScalingCurve({ chance }: { chance: number }) {
  const data = useExplorer((s) => s.data)!;
  const [ref, { width }] = useMeasure<HTMLDivElement>();
  const { tip, show, hide } = useTooltip<{ subjects: number; loso: number; ci: number }>();
  const points = data.sweep!.scaling.points;

  if (points.length < 2) {
    return (
      <p className="text-[11px] leading-relaxed text-ink-faint">
        Too few subjects in this corpus to measure a scaling curve. Rebuild with more:{" "}
        <span className="numeral">--subjects 40</span>.
      </p>
    );
  }

  const xs = points.map((p) => Math.log10(p.subjects));
  const domain: [number, number] = [Math.min(...xs) - 0.08, Math.max(...xs) + 0.08];
  // The y range is derived, not fixed: real accuracies live wherever they live,
  // and a hardcoded window would either clip them or flatten them to a line.
  const lo = Math.min(...points.map((p) => p.loso - p.ci), chance);
  const hi = Math.max(...points.map((p) => p.loso + p.ci));
  const pad = Math.max(0.02, (hi - lo) * 0.15);
  const yDomain: [number, number] = [Math.max(0, lo - pad), Math.min(1, hi + pad)];

  return (
    <div ref={ref} className="relative w-full">
      <ChartFrame
        width={width}
        height={240}
        xDomain={domain}
        yDomain={yDomain}
        margins={{ top: 24, right: 18, bottom: 32, left: 46 }}
        xTicks={xs}
        yFormat={(v) => pct(v)}
        xFormat={(v) => String(Math.round(Math.pow(10, v)))}
        xLabel="training subjects"
        yLabel="held-out accuracy"
        grid="y"
      >
        {({ x, y }) => {
          const pts = points.map((p) => [x(Math.log10(p.subjects)), y(p.loso)] as [number, number]);
          const upper = points.map(
            (p) => [x(Math.log10(p.subjects)), y(p.loso + p.ci)] as [number, number],
          );
          const lower = points
            .map((p) => [x(Math.log10(p.subjects)), y(p.loso - p.ci)] as [number, number])
            .reverse();
          return (
            <>
              <line
                x1={x(domain[0])}
                x2={x(domain[1])}
                y1={y(chance)}
                y2={y(chance)}
                stroke="rgba(255,255,255,0.18)"
                strokeDasharray="3 3"
              />
              <text className="tick-label" x={x(domain[1])} y={y(chance) - 5} textAnchor="end">
                chance
              </text>
              <path
                d={`${smoothPath(upper, 0.35)} L${lower[0][0]},${lower[0][1]} ${smoothPath(
                  lower,
                  0.35,
                ).slice(1)} Z`}
                fill="#3987e5"
                fillOpacity={0.13}
              />
              <path d={smoothPath(pts, 0.35)} fill="none" stroke="#3987e5" strokeWidth={2} />
              {points.map((p, i) => (
                <circle
                  key={p.subjects}
                  cx={pts[i][0]}
                  cy={pts[i][1]}
                  r={4}
                  fill="#3987e5"
                  stroke="#08080b"
                  strokeWidth={1.5}
                  onMouseMove={(e) => {
                    const r = (
                      e.currentTarget.ownerSVGElement as SVGSVGElement
                    ).getBoundingClientRect();
                    show(e.clientX - r.left, e.clientY - r.top, p);
                  }}
                  onMouseLeave={hide}
                  style={{ cursor: "crosshair" }}
                />
              ))}
            </>
          );
        }}
      </ChartFrame>
      {tip && (
        <ChartTooltip x={tip.x} y={tip.y} containerWidth={width}>
          <TooltipRow label="Training subjects" value={String(tip.data.subjects)} />
          <TooltipRow label="Held-out accuracy" value={pct(tip.data.loso, 1)} color="#3987e5" />
          <TooltipRow label="±95% CI" value={tip.data.ci.toFixed(3)} />
        </ChartTooltip>
      )}
    </div>
  );
}

export default function SweepView() {
  const data = useExplorer((s) => s.data)!;
  const sweep = data.sweep!;
  const runs = sweep.runs;
  const [detail, setDetail] = useState(runs[0]?.id ?? "");

  const detailRun = useMemo(
    () => runs.find((r) => r.id === detail) ?? runs[0],
    [runs, detail],
  );
  const chance = chanceLevel(data.states.length);
  const totalSeconds = runs.reduce((a, r) => a + r.seconds, 0);
  const dataset = data.meta.dataset;

  return (
    <>
      <div className="border-b border-line bg-surface-1/40 px-5 py-3">
        <p className="text-[11px] leading-relaxed text-ink-muted">
          <span className="text-ink">Nothing was trained here.</span> This corpus is real EEG
          encoded by a fixed signal-processing pipeline, so there is no loss curve and no
          checkpoint ledger. Every row below is a pipeline that was built and scored while this
          artifact was generated — {runs.length} configurations,{" "}
          <span className="numeral">{totalSeconds.toFixed(1)}s</span> of compute, the same
          windows and the same leave-one-subject-out folds throughout.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-px bg-line xl:grid-cols-[1.35fr_1fr]">
        <div className="bg-surface-0 p-5">
          <SectionLabel
            action={
              <span className="numeral text-[11px] text-ink-faint">
                chance {pct(chance, 1)} · {data.states.length} states
              </span>
            }
          >
            Pipeline ablations
          </SectionLabel>
          <p className="mb-3 mt-1.5 text-[11px] leading-relaxed text-ink-faint">
            Cross-subject accuracy per configuration, with the spread across folds. The vertical
            rule is chance; Δ is against the primary pipeline. Click a row for detail.
          </p>
          <SweepBars runs={runs} chance={chance} selected={detailRun?.id ?? ""} onSelect={setDetail} />
        </div>

        <div className="bg-surface-0 p-5">
          <SectionLabel>Scaling: how many subjects is enough</SectionLabel>
          <p className="mb-3 mt-1.5 text-[11px] leading-relaxed text-ink-faint">
            Accuracy on subjects the probe never saw, against how many it was trained on. Each
            point is several random cohorts of that size; the band is a 95% interval over those
            draws, so it narrows at the right-hand end partly because there are fewer distinct
            cohorts left to draw.
          </p>
          <ScalingCurve chance={chance} />
        </div>
      </div>

      {/* Configuration detail */}
      <div className="border-t border-line bg-surface-0 p-5">
        <SectionLabel>Configuration ledger</SectionLabel>
        <div className="mt-3 overflow-x-auto">
          <table className="w-full min-w-[760px] border-collapse">
            <thead>
              <tr className="border-b border-line">
                {["Configuration", "Kind", "Dim", "LOSO", "± fold", "Δ primary", "Build"].map(
                  (h) => (
                    <th key={h} className="py-2 pr-4 text-left">
                      <span className="eyebrow">{h}</span>
                    </th>
                  ),
                )}
              </tr>
            </thead>
            <tbody>
              {runs.map((r) => (
                <tr
                  key={r.id}
                  onClick={() => setDetail(r.id)}
                  className={cn(
                    "cursor-pointer border-b border-line/60 transition-colors",
                    detailRun?.id === r.id ? "bg-surface-2/60" : "hover:bg-surface-2/30",
                  )}
                >
                  <td className="py-2.5 pr-4">
                    <div className="flex items-center gap-2">
                      <span className="text-[12px] text-ink">{r.name}</span>
                      <span
                        className={cn(
                          "rounded px-1.5 py-0.5 text-[9px] uppercase tracking-wider",
                          TAG_STYLE[r.tag] ?? "bg-surface-3 text-ink-muted",
                        )}
                      >
                        {r.tag}
                      </span>
                    </div>
                  </td>
                  <td className="py-2.5 pr-4 text-[11px] text-ink-muted">{r.status}</td>
                  <td className="numeral py-2.5 pr-4 text-[11px] text-ink-secondary">{r.dim}</td>
                  <td className="numeral py-2.5 pr-4 text-[12px] text-ink">{pct(r.loso, 1)}</td>
                  <td className="numeral py-2.5 pr-4 text-[11px] text-ink-secondary">
                    ±{(r.losoStd * 100).toFixed(1)}
                  </td>
                  <td className="numeral py-2.5 pr-4 text-[11px]">
                    {r.deltaVsPrimary === 0 ? (
                      <span className="text-ink-faint">—</span>
                    ) : (
                      <span style={{ color: r.deltaVsPrimary > 0 ? "#199e70" : "#d95926" }}>
                        {r.deltaVsPrimary > 0 ? "+" : ""}
                        {(r.deltaVsPrimary * 100).toFixed(1)}
                      </span>
                    )}
                  </td>
                  <td className="numeral py-2.5 pr-4 text-[11px] text-ink-faint">
                    {r.seconds.toFixed(1)}s
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {detailRun && (
          <div className="mt-4 rounded-md border border-line bg-surface-2/40 p-4">
            <div className="flex items-baseline justify-between gap-4">
              <span className="text-[13px] font-medium text-ink">{detailRun.name}</span>
              <span className="numeral text-[11px] text-ink-faint">{detailRun.id}</span>
            </div>
            <p className="mt-2 text-[12px] leading-relaxed text-ink-muted">{detailRun.note}</p>
            <div className="mt-3 grid grid-cols-2 gap-x-8 gap-y-2 sm:grid-cols-4">
              {[
                { label: "feature dimension", value: String(detailRun.dim) },
                { label: "cross-subject", value: pct(detailRun.loso, 1) },
                { label: "fold spread", value: `±${(detailRun.losoStd * 100).toFixed(1)}` },
                { label: "build time", value: `${detailRun.seconds.toFixed(1)}s` },
              ].map((s) => (
                <div key={s.label}>
                  <div className="eyebrow">{s.label}</div>
                  <div className="numeral mt-0.5 text-[13px] text-ink-secondary">{s.value}</div>
                </div>
              ))}
            </div>
          </div>
        )}

        <p className="mt-3 max-w-[80ch] text-[11px] leading-relaxed text-ink-faint">{sweep.note}</p>

        {dataset && (
          <p className="mt-2 max-w-[80ch] text-[11px] leading-relaxed text-ink-faint">
            Corpus: {dataset.name} · {dataset.citation} ·{" "}
            <a
              href={dataset.url}
              target="_blank"
              rel="noreferrer"
              className="text-accent-soft underline decoration-line underline-offset-2"
            >
              source
            </a>
            . {dataset.notes}
          </p>
        )}
      </div>
    </>
  );
}
