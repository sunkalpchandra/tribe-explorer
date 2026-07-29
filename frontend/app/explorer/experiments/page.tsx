"use client";

import { useMemo, useRef, useState } from "react";
import { Check, Loader2, Upload } from "lucide-react";

import {
  ChartFrame,
  ChartTooltip,
  Legend as ChartLegend,
  TooltipRow,
  useMeasure,
  useTooltip,
} from "@/components/charts/Chart";
import { Button, SectionLabel } from "@/components/ui/primitives";
import { uploadEmbeddings } from "@/lib/api";
import { useExplorer } from "@/lib/store";
import type { ExperimentRun } from "@/lib/types";
import { cn, compact, pct, smoothPath } from "@/lib/utils";

const RUN_COLORS = ["#3987e5", "#d95926", "#199e70", "#8b95f5", "#c98500"];

const TAG_STYLE: Record<string, string> = {
  release: "bg-accent-dim text-accent-soft",
  ablation: "bg-surface-3 text-ink-muted",
  scale: "bg-surface-3 text-ink-muted",
  baseline: "bg-surface-3 text-ink-faint",
};

function TrainingCurves({ runs, selected }: { runs: ExperimentRun[]; selected: string[] }) {
  const [ref, { width }] = useMeasure<HTMLDivElement>();
  const { tip, show, hide } = useTooltip<{ step: number; rows: { run: ExperimentRun; loso: number; color: string }[] }>();
  const height = 300;

  const shown = runs.filter((r) => selected.includes(r.id) && r.curve.length > 0);
  const maxStep = Math.max(...shown.flatMap((r) => r.curve.map((p) => p.step)), 1);

  return (
    <div ref={ref} className="relative w-full">
      <ChartFrame
        width={width}
        height={height}
        xDomain={[0, maxStep]}
        yDomain={[0, 0.9]}
        margins={{ top: 24, right: 20, bottom: 32, left: 44 }}
        yTicks={[0, 0.2, 0.4, 0.6, 0.8]}
        yFormat={(v) => pct(v)}
        xFormat={(v) => compact(v)}
        xLabel="training steps"
        yLabel="cross-subject accuracy"
        onPointer={({ dataX, x: px }) => {
          const rows = shown.map((r, i) => {
            const point = r.curve.reduce((best, p) =>
              Math.abs(p.step - dataX) < Math.abs(best.step - dataX) ? p : best,
            );
            return { run: r, loso: point.loso, color: RUN_COLORS[i % RUN_COLORS.length] };
          });
          if (rows.length) show(px + 44, 40, { step: Math.round(dataX), rows });
        }}
        onLeave={hide}
      >
        {({ x, y }) => (
          <>
            <line
              x1={x(0)}
              x2={x(maxStep)}
              y1={y(1 / 9)}
              y2={y(1 / 9)}
              stroke="rgba(255,255,255,0.16)"
              strokeDasharray="3 3"
            />
            <text className="tick-label" x={x(maxStep)} y={y(1 / 9) - 5} textAnchor="end">
              chance (9-way)
            </text>
            {shown.map((r, i) => {
              const color = RUN_COLORS[i % RUN_COLORS.length];
              const pts = r.curve.map((p) => [x(p.step), y(p.loso)] as [number, number]);
              return (
                <g key={r.id}>
                  <path
                    d={smoothPath(pts, 0.35)}
                    fill="none"
                    stroke={color}
                    strokeWidth={r.status === "shipped" ? 2.25 : 1.75}
                    strokeOpacity={r.status === "shipped" ? 1 : 0.75}
                    strokeLinecap="round"
                  />
                  <circle cx={pts[pts.length - 1][0]} cy={pts[pts.length - 1][1]} r={3} fill={color} />
                </g>
              );
            })}
          </>
        )}
      </ChartFrame>

      {tip && (
        <ChartTooltip x={tip.x} y={tip.y} containerWidth={width}>
          <div className="numeral mb-1 text-ink">{compact(tip.data.step)} steps</div>
          {tip.data.rows
            .slice()
            .sort((a, b) => b.loso - a.loso)
            .map((r) => (
              <TooltipRow
                key={r.run.id}
                label={r.run.name}
                value={pct(r.loso, 1)}
                color={r.color}
              />
            ))}
        </ChartTooltip>
      )}
    </div>
  );
}

function ScalingLaw() {
  const data = useExplorer((s) => s.data)!;
  const [ref, { width }] = useMeasure<HTMLDivElement>();
  const { tip, show, hide } = useTooltip<{ subjects: number; loso: number; ci: number }>();
  const points = data.experiments.scaling.points;
  const height = 240;

  // Log-spaced x so the power law reads as a curve rather than a wall.
  const xs = points.map((p) => Math.log10(p.subjects));
  const domain: [number, number] = [Math.min(...xs) - 0.15, Math.max(...xs) + 0.1];

  return (
    <div ref={ref} className="relative w-full">
      <ChartFrame
        width={width}
        height={height}
        xDomain={domain}
        yDomain={[0.4, 0.9]}
        margins={{ top: 24, right: 18, bottom: 32, left: 44 }}
        xTicks={[1.5, 2, 2.5, 3]}
        yTicks={[0.4, 0.55, 0.7, 0.85]}
        xFormat={(v) => compact(Math.round(Math.pow(10, v)))}
        yFormat={(v) => pct(v)}
        xLabel="pretraining subjects"
        yLabel="cross-subject accuracy"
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
                    const r = (e.currentTarget.ownerSVGElement as SVGSVGElement).getBoundingClientRect();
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
          <TooltipRow label="Subjects" value={tip.data.subjects.toLocaleString()} />
          <TooltipRow label="LOSO" value={pct(tip.data.loso, 1)} color="#3987e5" />
          <TooltipRow label="±95% CI" value={tip.data.ci.toFixed(3)} />
        </ChartTooltip>
      )}
    </div>
  );
}

/** Bring-your-own-embeddings: the same pipeline, on the researcher's matrix. */
function UploadPanel() {
  const tier = useExplorer((s) => s.tier);
  const fileRef = useRef<HTMLInputElement>(null);
  const labelRef = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<Record<string, any> | null>(null);
  const [error, setError] = useState<string | null>(null);

  const run = async () => {
    const file = fileRef.current?.files?.[0];
    if (!file) return;
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      const res = await uploadEmbeddings(file, labelRef.current?.files?.[0] ?? null);
      setResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="bg-surface-0 p-5">
      <SectionLabel
        action={
          <span
            className={cn(
              "rounded px-1.5 py-0.5 text-[10px]",
              tier === "live" ? "bg-accent-dim text-accent-soft" : "bg-surface-3 text-ink-faint",
            )}
          >
            {tier === "live" ? "API connected" : "needs backend"}
          </span>
        }
      >
        Your own embeddings
      </SectionLabel>
      <p className="mt-1.5 max-w-[70ch] text-[11px] leading-relaxed text-ink-faint">
        Upload an <span className="numeral">(n, d)</span> matrix as{" "}
        <span className="numeral">.npy</span>, <span className="numeral">.npz</span> or{" "}
        <span className="numeral">.csv</span>, optionally with a metadata CSV carrying{" "}
        <span className="numeral">state</span> and <span className="numeral">subject</span>{" "}
        columns. The backend runs the same UMAP projection, FAISS index and evaluation code
        used for the demo corpus and returns the scores.
      </p>

      <div className="mt-4 flex flex-wrap items-center gap-3">
        <label className="flex cursor-pointer items-center gap-2 rounded-md border border-line bg-surface-2 px-3 py-2 text-[12px] text-ink-secondary transition-colors hover:border-line-strong hover:text-ink">
          <Upload className="h-3.5 w-3.5" />
          <span>Embeddings</span>
          <input ref={fileRef} type="file" accept=".npy,.npz,.csv,.txt" className="hidden" />
        </label>
        <label className="flex cursor-pointer items-center gap-2 rounded-md border border-line bg-surface-2 px-3 py-2 text-[12px] text-ink-secondary transition-colors hover:border-line-strong hover:text-ink">
          <span>Labels (optional)</span>
          <input ref={labelRef} type="file" accept=".csv" className="hidden" />
        </label>
        <Button size="md" variant="outline" onClick={run} disabled={busy || tier !== "live"}>
          {busy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Check className="h-3.5 w-3.5" />}
          Analyse
        </Button>
      </div>

      {error && (
        <p className="mt-3 text-[11px]" style={{ color: "var(--series-2)" }}>
          {error}
        </p>
      )}

      {result && (
        <div className="mt-4 rounded-md border border-line bg-surface-2/40 p-3">
          <div className="numeral text-[12px] text-ink">
            {(result.meta as any).nSamples} × {(result.meta as any).dim}-d ·{" "}
            {(result.meta as any).projection.toUpperCase()} · {(result.meta as any).retrieval}
          </div>
          {result.metrics && Object.keys(result.metrics).length > 0 && (
            <div className="mt-2 grid grid-cols-2 gap-x-6 gap-y-1 sm:grid-cols-3">
              {Object.entries(result.metrics as Record<string, number>).map(([k, v]) => (
                <div key={k} className="flex items-baseline justify-between gap-3">
                  <span className="truncate text-[11px] text-ink-faint">{k}</span>
                  <span className="numeral text-[11px] text-ink-secondary">
                    {typeof v === "number" ? v.toFixed(3) : String(v)}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default function ExperimentsPage() {
  const data = useExplorer((s) => s.data)!;
  const runs = data.experiments.runs;
  const [selected, setSelected] = useState<string[]>([
    "tribe-v2-base",
    "tribe-v2-no-adv",
    "eeg-transformer-mr",
  ]);
  const [detail, setDetail] = useState<string>(runs[0].id);

  const detailRun = useMemo(() => runs.find((r) => r.id === detail)!, [runs, detail]);
  const base = runs[0];

  const legendItems = runs
    .filter((r) => selected.includes(r.id))
    .map((r, i) => ({ label: r.name, color: RUN_COLORS[i % RUN_COLORS.length] }));

  return (
    <div className="h-full overflow-y-auto">
      <div className="grid grid-cols-1 gap-px bg-line xl:grid-cols-[1.35fr_1fr]">
        <div className="bg-surface-0 p-5">
          <SectionLabel action={<ChartLegend items={legendItems} />}>
            Validation accuracy
          </SectionLabel>
          <p className="mb-3 mt-1.5 text-[11px] leading-relaxed text-ink-faint">
            Leave-one-subject-out accuracy over the nine brain states, evaluated through
            training. Select runs in the table below to overlay them.
          </p>
          <TrainingCurves runs={runs} selected={selected} />
        </div>

        <div className="bg-surface-0 p-5">
          <SectionLabel>Scaling: subjects, not hours</SectionLabel>
          <p className="mb-3 mt-1.5 text-[11px] leading-relaxed text-ink-faint">
            Cross-subject accuracy against the number of subjects in the pretraining corpus,
            with 95% intervals. Cohort diversity buys more than raw recording time — quartering
            the corpus costs{" "}
            <span className="numeral text-ink-secondary">
              {(
                (runs.find((r) => r.id === "tribe-v2-quarter-data")!.final_loso - base.final_loso) *
                -100
              ).toFixed(1)}
            </span>{" "}
            points.
          </p>
          <ScalingLaw />
        </div>
      </div>

      {/* Run ledger */}
      <div className="border-t border-line bg-surface-0 p-5">
        <SectionLabel>Run ledger</SectionLabel>
        <div className="mt-3 overflow-x-auto">
          <table className="w-full min-w-[900px] border-collapse">
            <thead>
              <tr className="border-b border-line">
                {["", "Run", "Objective", "Params", "GPU-h", "Subjects", "LOSO", "Δ base"].map(
                  (h) => (
                    <th key={h} className="py-2 pr-4 text-left">
                      <span className="eyebrow">{h}</span>
                    </th>
                  ),
                )}
              </tr>
            </thead>
            <tbody>
              {runs.map((r) => {
                const on = selected.includes(r.id);
                return (
                  <tr
                    key={r.id}
                    onClick={() => setDetail(r.id)}
                    className={cn(
                      "cursor-pointer border-b border-line/60 transition-colors",
                      detail === r.id ? "bg-surface-2/60" : "hover:bg-surface-2/30",
                    )}
                  >
                    <td className="py-2.5 pr-3">
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          setSelected((s) =>
                            s.includes(r.id) ? s.filter((x) => x !== r.id) : [...s, r.id],
                          );
                        }}
                        className={cn(
                          "flex h-3.5 w-3.5 items-center justify-center rounded-[3px] border transition-colors",
                          on ? "border-accent bg-accent/70" : "border-line-strong",
                        )}
                        aria-label={`Toggle ${r.name} on the chart`}
                      >
                        {on && <Check className="h-2.5 w-2.5 text-surface-0" />}
                      </button>
                    </td>
                    <td className="py-2.5 pr-4">
                      <div className="flex items-center gap-2">
                        <span className="text-[12px] text-ink">{r.name}</span>
                        <span
                          className={cn(
                            "rounded px-1.5 py-0.5 text-[9px] uppercase tracking-wider",
                            TAG_STYLE[r.tag] ?? "bg-surface-3 text-ink-faint",
                          )}
                        >
                          {r.tag}
                        </span>
                      </div>
                    </td>
                    <td className="max-w-[280px] py-2.5 pr-4">
                      <span className="block truncate text-[11px] text-ink-muted">
                        {r.objective}
                      </span>
                    </td>
                    <td className="numeral py-2.5 pr-4 text-[11px] text-ink-secondary">
                      {r.params_m}M
                    </td>
                    <td className="numeral py-2.5 pr-4 text-[11px] text-ink-secondary">
                      {r.gpu_hours ? compact(r.gpu_hours) : "—"}
                    </td>
                    <td className="numeral py-2.5 pr-4 text-[11px] text-ink-secondary">
                      {r.subjects_train ? compact(r.subjects_train) : "—"}
                    </td>
                    <td className="numeral py-2.5 pr-4 text-[12px] text-ink">
                      {pct(r.final_loso, 1)}
                    </td>
                    <td className="numeral py-2.5 pr-4 text-[11px]">
                      {r.delta_vs_base === 0 ? (
                        <span className="text-ink-faint">—</span>
                      ) : (
                        <span style={{ color: r.delta_vs_base > 0 ? "#199e70" : "#d95926" }}>
                          {r.delta_vs_base > 0 ? "+" : ""}
                          {(r.delta_vs_base * 100).toFixed(1)}
                        </span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        <div className="mt-4 rounded-md border border-line bg-surface-2/40 p-4">
          <div className="flex items-baseline justify-between gap-4">
            <span className="text-[13px] font-medium text-ink">{detailRun.name}</span>
            <span className="numeral text-[11px] text-ink-faint">{detailRun.id}</span>
          </div>
          <p className="mt-2 text-[12px] leading-relaxed text-ink-muted">{detailRun.note}</p>
          <div className="mt-3 grid grid-cols-2 gap-x-8 gap-y-2 sm:grid-cols-4">
            {[
              { label: "layers × width", value: `${detailRun.layers} × ${detailRun.width}` },
              { label: "pretraining hours", value: compact(detailRun.hours_data) },
              { label: "steps", value: compact(detailRun.steps) },
              { label: "objective terms", value: detailRun.objective.split("+").length },
            ].map((s) => (
              <div key={s.label}>
                <div className="eyebrow">{s.label}</div>
                <div className="numeral mt-0.5 text-[13px] text-ink-secondary">{s.value}</div>
              </div>
            ))}
          </div>
        </div>
      </div>

      <div className="border-t border-line">
        <UploadPanel />
      </div>
    </div>
  );
}
