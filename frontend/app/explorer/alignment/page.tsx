"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { Pause, Play } from "lucide-react";

import { ChartTooltip, ColorKey, Heatmap, TooltipRow, useMeasure, useTooltip } from "@/components/charts/Chart";
import { Button, SectionLabel, Stat } from "@/components/ui/primitives";
import { SEQUENTIAL, ramp, subjectColor, withAlpha } from "@/lib/colors";
import { preRepresentation, primaryRepresentation, useExplorer } from "@/lib/store";
import type { Sample } from "@/lib/types";
import { cn, lerp, pct } from "@/lib/utils";

/**
 * Canvas scatter that morphs between the pre-alignment and aligned projections.
 * Canvas rather than SVG because the morph animates a thousand marks per frame,
 * and the point of the view is the motion.
 */
function MorphScatter({
  samples,
  t,
  highlight,
  onHover,
}: {
  samples: Sample[];
  t: number;
  highlight: string | null;
  onHover: (s: Sample | null, x: number, y: number) => void;
}) {
  const [ref, { width, height }] = useMeasure<HTMLDivElement>();
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const data = useExplorer((s) => s.data)!;
  const positions = useRef<{ x: number; y: number; s: Sample }[]>([]);

  const bounds = useMemo(() => {
    const xs = samples.flatMap((s) => [s.xy[0], s.xyPre[0]]);
    const ys = samples.flatMap((s) => [s.xy[1], s.xyPre[1]]);
    return {
      x0: Math.min(...xs),
      x1: Math.max(...xs),
      y0: Math.min(...ys),
      y1: Math.max(...ys),
    };
  }, [samples]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || width === 0 || height === 0) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const pad = 24;
    const sx = (v: number) =>
      pad + ((v - bounds.x0) / (bounds.x1 - bounds.x0 || 1)) * (width - pad * 2);
    const sy = (v: number) =>
      height - pad - ((v - bounds.y0) / (bounds.y1 - bounds.y0 || 1)) * (height - pad * 2);

    const cache: { x: number; y: number; s: Sample }[] = [];

    for (const s of samples) {
      const x = sx(lerp(s.xyPre[0], s.xy[0], t));
      const y = sy(lerp(s.xyPre[1], s.xy[1], t));
      cache.push({ x, y, s });

      const idx = data.subjects.indexOf(s.subject);
      const dimmed = highlight !== null && s.subject !== highlight;
      const color = subjectColor(idx, data.subjects.length);

      ctx.beginPath();
      ctx.arc(x, y, dimmed ? 1.4 : 2.6, 0, Math.PI * 2);
      ctx.fillStyle = withAlpha(color, dimmed ? 0.18 : 0.85);
      ctx.fill();

      if (!dimmed && highlight !== null) {
        ctx.beginPath();
        ctx.arc(x, y, 5.5, 0, Math.PI * 2);
        ctx.fillStyle = withAlpha(color, 0.12);
        ctx.fill();
      }
    }
    positions.current = cache;
  }, [samples, t, width, height, bounds, highlight, data.subjects]);

  return (
    <div ref={ref} className="relative h-full w-full">
      <canvas
        ref={canvasRef}
        style={{ width, height }}
        className="absolute inset-0"
        onMouseMove={(e) => {
          const r = e.currentTarget.getBoundingClientRect();
          const mx = e.clientX - r.left;
          const my = e.clientY - r.top;
          let best: { d: number; p: (typeof positions.current)[number] } | null = null;
          for (const p of positions.current) {
            const d = (p.x - mx) ** 2 + (p.y - my) ** 2;
            if (!best || d < best.d) best = { d, p };
          }
          if (best && best.d < 90) onHover(best.p.s, best.p.x, best.p.y);
          else onHover(null, 0, 0);
        }}
        onMouseLeave={() => onHover(null, 0, 0)}
      />
    </div>
  );
}

export default function AlignmentPage() {
  const data = useExplorer((s) => s.data)!;
  const select = useExplorer((s) => s.select);
  const [t, setT] = useState(1);
  const [playing, setPlaying] = useState(false);
  const [highlight, setHighlight] = useState<string | null>(null);
  const { tip, show, hide } = useTooltip<Sample>();
  const raf = useRef<number>();
  const dir = useRef(-1);

  useEffect(() => {
    if (!playing) return;
    let last = performance.now();
    const tick = (now: number) => {
      const dt = (now - last) / 1000;
      last = now;
      setT((v) => {
        let next = v + dir.current * dt * 0.55;
        if (next <= 0) {
          next = 0;
          dir.current = 1;
        } else if (next >= 1) {
          next = 1;
          dir.current = -1;
        }
        return next;
      });
      raf.current = requestAnimationFrame(tick);
    };
    raf.current = requestAnimationFrame(tick);
    return () => {
      if (raf.current) cancelAnimationFrame(raf.current);
    };
  }, [playing]);

  const aligned = data.metrics.byRepresentation[primaryRepresentation(data)];
  const pre = data.metrics.byRepresentation[preRepresentation(data)];

  const offDiag = (m: number[][]) => {
    let sum = 0;
    let n = 0;
    for (let i = 0; i < m.length; i++)
      for (let j = 0; j < m.length; j++)
        if (i !== j) {
          sum += m[i][j];
          n++;
        }
    return sum / Math.max(1, n);
  };
  const simAligned = offDiag(data.alignment.aligned);
  const simPre = offDiag(data.alignment.pre);

  const DELTAS = [
    {
      key: "subject_decodability",
      label: "Subject leakage",
      hint: "linear probe accuracy predicting who the subject is · lower is better",
      pre: pre.subject_decodability,
      post: aligned.subject_decodability,
      lowerBetter: true,
      format: pct,
    },
    {
      key: "cross_subject_retrieval",
      label: "Cross-subject retrieval",
      hint: "neighbours sharing the query's brain state, query subject excluded",
      pre: pre.cross_subject_retrieval,
      post: aligned.cross_subject_retrieval,
      lowerBetter: false,
      format: pct,
    },
    {
      key: "loso_state_accuracy",
      label: "Cross-subject decoding",
      hint: `leave-one-subject-out probe over ${data.states.length} brain states`,
      pre: pre.loso_state_accuracy,
      post: aligned.loso_state_accuracy,
      lowerBetter: false,
      format: pct,
    },
    {
      key: "subject_centroid",
      label: "Subject centroid similarity",
      hint: "mean cosine between per-subject centroids · higher means subjects overlap",
      pre: simPre,
      post: simAligned,
      lowerBetter: false,
      format: (v: number) => v.toFixed(3),
    },
  ];

  return (
    <div className="h-full overflow-y-auto">
      {/* Morph */}
      <div className="grid grid-cols-1 gap-px bg-line xl:grid-cols-[1.5fr_1fr]">
        <div className="relative flex min-h-[440px] flex-col bg-surface-0 p-4">
          <div className="flex items-start justify-between gap-4">
            <div>
              <SectionLabel>Before / after alignment</SectionLabel>
              <p className="mt-1.5 max-w-[62ch] text-[11px] leading-relaxed text-ink-faint">
                The same 1,000 windows in two representations: the encoder stem before the
                subject-adversarial block, and the TRIBE v2 output after it. Both are 2-d UMAP
                projections, Procrustes-aligned so the transition shows structure collapsing
                rather than an arbitrary rotation.
              </p>
            </div>
            <Button
              variant="default"
              onClick={() => setPlaying((p) => !p)}
              className="shrink-0"
            >
              {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
              {playing ? "Pause" : "Animate"}
            </Button>
          </div>

          <div className="relative min-h-0 flex-1">
            <MorphScatter
              samples={data.samples}
              t={t}
              highlight={highlight}
              onHover={(s, x, y) => (s ? show(x, y, s) : hide())}
            />
            {tip && (
              <ChartTooltip x={tip.x} y={tip.y} containerWidth={9999}>
                <div className="numeral mb-1 text-ink">{tip.data.id}</div>
                <TooltipRow label="Subject" value={tip.data.subject} />
                <TooltipRow
                  label="State"
                  value={data.states.find((s) => s.key === tip.data.state)?.label}
                />
              </ChartTooltip>
            )}
          </div>

          <div className="mt-3 flex items-center gap-4">
            <span
              className={cn(
                "text-[11px] transition-colors",
                t < 0.5 ? "text-ink" : "text-ink-faint",
              )}
            >
              Pre-alignment
            </span>
            <input
              type="range"
              aria-label="Alignment interpolation"
              min={0}
              max={1}
              step={0.001}
              value={t}
              onChange={(e) => {
                setT(Number(e.target.value));
                setPlaying(false);
              }}
              className="h-1 flex-1 cursor-pointer appearance-none rounded-full outline-none
                         [&::-webkit-slider-thumb]:h-3 [&::-webkit-slider-thumb]:w-3
                         [&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:rounded-full
                         [&::-webkit-slider-thumb]:bg-ink"
              style={{
                background: `linear-gradient(90deg, rgba(255,255,255,0.42) ${t * 100}%, rgba(255,255,255,0.09) ${
                  t * 100
                }%)`,
              }}
            />
            <span
              className={cn(
                "text-[11px] transition-colors",
                t >= 0.5 ? "text-ink" : "text-ink-faint",
              )}
            >
              TRIBE v2
            </span>
          </div>

          <div className="mt-3 flex flex-wrap items-center gap-1">
            <span className="mr-1 text-[10px] text-ink-faint">Isolate subject:</span>
            {data.subjects.map((s, i) => (
              <button
                key={s}
                onMouseEnter={() => setHighlight(s)}
                onMouseLeave={() => setHighlight(null)}
                onClick={() => setHighlight((h) => (h === s ? null : s))}
                className={cn(
                  "numeral rounded border px-1 py-0.5 text-[10px] transition-colors",
                  highlight === s
                    ? "border-white/40 text-ink"
                    : "border-line text-ink-faint hover:text-ink-secondary",
                )}
                style={{ borderColor: highlight === s ? subjectColor(i, data.subjects.length) : undefined }}
              >
                {s.replace("S", "")}
              </button>
            ))}
          </div>
        </div>

        {/* Deltas */}
        <div className="bg-surface-0 p-4">
          <SectionLabel>What alignment buys</SectionLabel>
          <p className="mt-1.5 text-[11px] leading-relaxed text-ink-faint">
            Every number is computed from the two representations of the same corpus.
          </p>

          <div className="mt-4 space-y-4">
            {DELTAS.map((d) => {
              const improved = d.lowerBetter ? d.post < d.pre : d.post > d.pre;
              const delta = d.post - d.pre;
              const max = Math.max(d.pre, d.post, 0.001);
              return (
                <div key={d.key}>
                  <div className="flex items-baseline justify-between gap-3">
                    <span className="text-[12px] text-ink-secondary">{d.label}</span>
                    <span
                      className="numeral text-[12px]"
                      style={{ color: improved ? "var(--series-3)" : "var(--series-2)" }}
                    >
                      {delta > 0 ? "+" : ""}
                      {d.format(delta)}
                    </span>
                  </div>
                  <div className="mt-2 space-y-1">
                    {[
                      { label: "pre", value: d.pre, color: "#43434f" },
                      { label: "TRIBE v2", value: d.post, color: improved ? "#199e70" : "#d95926" },
                    ].map((row) => (
                      <div key={row.label} className="flex items-center gap-2">
                        <span className="w-[52px] shrink-0 text-[10px] text-ink-faint">
                          {row.label}
                        </span>
                        <div className="h-[7px] flex-1 overflow-hidden rounded-sm bg-white/[0.05]">
                          <div
                            className="h-full rounded-sm transition-[width] duration-700"
                            style={{
                              width: `${(row.value / max) * 100}%`,
                              background: row.color,
                            }}
                          />
                        </div>
                        <span className="numeral w-11 shrink-0 text-right text-[10px] text-ink-secondary">
                          {d.format(row.value)}
                        </span>
                      </div>
                    ))}
                  </div>
                  <p className="mt-1.5 text-[10px] leading-relaxed text-ink-faint">{d.hint}</p>
                </div>
              );
            })}
          </div>

          <div className="mt-5 rounded-md border border-line bg-surface-2/40 p-3">
            <p className="text-[12px] leading-relaxed text-ink-muted">
              Before alignment a linear probe recovers subject identity with{" "}
              <span className="numeral text-ink">{pct(pre.subject_decodability)}</span> accuracy —
              essentially perfect against a{" "}
              <span className="numeral">{pct(1 / data.subjects.length)}</span> chance rate. After
              the adversarial head that falls to{" "}
              <span className="numeral text-ink">{pct(aligned.subject_decodability)}</span>, while
              cross-subject retrieval rises from{" "}
              <span className="numeral">{pct(pre.cross_subject_retrieval)}</span> to{" "}
              <span className="numeral text-ink">{pct(aligned.cross_subject_retrieval)}</span>.
              TRIBE reduces subject variability without discarding the state structure.
            </p>
          </div>
        </div>
      </div>

      {/* Similarity matrices */}
      <div className="grid grid-cols-1 gap-px border-t border-line bg-line lg:grid-cols-2">
        {[
          { title: "Pre-alignment", matrix: data.alignment.pre, mean: simPre },
          { title: "TRIBE v2", matrix: data.alignment.aligned, mean: simAligned },
        ].map((panel) => (
          <div key={panel.title} className="bg-surface-0 p-4">
            <SectionLabel
              action={
                <span className="numeral text-[11px] text-ink-secondary">
                  mean off-diagonal {panel.mean.toFixed(3)}
                </span>
              }
            >
              {panel.title} — subject centroid similarity
            </SectionLabel>
            <p className="mb-3 mt-1.5 text-[11px] leading-relaxed text-ink-faint">
              Cosine similarity between each pair of per-subject centroids. A dark matrix means
              every subject occupies their own pocket of latent space; a bright one means they
              share it.
            </p>
            <div className="overflow-x-auto">
              <Heatmap
                rows={data.alignment.subjects}
                cols={data.alignment.subjects}
                values={panel.matrix}
                cell={14}
                gap={2}
                color={(v) => ramp(SEQUENTIAL, (v + 0.2) / 1.2)}
                rowLabel={(r) => r.replace("S", "")}
                colLabel={(c) => c.replace("S", "")}
              />
            </div>
            <div className="mt-3">
              <ColorKey stops={SEQUENTIAL} min={-0.2} max={1} label="cosine similarity" />
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
