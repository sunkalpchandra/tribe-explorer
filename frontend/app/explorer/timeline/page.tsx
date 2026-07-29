"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { Pause, Play, SkipBack } from "lucide-react";

import {
  ChartFrame,
  ChartTooltip,
  Legend as ChartLegend,
  TooltipRow,
  useMeasure,
  useTooltip,
} from "@/components/charts/Chart";
import { Button, SectionLabel } from "@/components/ui/primitives";
import { SEQUENTIAL, TASK_COLORS, ramp, stateColor, withAlpha } from "@/lib/colors";
import { useExplorer } from "@/lib/store";
import type { Sample } from "@/lib/types";
import { cn, smoothPath } from "@/lib/utils";

const PLAYBACK_WINDOWS_PER_SEC = 5;

/** Latent trajectory: the session's path through the 2-d projection. */
function Trajectory({
  samples,
  playhead,
  onScrub,
}: {
  samples: Sample[];
  playhead: number;
  onScrub: (index: number) => void;
}) {
  const [ref, { width, height }] = useMeasure<HTMLDivElement>();
  const data = useExplorer((s) => s.data)!;
  const selectedId = useExplorer((s) => s.selectedId);
  const select = useExplorer((s) => s.select);
  const { tip, show, hide } = useTooltip<Sample>();

  const bounds = useMemo(() => {
    const xs = samples.map((s) => s.xy[0]);
    const ys = samples.map((s) => s.xy[1]);
    const pad = 6;
    return {
      x: [Math.min(...xs) - pad, Math.max(...xs) + pad] as [number, number],
      y: [Math.min(...ys) - pad, Math.max(...ys) + pad] as [number, number],
    };
  }, [samples]);

  return (
    <div ref={ref} className="relative h-full w-full">
      <ChartFrame
        width={width}
        height={height}
        xDomain={bounds.x}
        yDomain={bounds.y}
        margins={{ top: 14, right: 14, bottom: 18, left: 14 }}
        xTicks={[]}
        yTicks={[]}
        grid="none"
      >
        {({ x, y }) => {
          const pts = samples.map((s) => [x(s.xy[0]), y(s.xy[1])] as [number, number]);
          return (
            <>
              {/* The path itself, drawn in segments so time can be a gradient. */}
              {pts.slice(0, -1).map((p, i) => {
                const seg = smoothPath([pts[Math.max(0, i - 1)], p, pts[i + 1]], 0.5);
                const past = i <= playhead;
                return (
                  <path
                    key={i}
                    d={seg}
                    fill="none"
                    stroke={ramp(SEQUENTIAL, i / Math.max(1, samples.length - 1))}
                    strokeWidth={past ? 2 : 1.25}
                    strokeOpacity={past ? 0.85 : 0.22}
                    strokeLinecap="round"
                  />
                );
              })}

              {samples.map((s, i) => {
                const isPlayhead = i === playhead;
                const isSelected = s.id === selectedId;
                return (
                  <g key={s.id}>
                    {(isPlayhead || isSelected) && (
                      <circle
                        cx={pts[i][0]}
                        cy={pts[i][1]}
                        r={11}
                        fill="none"
                        stroke={TASK_COLORS[s.task]}
                        strokeOpacity={0.45}
                      />
                    )}
                    <circle
                      cx={pts[i][0]}
                      cy={pts[i][1]}
                      r={isPlayhead ? 5 : 3 + s.conf * 1.6}
                      fill={stateColor(
                        s.state,
                        s.task,
                        Math.max(
                          0,
                          data.tasks.find((t) => t.key === s.task)?.states.indexOf(s.state) ?? 0,
                        ),
                      )}
                      fillOpacity={i <= playhead ? 0.95 : 0.4}
                      stroke="#08080b"
                      strokeWidth={1.5}
                      style={{ cursor: "pointer" }}
                      onMouseMove={(e) => {
                        const r = (e.currentTarget.ownerSVGElement as SVGSVGElement).getBoundingClientRect();
                        show(e.clientX - r.left, e.clientY - r.top, s);
                      }}
                      onMouseLeave={hide}
                      onClick={() => {
                        onScrub(i);
                        select(s.id, { focus: false });
                      }}
                    />
                  </g>
                );
              })}
            </>
          );
        }}
      </ChartFrame>

      {tip && (
        <ChartTooltip x={tip.x} y={tip.y} containerWidth={width}>
          <div className="numeral mb-1 text-ink">{tip.data.id}</div>
          <TooltipRow
            label="State"
            value={data.states.find((s) => s.key === tip.data.state)?.label}
          />
          <TooltipRow label="t" value={`${tip.data.t.toFixed(1)}s`} />
          <TooltipRow label="Confidence" value={tip.data.conf.toFixed(2)} />
        </ChartTooltip>
      )}

      <div className="pointer-events-none absolute bottom-1 left-3 text-[10px] text-ink-faint">
        UMAP-1 / UMAP-2 · colour = time
      </div>
    </div>
  );
}

/** Time-aligned rows: labelled state, decoded state, confidence, uncertainty. */
function TimeRows({
  samples,
  playhead,
  onScrub,
}: {
  samples: Sample[];
  playhead: number;
  onScrub: (i: number) => void;
}) {
  const [ref, { width }] = useMeasure<HTMLDivElement>();
  const data = useExplorer((s) => s.data)!;
  const select = useExplorer((s) => s.select);
  const { tip, show, hide } = useTooltip<{ s: Sample; i: number }>();
  const height = 190;
  const bandH = 15;

  const stateIdx = (s: Sample) =>
    Math.max(0, data.tasks.find((t) => t.key === s.task)?.states.indexOf(s.state) ?? 0);
  const colorOf = (stateKey: string) => {
    const st = data.states.find((x) => x.key === stateKey);
    if (!st) return "#3a3a45";
    const task = data.tasks.find((t) => t.key === st.task);
    return stateColor(stateKey, st.task, Math.max(0, task?.states.indexOf(stateKey) ?? 0));
  };

  const tMax = samples[samples.length - 1]?.t ?? 1;

  return (
    <div ref={ref} className="relative w-full">
      <ChartFrame
        width={width}
        height={height}
        xDomain={[0, tMax]}
        yDomain={[0, 1]}
        margins={{ top: 46, right: 14, bottom: 26, left: 40 }}
        yTicks={[0, 0.5, 1]}
        yFormat={(v) => v.toFixed(1)}
        xFormat={(v) => `${v}s`}
        xLabel="time"
        onPointer={({ dataX }) => {
          const i = Math.round((dataX / tMax) * (samples.length - 1));
          const s = samples[Math.max(0, Math.min(samples.length - 1, i))];
          if (s) show(0, 0, { s, i });
        }}
        onLeave={hide}
      >
        {({ x, y, innerW, innerH }) => {
          const step = innerW / Math.max(1, samples.length - 1);
          const areaPts = samples.map((s) => [x(s.t), y(s.conf)] as [number, number]);
          const area =
            smoothPath(areaPts, 0.4) +
            ` L${areaPts[areaPts.length - 1][0]},${innerH} L${areaPts[0][0]},${innerH} Z`;
          const entropyPts = samples.map((s) => [x(s.t), y(s.entropy)] as [number, number]);

          return (
            <>
              {/* Labelled state band */}
              {samples.map((s, i) => (
                <rect
                  key={`t-${s.id}`}
                  x={x(s.t) - step / 2}
                  y={-44}
                  width={step}
                  height={bandH}
                  fill={colorOf(s.state)}
                  fillOpacity={i <= playhead ? 0.9 : 0.4}
                  onClick={() => {
                    onScrub(i);
                    select(s.id, { focus: false });
                  }}
                  style={{ cursor: "pointer" }}
                />
              ))}
              <text className="tick-label" x={-8} y={-44 + bandH - 4} textAnchor="end">
                label
              </text>

              {/* Decoded state band — mismatches are visible as colour breaks */}
              {samples.map((s, i) => (
                <rect
                  key={`p-${s.id}`}
                  x={x(s.t) - step / 2}
                  y={-24}
                  width={step}
                  height={bandH}
                  fill={colorOf(s.pred)}
                  fillOpacity={i <= playhead ? 0.9 : 0.4}
                />
              ))}
              {samples.map((s, i) =>
                s.correct ? null : (
                  <rect
                    key={`e-${s.id}`}
                    x={x(s.t) - step / 2}
                    y={-24}
                    width={step}
                    height={bandH}
                    fill="none"
                    stroke="#d95926"
                    strokeWidth={1}
                  />
                ),
              )}
              <text className="tick-label" x={-8} y={-24 + bandH - 4} textAnchor="end">
                decoded
              </text>

              {/* Confidence area + entropy line */}
              <defs>
                <linearGradient id="confFill" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#3987e5" stopOpacity={0.34} />
                  <stop offset="100%" stopColor="#3987e5" stopOpacity={0.02} />
                </linearGradient>
              </defs>
              <path d={area} fill="url(#confFill)" />
              <path
                d={smoothPath(areaPts, 0.4)}
                fill="none"
                stroke="#3987e5"
                strokeWidth={2}
                strokeLinecap="round"
              />
              <path
                d={smoothPath(entropyPts, 0.4)}
                fill="none"
                stroke="#d95926"
                strokeWidth={1.5}
                strokeDasharray="3 3"
                strokeOpacity={0.85}
              />

              {/* Transition markers */}
              {samples.map((s, i) =>
                s.transition > 0.35 ? (
                  <line
                    key={`x-${s.id}`}
                    x1={x(s.t)}
                    x2={x(s.t)}
                    y1={innerH}
                    y2={innerH - 7}
                    stroke="#9c9caa"
                    strokeOpacity={0.5}
                  />
                ) : null,
              )}

              {/* Playhead */}
              <line
                x1={x(samples[playhead]?.t ?? 0)}
                x2={x(samples[playhead]?.t ?? 0)}
                y1={-46}
                y2={innerH}
                stroke="#ececf1"
                strokeOpacity={0.55}
              />
              <circle
                cx={x(samples[playhead]?.t ?? 0)}
                cy={y(samples[playhead]?.conf ?? 0)}
                r={3.5}
                fill="#ececf1"
              />
            </>
          );
        }}
      </ChartFrame>

      {tip && (
        <ChartTooltip x={40 + (tip.data.i / (samples.length - 1)) * (width - 54)} y={90} containerWidth={width}>
          <div className="numeral mb-1 text-ink">{tip.data.s.t.toFixed(1)}s</div>
          <TooltipRow
            label="Label"
            value={data.states.find((s) => s.key === tip.data.s.state)?.label}
            color={colorOf(tip.data.s.state)}
          />
          <TooltipRow
            label="Decoded"
            value={data.states.find((s) => s.key === tip.data.s.pred)?.label}
            color={colorOf(tip.data.s.pred)}
          />
          <TooltipRow label="Confidence" value={tip.data.s.conf.toFixed(2)} color="#3987e5" />
          <TooltipRow label="Entropy" value={tip.data.s.entropy.toFixed(2)} color="#d95926" />
        </ChartTooltip>
      )}
    </div>
  );
}

export default function TimelinePage() {
  const data = useExplorer((s) => s.data)!;
  const select = useExplorer((s) => s.select);
  const selectedId = useExplorer((s) => s.selectedId);

  const [sessionId, setSessionId] = useState(data.sessions[0]?.id ?? "");
  const [playhead, setPlayhead] = useState(0);
  const [playing, setPlaying] = useState(false);
  const raf = useRef<number>();

  const session = data.sessions.find((s) => s.id === sessionId) ?? data.sessions[0];
  const samples = useMemo(
    () => session.samples.map((i) => data.samples[i]).sort((a, b) => a.w - b.w),
    [session, data.samples],
  );

  // Follow the global selection when it lands inside another session.
  useEffect(() => {
    if (!selectedId) return;
    const s = data.samples.find((x) => x.id === selectedId);
    if (!s) return;
    if (s.session !== sessionId) setSessionId(s.session);
    const idx = samples.findIndex((x) => x.id === selectedId);
    if (idx >= 0) setPlayhead(idx);
  }, [selectedId, data.samples, sessionId, samples]);

  useEffect(() => {
    if (!playing) return;
    let last = performance.now();
    const tick = (now: number) => {
      const dt = (now - last) / 1000;
      last = now;
      setPlayhead((p) => {
        const next = p + dt * PLAYBACK_WINDOWS_PER_SEC;
        if (next >= samples.length - 1) {
          setPlaying(false);
          return samples.length - 1;
        }
        return next;
      });
      raf.current = requestAnimationFrame(tick);
    };
    raf.current = requestAnimationFrame(tick);
    return () => {
      if (raf.current) cancelAnimationFrame(raf.current);
    };
  }, [playing, samples.length]);

  const head = Math.round(playhead);
  const current = samples[Math.min(samples.length - 1, head)];

  const transitions = samples.filter((s, i) => i > 0 && s.state !== samples[i - 1].state).length;
  const meanConf = samples.reduce((a, s) => a + s.conf, 0) / samples.length;
  const errors = samples.filter((s) => !s.correct).length;

  return (
    <div className="flex h-full">
      {/* Session picker */}
      <div className="w-[196px] shrink-0 overflow-y-auto border-r border-line">
        <div className="sticky top-0 z-10 border-b border-line bg-surface-1/90 px-4 py-3 backdrop-blur-xl">
          <SectionLabel>Recordings</SectionLabel>
        </div>
        {data.sessions.map((s) => {
          const rows = s.samples.map((i) => data.samples[i]);
          const conf = rows.reduce((a, r) => a + r.conf, 0) / rows.length;
          const active = s.id === sessionId;
          return (
            <button
              key={s.id}
              onClick={() => {
                setSessionId(s.id);
                setPlayhead(0);
                setPlaying(false);
              }}
              className={cn(
                "flex w-full items-center gap-2.5 border-b border-line/50 px-4 py-2.5 text-left transition-colors",
                active ? "bg-surface-3" : "hover:bg-surface-2/60",
              )}
            >
              <span className="min-w-0 flex-1">
                <span className="numeral block text-[12px] text-ink">{s.subject}</span>
                <span className="block text-[10px] text-ink-faint">{rows.length} windows</span>
              </span>
              <svg width={34} height={16} className="shrink-0">
                <path
                  d={smoothPath(
                    rows.map((r, i) => [
                      (i / (rows.length - 1)) * 34,
                      15 - r.conf * 13,
                    ]) as [number, number][],
                    0.4,
                  )}
                  fill="none"
                  stroke={active ? "#3987e5" : "#43434f"}
                  strokeWidth={1.25}
                />
              </svg>
              <span className="numeral w-7 shrink-0 text-right text-[10px] text-ink-faint">
                {conf.toFixed(2)}
              </span>
            </button>
          );
        })}
      </div>

      {/* Main */}
      <div className="flex min-w-0 flex-1 flex-col overflow-y-auto">
        <div className="flex items-center gap-4 border-b border-line px-5 py-3">
          <div className="flex items-center gap-1">
            <Button variant="ghost" onClick={() => { setPlayhead(0); setPlaying(false); }} aria-label="Restart">
              <SkipBack className="h-3.5 w-3.5" />
            </Button>
            <Button
              variant="default"
              onClick={() => {
                if (head >= samples.length - 1) setPlayhead(0);
                setPlaying((p) => !p);
              }}
              className="w-[76px]"
            >
              {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
              {playing ? "Pause" : "Play"}
            </Button>
          </div>

          <div className="min-w-0 flex-1">
            <input
              type="range"
              aria-label="Scrub timeline"
              min={0}
              max={samples.length - 1}
              step={1}
              value={head}
              onChange={(e) => {
                setPlayhead(Number(e.target.value));
                setPlaying(false);
                select(samples[Number(e.target.value)].id, { focus: false });
              }}
              className="h-1 w-full cursor-pointer appearance-none rounded-full outline-none
                         [&::-webkit-slider-thumb]:h-3 [&::-webkit-slider-thumb]:w-3
                         [&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:rounded-full
                         [&::-webkit-slider-thumb]:bg-ink"
              style={{
                background: `linear-gradient(90deg, rgba(255,255,255,0.42) ${
                  (head / Math.max(1, samples.length - 1)) * 100
                }%, rgba(255,255,255,0.09) ${(head / Math.max(1, samples.length - 1)) * 100}%)`,
              }}
            />
          </div>

          <div className="numeral shrink-0 text-[12px] text-ink-secondary">
            {current?.t.toFixed(1)}s
            <span className="text-ink-faint"> / {samples[samples.length - 1]?.t.toFixed(0)}s</span>
          </div>
        </div>

        {/* Current-state read-out */}
        <div className="grid grid-cols-2 gap-px border-b border-line bg-line sm:grid-cols-4">
          {[
            {
              label: "Current state",
              value: data.states.find((s) => s.key === current?.state)?.label ?? "—",
              accent: TASK_COLORS[current?.task ?? ""],
            },
            { label: "Confidence", value: current ? current.conf.toFixed(2) : "—" },
            { label: "State transitions", value: transitions },
            { label: "Decoding errors", value: `${errors} / ${samples.length}` },
          ].map((s) => (
            <div key={s.label} className="bg-surface-0 px-5 py-3">
              <div className="eyebrow">{s.label}</div>
              <div
                className="numeral mt-1 truncate text-[15px] font-medium"
                style={s.accent ? { color: s.accent } : undefined}
              >
                {s.value}
              </div>
            </div>
          ))}
        </div>

        <div className="grid min-h-0 flex-1 grid-cols-1 gap-px bg-line lg:grid-cols-[1fr_1.15fr]">
          <div className="flex min-h-[320px] flex-col bg-surface-0 p-4">
            <SectionLabel>Latent trajectory</SectionLabel>
            <p className="mb-1 mt-1.5 text-[11px] leading-relaxed text-ink-faint">
              The recording&apos;s path through latent space. Colour runs from the start of the
              session to its end; the ring marks the playhead.
            </p>
            <div className="min-h-0 flex-1">
              <Trajectory
                samples={samples}
                playhead={head}
                onScrub={(i) => {
                  setPlayhead(i);
                  setPlaying(false);
                }}
              />
            </div>
          </div>

          <div className="flex min-h-[320px] flex-col bg-surface-0 p-4">
            <SectionLabel
              action={
                <ChartLegend
                  items={[
                    { label: "confidence", color: "#3987e5" },
                    { label: "entropy", color: "#d95926", dash: true },
                  ]}
                />
              }
            >
              Decoder over time
            </SectionLabel>
            <p className="mb-3 mt-1.5 text-[11px] leading-relaxed text-ink-faint">
              Labelled state, decoded state and posterior confidence, time-aligned. Confidence
              dips and entropy rises at every state boundary — the ticks along the axis.
            </p>
            <TimeRows
              samples={samples}
              playhead={head}
              onScrub={(i) => {
                setPlayhead(i);
                setPlaying(false);
              }}
            />

            <div className="mt-4 border-t border-line pt-3">
              <SectionLabel>Session summary</SectionLabel>
              <p className="mt-2 text-[12px] leading-relaxed text-ink-muted">
                {session.subject} runs the standard block protocol: rest, motor imagery,
                attention, rest. Mean posterior confidence is{" "}
                <span className="numeral text-ink-secondary">{meanConf.toFixed(2)}</span> across{" "}
                {samples.length} windows with {transitions} state transitions and {errors}{" "}
                misclassified windows — concentrated, as everywhere in this corpus, at the
                boundaries rather than inside the states.
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
