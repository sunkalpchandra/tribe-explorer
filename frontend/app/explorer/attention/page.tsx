"use client";

import { useMemo, useState } from "react";

import {
  ChartFrame,
  ColorKey,
  Legend as ChartLegend,
  useMeasure,
} from "@/components/charts/Chart";
import Topomap from "@/components/attention/Topomap";
import SpectralView from "@/components/spectral/SpectralView";
import { SectionLabel, Slider } from "@/components/ui/primitives";
import { SEQUENTIAL, TASK_COLORS, stateColor } from "@/lib/colors";
import { useExplorer } from "@/lib/store";
import { cn, smoothPath } from "@/lib/utils";

function TemporalProfile({ values, windowSec }: { values: number[]; windowSec: number }) {
  const [ref, { width }] = useMeasure<HTMLDivElement>();
  const height = 84;

  return (
    <div ref={ref} className="w-full">
      <ChartFrame
        width={width}
        height={height}
        xDomain={[0, windowSec]}
        yDomain={[0, 1]}
        margins={{ top: 8, right: 8, bottom: 22, left: 30 }}
        yTicks={[0, 0.5, 1]}
        yFormat={(v) => v.toFixed(1)}
        xFormat={(v) => `${v.toFixed(1)}s`}
        grid="y"
      >
        {({ x, y, innerH }) => {
          const pts = values.map(
            (v, i) => [x((i / (values.length - 1)) * windowSec), y(v)] as [number, number],
          );
          const path = smoothPath(pts, 0.4);
          return (
            <>
              <defs>
                <linearGradient id="tempFill" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#3987e5" stopOpacity={0.3} />
                  <stop offset="100%" stopColor="#3987e5" stopOpacity={0.01} />
                </linearGradient>
              </defs>
              <path
                d={`${path} L${pts[pts.length - 1][0]},${innerH} L${pts[0][0]},${innerH} Z`}
                fill="url(#tempFill)"
              />
              <path d={path} fill="none" stroke="#3987e5" strokeWidth={2} strokeLinecap="round" />
            </>
          );
        }}
      </ChartFrame>
    </div>
  );
}

function AblationBars({ task }: { task: string }) {
  const data = useExplorer((s) => s.data)!;
  const ablation = data.attention!.ablation[task];
  const max = Math.max(...ablation.heads.map((h) => Math.abs(h.delta_acc)));

  return (
    <div className="space-y-1.5">
      {ablation.heads.map((h) => {
        const harmful = h.delta_acc > 0;
        const w = (Math.abs(h.delta_acc) / max) * 100;
        return (
          <div key={h.head} className="flex items-center gap-2">
            <span className="numeral w-5 shrink-0 text-right text-[10px] text-ink-faint">
              H{h.head}
            </span>
            <div className="relative h-[9px] flex-1 rounded-sm bg-white/[0.05]">
              <span className="absolute right-0 top-0 h-full w-px bg-white/12" />
              <span
                className="absolute right-0 top-0 h-full rounded-sm transition-[width] duration-500"
                style={{
                  width: `${w}%`,
                  background: harmful ? "#199e70" : "#d95926",
                }}
              />
            </div>
            <span className="numeral w-12 shrink-0 text-right text-[10px] text-ink-secondary">
              {h.delta_acc > 0 ? "+" : ""}
              {(h.delta_acc * 100).toFixed(1)}
            </span>
          </div>
        );
      })}
      <p className="pt-1 text-[10px] leading-relaxed text-ink-faint">
        Δ accuracy when the head is ablated, relative to a{" "}
        <span className="numeral">{(ablation.base_acc * 100).toFixed(1)}%</span> baseline. Bars
        grow leftward: longer means the head mattered more.
      </p>
    </div>
  );
}

/**
 * Attention exists only where a transformer does. A corpus of real recordings
 * has neither, so this route resolves to the measured spectral read-out
 * instead — the same question (where on the scalp does this state live) asked
 * of the signal rather than of a model.
 */
export default function AttentionPage() {
  const data = useExplorer((s) => s.data)!;
  if (!data.attention) return <SpectralView />;
  return <AttentionView />;
}

function AttentionView() {
  const data = useExplorer((s) => s.data)!;
  const att = data.attention!;

  const [stateKey, setStateKey] = useState("mi_left");
  const [layer, setLayer] = useState(att.n_layers - 3);
  const [head, setHead] = useState(0);
  const [hoveredChannel, setHoveredChannel] = useState<{ c: string; v: number } | null>(null);

  const stateDef = data.states.find((s) => s.key === stateKey)!;
  const heads = att.states[stateKey].heads;
  const active = heads[head];
  const spatial = active.spatial_by_layer[layer];

  const topChannels = useMemo(
    () =>
      att.channels
        .map((c, i) => ({ c, v: spatial[i] }))
        .sort((a, b) => b.v - a.v)
        .slice(0, 6),
    [att.channels, spatial],
  );

  return (
    <div className="flex h-full">
      {/* Controls */}
      <div className="w-[224px] shrink-0 overflow-y-auto border-r border-line p-4">
        <SectionLabel>Brain state</SectionLabel>
        <div className="mt-2 space-y-3">
          {data.tasks.map((t) => (
            <div key={t.key}>
              <div className="mb-1 flex items-center gap-1.5">
                <span
                  className="h-1.5 w-1.5 rounded-full"
                  style={{ background: TASK_COLORS[t.key] }}
                />
                <span className="text-[10px] text-ink-faint">{t.label}</span>
              </div>
              <div className="space-y-0.5">
                {t.states.map((key, i) => {
                  const st = data.states.find((s) => s.key === key)!;
                  const activeState = key === stateKey;
                  return (
                    <button
                      key={key}
                      onClick={() => setStateKey(key)}
                      className={cn(
                        "focus-ring flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-[11px] transition-colors",
                        activeState
                          ? "bg-surface-3 text-ink"
                          : "text-ink-secondary hover:bg-surface-2/70",
                      )}
                    >
                      <span
                        className="h-1.5 w-1.5 shrink-0 rounded-full"
                        style={{ background: stateColor(key, t.key, i) }}
                      />
                      <span className="truncate">{st.label}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          ))}
        </div>

        <div className="mt-5 border-t border-line pt-4">
          <div className="flex items-center justify-between">
            <span className="eyebrow">Encoder layer</span>
            <span className="numeral text-[11px] text-ink-secondary">
              {layer} / {att.n_layers - 1}
            </span>
          </div>
          <div className="mt-2.5">
            <Slider
              ariaLabel="Encoder layer"
              value={layer}
              min={0}
              max={att.n_layers - 1}
              step={1}
              onChange={(v) => setLayer(Math.round(v))}
            />
          </div>
          <p className="mt-2 text-[10px] leading-relaxed text-ink-faint">
            Spatial selectivity sharpens with depth. Early layers are close to uniform over the
            montage; late layers concentrate on the generators of the state.
          </p>
        </div>

        <div className="mt-5 border-t border-line pt-4">
          <SectionLabel>Read-out</SectionLabel>
          <div className="mt-2 space-y-1">
            {topChannels.map(({ c, v }) => (
              <div key={c} className="flex items-center gap-2">
                <span className="numeral w-8 shrink-0 text-[10px] text-ink-secondary">{c}</span>
                <div className="h-[6px] flex-1 overflow-hidden rounded-sm bg-white/[0.05]">
                  <div
                    className="h-full rounded-sm"
                    style={{ width: `${v * 100}%`, background: "#3987e5" }}
                  />
                </div>
                <span className="numeral w-7 shrink-0 text-right text-[10px] text-ink-faint">
                  {v.toFixed(2)}
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Main */}
      <div className="min-w-0 flex-1 overflow-y-auto">
        <div className="grid grid-cols-1 gap-px bg-line xl:grid-cols-[1fr_1fr]">
          {/* Big topomap */}
          <div className="bg-surface-0 p-5">
            <SectionLabel
              action={
                <span className="numeral shrink-0 whitespace-nowrap text-[11px] text-ink-secondary">
                  head {head} · layer {layer}
                </span>
              }
            >
              {stateDef.label}
            </SectionLabel>

            <div className="mt-4 flex flex-col items-center">
              <Topomap
                channels={att.channels}
                montage={att.montage}
                values={spatial}
                size={280}
                onHoverChannel={(c, v) => setHoveredChannel(c ? { c, v } : null)}
              />
              <div className="mt-3 h-4">
                {hoveredChannel ? (
                  <span className="numeral text-[11px] text-ink-secondary">
                    {hoveredChannel.c} · {hoveredChannel.v.toFixed(3)}
                  </span>
                ) : (
                  <span className="text-[11px] text-ink-faint">
                    Hover an electrode for its weight
                  </span>
                )}
              </div>
              <div className="mt-2">
                <ColorKey
                  stops={SEQUENTIAL}
                  min={0}
                  max={1}
                  label="attention weight"
                  format={(v) => v.toFixed(1)}
                />
              </div>
            </div>

            <div className="mt-4 rounded-md border border-line bg-surface-2/40 p-3">
              <div className="text-[12px] font-medium text-ink">{active.role}</div>
              <p className="mt-1 text-[11px] leading-relaxed text-ink-muted">{active.note}</p>
            </div>
          </div>

          {/* Head grid + temporal */}
          <div className="bg-surface-0 p-5">
            <SectionLabel
              action={
                <span className="text-[11px] text-ink-faint">
                  {att.n_heads} heads · layer {layer}
                </span>
              }
            >
              Head atlas
            </SectionLabel>
            <p className="mb-4 mt-1.5 text-[11px] leading-relaxed text-ink-faint">
              Every head at this layer, for {stateDef.label}. Heads specialise: click one to
              inspect it.
            </p>

            <div className="grid grid-cols-4 gap-3">
              {heads.map((h) => (
                <button
                  key={h.head}
                  onClick={() => setHead(h.head)}
                  className={cn(
                    "focus-ring group flex flex-col items-center gap-1.5 rounded-md border p-2 transition-colors",
                    h.head === head
                      ? "border-accent/45 bg-accent-dim"
                      : "border-line hover:border-line-strong",
                  )}
                  title={h.role}
                >
                  <Topomap
                    channels={att.channels}
                    montage={att.montage}
                    values={h.spatial_by_layer[layer]}
                    size={62}
                    compact
                  />
                  <span
                    className={cn(
                      "numeral text-[10px] transition-colors",
                      h.head === head ? "text-ink" : "text-ink-faint group-hover:text-ink-secondary",
                    )}
                  >
                    H{h.head}
                  </span>
                </button>
              ))}
            </div>

            <div className="mt-5 border-t border-line pt-4">
              <SectionLabel
                action={<ChartLegend items={[{ label: "attention weight", color: "#3987e5" }]} />}
              >
                Temporal profile · head {head}
              </SectionLabel>
              <p className="mb-2 mt-1.5 text-[11px] leading-relaxed text-ink-faint">
                Weight over the {att.n_time_tokens} time tokens of a {att.window_sec}s window.
              </p>
              <TemporalProfile values={active.temporal} windowSec={att.window_sec} />
            </div>

            <div className="mt-5 border-t border-line pt-4">
              <SectionLabel>Head roles</SectionLabel>
              <div className="mt-2 space-y-0.5">
                {att.head_roles.map((r) => (
                  <button
                    key={r.head}
                    onClick={() => setHead(r.head)}
                    className={cn(
                      "flex w-full items-baseline gap-2.5 rounded-md px-2 py-1 text-left transition-colors",
                      r.head === head ? "bg-surface-3" : "hover:bg-surface-2/60",
                    )}
                  >
                    <span className="numeral w-5 shrink-0 text-[10px] text-ink-faint">
                      H{r.head}
                    </span>
                    <span
                      className={cn(
                        "text-[11px]",
                        r.head === head ? "text-ink" : "text-ink-secondary",
                      )}
                    >
                      {r.role}
                    </span>
                  </button>
                ))}
              </div>
            </div>
          </div>
        </div>

        {/* Ablations */}
        <div className="grid grid-cols-1 gap-px border-t border-line bg-line md:grid-cols-3">
          {data.tasks.map((t) => (
            <div key={t.key} className="bg-surface-0 p-5">
              <SectionLabel
                action={
                  <span
                    className="h-1.5 w-1.5 rounded-full"
                    style={{ background: TASK_COLORS[t.key] }}
                  />
                }
              >
                {t.label} — head ablation
              </SectionLabel>
              <div className="mt-3">
                <AblationBars task={t.key} />
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
