"use client";

import { useMemo, useState } from "react";

import Topomap from "@/components/attention/Topomap";
import { ChartFrame, ColorKey, Legend as ChartLegend, useMeasure } from "@/components/charts/Chart";
import { SectionLabel } from "@/components/ui/primitives";
import { DIVERGING, TASK_COLORS, ramp, stateColor, taskColor } from "@/lib/colors";
import { useExplorer } from "@/lib/store";
import { cn, smoothPath } from "@/lib/utils";

/**
 * What a real recording actually contains, in the slot the synthetic corpus
 * fills with attention maps.
 *
 * The distinction is the point of the view and it is stated on screen rather
 * than left to be inferred: these are measurements of the signal, not a
 * read-out of a model's internals. There is no model. A band topography here is
 * mean log power in that band for that state, contrasted against the corpus
 * mean — the same quantity an electrophysiologist would compute by hand, drawn
 * on the same montage the attention maps use so the two views are visually
 * comparable even though they are epistemically different.
 */

/** Signed dB, drawn on the diverging ramp with 0.5 as "no change". */
function dbColorKey(scale: number) {
  return (
    <ColorKey
      stops={DIVERGING}
      min={-scale}
      max={scale}
      label="dB re corpus mean"
      format={(v) => `${v > 0 ? "+" : ""}${v.toFixed(1)}`}
    />
  );
}

function BandEnvelope({ values, windowSec }: { values: number[]; windowSec: number }) {
  const [ref, { width }] = useMeasure<HTMLDivElement>();

  return (
    <div ref={ref} className="w-full">
      <ChartFrame
        width={width}
        height={84}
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
            (v, i) => [x((i / Math.max(1, values.length - 1)) * windowSec), y(v)] as [number, number],
          );
          const path = smoothPath(pts, 0.4);
          return (
            <>
              <defs>
                <linearGradient id="bandFill" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#3987e5" stopOpacity={0.3} />
                  <stop offset="100%" stopColor="#3987e5" stopOpacity={0.01} />
                </linearGradient>
              </defs>
              <path
                d={`${path} L${pts[pts.length - 1][0]},${innerH} L${pts[0][0]},${innerH} Z`}
                fill="url(#bandFill)"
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
  const ablation = data.spectral?.ablation?.[task];
  if (!ablation || ablation.regions.length === 0) {
    return (
      <p className="text-[11px] leading-relaxed text-ink-faint">
        Not enough electrodes in this montage to ablate a region and still fit a
        representation.
      </p>
    );
  }
  const max = Math.max(...ablation.regions.map((r) => Math.abs(r.deltaAcc)), 1e-6);

  return (
    <div className="space-y-1.5">
      {ablation.regions.map((r) => {
        // Negative Δ means removing the region cost accuracy: it mattered.
        const costly = r.deltaAcc < 0;
        const w = (Math.abs(r.deltaAcc) / max) * 100;
        return (
          <div key={r.key} className="flex items-center gap-2" title={r.channels.join(" ")}>
            <span className="w-[104px] shrink-0 truncate text-[10px] text-ink-faint">
              {r.label}
            </span>
            <div className="relative h-[9px] flex-1 rounded-sm bg-white/[0.05]">
              <span className="absolute right-0 top-0 h-full w-px bg-white/12" />
              <span
                className="absolute right-0 top-0 h-full rounded-sm transition-[width] duration-500"
                style={{ width: `${w}%`, background: costly ? "#3987e5" : "#d95926" }}
              />
            </div>
            <span className="numeral w-12 shrink-0 text-right text-[10px] text-ink-secondary">
              {r.deltaAcc > 0 ? "+" : ""}
              {(r.deltaAcc * 100).toFixed(1)}
            </span>
          </div>
        );
      })}
      <p className="pt-1 text-[10px] leading-relaxed text-ink-faint">
        Δ cross-subject accuracy when the region&apos;s electrodes are removed and the
        representation is rebuilt, against a{" "}
        <span className="numeral">{(ablation.baseAcc * 100).toFixed(1)}%</span> baseline. Blue
        means removing it hurt — that region was carrying the signal.
      </p>
    </div>
  );
}

export default function SpectralView() {
  const data = useExplorer((s) => s.data)!;
  const spectral = data.spectral!;

  const stateKeys = useMemo(
    () => data.states.map((s) => s.key).filter((k) => spectral.states[k]),
    [data.states, spectral.states],
  );
  const [stateKey, setStateKey] = useState(stateKeys[0]);
  const [bandKey, setBandKey] = useState("alpha");
  const [fitToState, setFitToState] = useState(false);
  const [hoveredChannel, setHoveredChannel] = useState<{ c: string; v: number } | null>(null);

  const stateDef = data.states.find((s) => s.key === stateKey)!;
  const entry = spectral.states[stateKey];
  const bandDef0 = spectral.bands;

  /**
   * The stored `spatial` uses one scale per band across every state, which is
   * what makes two states comparable — but eyes-closed alpha is several times
   * larger than any motor-imagery contrast, so on the shared scale the imagery
   * topographies render almost blank. Rescaling to the selected state's own
   * range makes them readable at the cost of comparability, so it is a toggle
   * and the colour key always reports the range actually in use.
   */
  const bands = useMemo(
    () =>
      entry.bands.map((b) => {
        if (!fitToState) return b;
        const own = Math.max(Math.abs(b.maxDb), Math.abs(b.minDb), 1e-6);
        return {
          ...b,
          scale: own,
          spatial: b.db.map((v) => Math.min(1, Math.max(0, 0.5 + (0.5 * v) / own))),
        };
      }),
    [entry.bands, fitToState],
  );

  const active = bands.find((b) => b.key === bandKey) ?? bands[0];
  const bandDef = bandDef0.find((b) => b.key === active.key)!;

  const topChannels = useMemo(
    () =>
      spectral.channels
        .map((c, i) => ({ c, v: active.db[i] }))
        .sort((a, b) => Math.abs(b.v) - Math.abs(a.v))
        .slice(0, 6),
    [spectral.channels, active],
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
                  style={{ background: taskColor(t.key, t.accent) }}
                />
                <span className="text-[10px] text-ink-faint">{t.label}</span>
              </div>
              <div className="space-y-0.5">
                {t.states
                  .filter((k) => spectral.states[k])
                  .map((key, i) => {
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
          <SectionLabel>Frequency band</SectionLabel>
          <div className="mt-2 space-y-0.5">
            {spectral.bands.map((b) => (
              <button
                key={b.key}
                onClick={() => setBandKey(b.key)}
                className={cn(
                  "focus-ring flex w-full items-baseline gap-2 rounded-md px-2 py-1.5 text-left transition-colors",
                  b.key === bandKey ? "bg-surface-3 text-ink" : "text-ink-secondary hover:bg-surface-2/70",
                )}
              >
                <span className="text-[11px]">{b.label}</span>
                <span className="numeral ml-auto text-[10px] text-ink-faint">
                  {b.lo}–{b.hi} Hz
                </span>
              </button>
            ))}
          </div>
          <p className="mt-2 text-[10px] leading-relaxed text-ink-faint">{bandDef.note}</p>
        </div>

        <div className="mt-5 border-t border-line pt-4">
          <SectionLabel>Largest contrasts</SectionLabel>
          <div className="mt-2 space-y-1">
            {topChannels.map(({ c, v }) => (
              <div key={c} className="flex items-center gap-2">
                <span className="numeral w-8 shrink-0 text-[10px] text-ink-secondary">{c}</span>
                <div className="relative h-[6px] flex-1 rounded-sm bg-white/[0.05]">
                  <span className="absolute left-1/2 top-0 h-full w-px bg-white/12" />
                  <span
                    className="absolute top-0 h-full rounded-sm"
                    style={{
                      width: `${(Math.abs(v) / Math.max(active.scale, 1e-6)) * 50}%`,
                      left: v >= 0 ? "50%" : undefined,
                      right: v < 0 ? "50%" : undefined,
                      background: v >= 0 ? "#3987e5" : "#d95926",
                    }}
                  />
                </div>
                <span className="numeral w-10 shrink-0 text-right text-[10px] text-ink-faint">
                  {v > 0 ? "+" : ""}
                  {v.toFixed(1)}
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Main */}
      <div className="min-w-0 flex-1 overflow-y-auto">
        <div className="border-b border-line bg-surface-1/40 px-5 py-3">
          <p className="text-[11px] leading-relaxed text-ink-muted">
            <span className="text-ink">These are measurements, not model internals.</span> This
            corpus is real EEG, so there is no transformer to read attention out of. Each map is
            mean log power in the selected band for the selected state, contrasted against the
            corpus mean over all {data.meta.nSamples.toLocaleString()} windows.
          </p>
        </div>

        <div className="grid grid-cols-1 gap-px bg-line xl:grid-cols-[1fr_1fr]">
          {/* Big topomap */}
          <div className="bg-surface-0 p-5">
            <SectionLabel
              action={
                <span className="numeral shrink-0 whitespace-nowrap text-[11px] text-ink-secondary">
                  {bandDef.label} · {entry.n} windows
                </span>
              }
            >
              {stateDef.label}
            </SectionLabel>

            <div className="mt-4 flex flex-col items-center">
              <Topomap
                channels={spectral.channels}
                montage={spectral.montage}
                values={active.spatial}
                size={280}
                mode="diverging"
                onHoverChannel={(c, v) => {
                  const i = c ? spectral.channels.indexOf(c) : -1;
                  setHoveredChannel(c && i >= 0 ? { c, v: active.db[i] } : null);
                }}
              />
              <div className="mt-3 h-4">
                {hoveredChannel ? (
                  <span className="numeral text-[11px] text-ink-secondary">
                    {hoveredChannel.c} · {hoveredChannel.v > 0 ? "+" : ""}
                    {hoveredChannel.v.toFixed(2)} dB
                  </span>
                ) : (
                  <span className="text-[11px] text-ink-faint">
                    Hover an electrode for its contrast
                  </span>
                )}
              </div>
              <div className="mt-2">{dbColorKey(active.scale)}</div>
              <button
                onClick={() => setFitToState((v) => !v)}
                className="focus-ring mt-3 rounded-md border border-line px-2.5 py-1 text-[11px]
                           text-ink-secondary transition-colors hover:border-line-strong hover:text-ink"
                title={
                  fitToState
                    ? "Currently scaled to this state — topographies are readable but not comparable between states"
                    : "Currently one scale per band across all states — comparable, but small contrasts look flat"
                }
              >
                scale: {fitToState ? "this state" : "shared across states"}
              </button>
            </div>

            <div className="mt-4 rounded-md border border-line bg-surface-2/40 p-3">
              {/* Both extremes, because a suppression is the effect as often as
                  an enhancement is — sensorimotor mu desynchronisation is
                  entirely negative. */}
              <div className="flex flex-wrap items-baseline gap-x-5 gap-y-1 text-[12px]">
                <span className="font-medium text-ink">
                  <span className="text-ink-faint">enhanced</span> {active.maxChannel}{" "}
                  <span className="numeral" style={{ color: "#3987e5" }}>
                    +{active.maxDb.toFixed(2)} dB
                  </span>
                </span>
                <span className="font-medium text-ink">
                  <span className="text-ink-faint">suppressed</span> {active.minChannel}{" "}
                  <span className="numeral" style={{ color: "#d95926" }}>
                    {active.minDb.toFixed(2)} dB
                  </span>
                </span>
              </div>
              <p className="mt-2 text-[11px] leading-relaxed text-ink-muted">
                {stateDef.description}
              </p>
            </div>
          </div>

          {/* Band atlas + envelope */}
          <div className="bg-surface-0 p-5">
            <SectionLabel
              action={
                <span className="text-[11px] text-ink-faint">
                  {spectral.bands.length} bands · {stateDef.label}
                </span>
              }
            >
              Band atlas
            </SectionLabel>
            <p className="mb-4 mt-1.5 text-[11px] leading-relaxed text-ink-faint">
              Every band for this state, on a shared scale within each band. Click one to
              inspect it.
            </p>

            <div className="grid grid-cols-5 gap-3">
              {bands.map((b) => {
                const def = spectral.bands.find((d) => d.key === b.key)!;
                return (
                  <button
                    key={b.key}
                    onClick={() => setBandKey(b.key)}
                    className={cn(
                      "focus-ring group flex flex-col items-center gap-1.5 rounded-md border p-2 transition-colors",
                      b.key === bandKey
                        ? "border-accent/45 bg-accent-dim"
                        : "border-line hover:border-line-strong",
                    )}
                    title={`${def.label} ${def.lo}–${def.hi} Hz`}
                  >
                    <Topomap
                      channels={spectral.channels}
                      montage={spectral.montage}
                      values={b.spatial}
                      size={62}
                      compact
                      mode="diverging"
                    />
                    <span
                      className={cn(
                        "text-[10px] transition-colors",
                        b.key === bandKey
                          ? "text-ink"
                          : "text-ink-faint group-hover:text-ink-secondary",
                      )}
                    >
                      {def.label}
                    </span>
                  </button>
                );
              })}
            </div>

            <div className="mt-5 border-t border-line pt-4">
              <SectionLabel
                action={<ChartLegend items={[{ label: "band power", color: "#3987e5" }]} />}
              >
                Envelope · {bandDef.label}
              </SectionLabel>
              <p className="mb-2 mt-1.5 text-[11px] leading-relaxed text-ink-faint">
                Power across the {spectral.windowSec.toFixed(1)}s window, averaged over
                electrodes and over every {stateDef.label} window, normalised against the
                strongest state in this band.
              </p>
              <BandEnvelope values={active.temporal} windowSec={spectral.windowSec} />
            </div>

            <div className="mt-5 border-t border-line pt-4">
              <SectionLabel>Strongest contrast per band</SectionLabel>
              <div className="mt-2 space-y-0.5">
                {bands.map((b) => {
                  const def = spectral.bands.find((d) => d.key === b.key)!;
                  return (
                    <button
                      key={b.key}
                      onClick={() => setBandKey(b.key)}
                      className={cn(
                        "flex w-full items-baseline gap-2.5 rounded-md px-2 py-1 text-left transition-colors",
                        b.key === bandKey ? "bg-surface-3" : "hover:bg-surface-2/60",
                      )}
                    >
                      <span className="w-12 shrink-0 text-[10px] text-ink-faint">{def.label}</span>
                      <span
                        className={cn(
                          "numeral text-[11px]",
                          b.key === bandKey ? "text-ink" : "text-ink-secondary",
                        )}
                      >
                        {b.peakChannel}
                      </span>
                      <span
                        className="numeral ml-auto text-[11px]"
                        style={{ color: ramp(DIVERGING, (b.peakDb / b.scale + 1) / 2) }}
                      >
                        {b.peakDb > 0 ? "+" : ""}
                        {b.peakDb.toFixed(1)} dB
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        </div>

        {/* Region ablations */}
        <div
          className="grid grid-cols-1 gap-px border-t border-line bg-line md:grid-cols-3"
          style={{ gridTemplateColumns: `repeat(${Math.min(3, data.tasks.length)}, minmax(0,1fr))` }}
        >
          {data.tasks.map((t) => (
            <div key={t.key} className="bg-surface-0 p-5">
              <SectionLabel
                action={
                  <span
                    className="h-1.5 w-1.5 rounded-full"
                    style={{ background: TASK_COLORS[t.key] ?? t.accent }}
                  />
                }
              >
                {t.label} — electrode ablation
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
