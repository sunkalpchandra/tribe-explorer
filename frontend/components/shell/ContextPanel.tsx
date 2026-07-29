"use client";

import { AnimatePresence, motion } from "framer-motion";
import { useEffect, useMemo, useState } from "react";
import { AlertTriangle, ArrowUpRight, Loader2, Sparkles } from "lucide-react";

import { searchNeighbors, type SearchHit } from "@/lib/api";
import { DIVERGING, TASK_COLORS, confidenceColor, divergingColor, ramp, withAlpha } from "@/lib/colors";
import { primaryRepresentation, useExplorer } from "@/lib/store";
import type { Sample } from "@/lib/types";
import { Button, Empty, SectionLabel } from "@/components/ui/primitives";
import { cn, pct } from "@/lib/utils";

function Row({ label, value, mono = true }: { label: string; value: React.ReactNode; mono?: boolean }) {
  return (
    <div className="flex items-baseline justify-between gap-3 py-[3px]">
      <span className="text-[11px] text-ink-faint">{label}</span>
      <span className={cn("truncate text-[12px] text-ink-secondary", mono && "numeral")}>
        {value}
      </span>
    </div>
  );
}

/** Latent fingerprint: the dimensions on which this window is most extreme. */
function Fingerprint({ dims }: { dims: Sample["dims"] }) {
  const max = Math.max(...dims.map((d) => Math.abs(d.z)), 1);
  return (
    <div className="space-y-1">
      {dims.map(({ d, z }) => (
        <div key={d} className="flex items-center gap-2">
          <span className="numeral w-9 shrink-0 text-right text-[10px] text-ink-faint">d{d}</span>
          <div className="relative h-[7px] flex-1 rounded-sm bg-white/[0.05]">
            <span className="absolute left-1/2 top-0 h-full w-px bg-white/10" />
            <span
              className="absolute top-0 h-full rounded-sm transition-all duration-500"
              style={{
                background: divergingColor(z, max),
                width: `${(Math.abs(z) / max) * 50}%`,
                left: z >= 0 ? "50%" : "auto",
                right: z < 0 ? "50%" : "auto",
              }}
            />
          </div>
          <span className="numeral w-10 shrink-0 text-right text-[10px] text-ink-faint">
            {z >= 0 ? "+" : ""}
            {z.toFixed(1)}σ
          </span>
        </div>
      ))}
    </div>
  );
}

export default function ContextPanel() {
  const data = useExplorer((s) => s.data);
  const selectedId = useExplorer((s) => s.selectedId);
  const clusterIds = useExplorer((s) => s.clusterIds);
  const representation = useExplorer((s) => s.representation);
  const interpretation = useExplorer((s) => s.interpretation);
  const stats = useExplorer((s) => s.stats);
  const interpreting = useExplorer((s) => s.interpreting);
  const interpret = useExplorer((s) => s.interpret);
  const select = useExplorer((s) => s.select);
  const tier = useExplorer((s) => s.tier);

  const [crossSubject, setCrossSubject] = useState(false);
  const [liveHits, setLiveHits] = useState<SearchHit[] | null>(null);
  const [searching, setSearching] = useState(false);

  const sample = useMemo(
    () => data?.samples.find((s) => s.id === selectedId) ?? null,
    [data, selectedId],
  );

  const stateDef = data?.states.find((s) => s.key === sample?.state);
  const taskDef = data?.tasks.find((t) => t.key === sample?.task);
  const decode = sample?.decode[representation] ?? null;

  // Live retrieval only when it can actually do something the bundle can't:
  // cross-subject exclusion, or a non-default representation.
  useEffect(() => {
    let cancelled = false;
    const needsLive =
      crossSubject || (!!data && representation !== primaryRepresentation(data));
    if (!sample || !needsLive || tier !== "live") {
      setLiveHits(null);
      return;
    }
    setSearching(true);
    searchNeighbors({ id: sample.id, k: 10, representation, excludeSubject: crossSubject })
      .then((res) => {
        if (!cancelled) setLiveHits(res?.results ?? null);
      })
      .finally(() => !cancelled && setSearching(false));
    return () => {
      cancelled = true;
    };
  }, [sample, crossSubject, representation, tier, data]);

  const neighbors = useMemo(() => {
    if (!data || !sample) return [];
    if (liveHits) return liveHits;
    const byId = new Map(data.samples.map((s) => [s.id, s]));
    return sample.neighbors
      .map((n) => {
        const s = byId.get(n.id);
        return s
          ? {
              id: n.id,
              similarity: n.sim,
              subject: s.subject,
              task: s.task,
              state: s.state,
              t: s.t,
              conf: s.conf,
              i: s.i,
            }
          : null;
      })
      .filter((x): x is SearchHit => x !== null);
  }, [data, sample, liveHits]);

  if (!data) return null;

  return (
    <aside className="flex h-full w-[352px] shrink-0 flex-col overflow-hidden border-l border-line bg-surface-1/40">
      <div className="flex h-[52px] shrink-0 items-center justify-between gap-3 border-b border-line px-4">
        <span className="eyebrow">Context</span>
        {sample && (
          <button
            onClick={() => select(null)}
            className="text-[11px] text-ink-faint transition-colors hover:text-ink"
          >
            Clear
          </button>
        )}
      </div>

      {!sample ? (
        <Empty>
          Select a point in the latent space to inspect the window it encodes, its nearest
          neural memories, and an interpretation of the region it sits in.
        </Empty>
      ) : (
        <div className="flex-1 overflow-y-auto">
          {/* ---------------------------------------------------------- sample */}
          <div className="border-b border-line px-4 py-4">
            <div className="flex items-start justify-between gap-3">
              <div className="min-w-0">
                <h2 className="numeral truncate text-[13px] font-medium">{sample.id}</h2>
                <p className="mt-0.5 text-2xs text-ink-faint">
                  window {sample.w} · t = {sample.t.toFixed(1)}s · {data.meta.windowSec}s @{" "}
                  {data.meta.sfreq} Hz
                </p>
              </div>
              <span
                className="mt-0.5 shrink-0 rounded px-1.5 py-0.5 text-[10px]"
                style={{
                  background: withAlpha(TASK_COLORS[sample.task] ?? "#666", 0.14),
                  color: TASK_COLORS[sample.task],
                }}
              >
                {taskDef?.label}
              </span>
            </div>

            <div className="mt-3.5">
              <Row label="Subject" value={sample.subject} />
              <Row label="Session" value={sample.session} />
              <Row label="Brain state" value={stateDef?.label ?? sample.state} mono={false} />
              <Row
                label="Transition weight"
                value={sample.transition > 0.02 ? pct(sample.transition) : "—"}
              />
            </div>

            {stateDef && (
              <p className="mt-3 border-l border-line pl-3 text-[11px] leading-relaxed text-ink-muted">
                {stateDef.description}
              </p>
            )}
          </div>

          {/* ---------------------------------------------------------- decode */}
          <div className="border-b border-line px-4 py-4">
            <SectionLabel>Decoder posterior</SectionLabel>
            <div className="mt-3 flex items-end justify-between gap-3">
              <div>
                <div
                  className="numeral text-[26px] font-medium leading-none tracking-tight"
                  style={{ color: confidenceColor(decode?.conf ?? sample.conf) }}
                >
                  {((decode?.conf ?? sample.conf) * 100).toFixed(1)}
                  <span className="text-[13px] text-ink-faint">%</span>
                </div>
                <div className="mt-1.5 text-2xs text-ink-faint">confidence</div>
              </div>
              <div className="text-right">
                <div className="numeral text-[13px] text-ink-secondary">
                  {((decode?.entropy ?? sample.entropy) * 100).toFixed(0)}%
                </div>
                <div className="text-2xs text-ink-faint">normalised entropy</div>
              </div>
            </div>

            <div className="mt-3 h-1.5 overflow-hidden rounded-full bg-white/[0.06]">
              <div
                className="h-full rounded-full transition-all duration-500"
                style={{
                  width: `${(decode?.conf ?? sample.conf) * 100}%`,
                  background: confidenceColor(decode?.conf ?? sample.conf),
                }}
              />
            </div>

            <div className="mt-3 flex items-center gap-2 text-[11px]">
              {(decode?.correct ?? sample.correct) ? (
                <span className="text-ink-muted">
                  Predicted{" "}
                  <span className="text-ink-secondary">
                    {data.states.find((s) => s.key === (decode?.pred ?? sample.pred))?.label}
                  </span>{" "}
                  — matches the label.
                </span>
              ) : (
                <span className="flex items-start gap-1.5 text-[--series-2]">
                  <AlertTriangle className="mt-[1px] h-3 w-3 shrink-0" />
                  <span>
                    Misclassified as{" "}
                    {data.states.find((s) => s.key === (decode?.pred ?? sample.pred))?.label}
                  </span>
                </span>
              )}
            </div>
          </div>

          {/* ----------------------------------------------------- fingerprint */}
          <div className="border-b border-line px-4 py-4">
            <SectionLabel>Latent fingerprint</SectionLabel>
            <p className="mb-3 mt-1.5 text-[11px] leading-relaxed text-ink-faint">
              Dimensions where this window deviates most from the corpus mean.
            </p>
            <Fingerprint dims={sample.dims} />
          </div>

          {/* ------------------------------------------------------- retrieval */}
          <div className="border-b border-line px-4 py-4">
            <SectionLabel
              action={
                <button
                  onClick={() => setCrossSubject((v) => !v)}
                  disabled={tier !== "live"}
                  title={
                    tier === "live"
                      ? "Exclude neighbours from the query subject"
                      : "Requires the backend for live FAISS search"
                  }
                  className={cn(
                    "rounded px-1.5 py-0.5 text-[10px] transition-colors disabled:opacity-40",
                    crossSubject
                      ? "bg-accent-dim text-accent-soft"
                      : "text-ink-faint hover:text-ink-secondary",
                  )}
                >
                  cross-subject
                </button>
              }
            >
              Nearest neural memory
            </SectionLabel>

            <div className="mt-3 space-y-[3px]">
              {searching && (
                <div className="flex items-center gap-2 py-2 text-[11px] text-ink-faint">
                  <Loader2 className="h-3 w-3 animate-spin" /> searching {data.meta.nSamples} vectors…
                </div>
              )}
              {neighbors.slice(0, 8).map((n, idx) => (
                <button
                  key={n.id}
                  onClick={() => select(n.id)}
                  className="group flex w-full items-center gap-2.5 rounded-md px-2 py-1.5 text-left transition-colors hover:bg-surface-2"
                >
                  <span className="numeral w-3 shrink-0 text-[10px] text-ink-faint">{idx + 1}</span>
                  <span
                    className="h-1.5 w-1.5 shrink-0 rounded-full"
                    style={{ background: TASK_COLORS[n.task] }}
                  />
                  <span className="min-w-0 flex-1">
                    <span className="block truncate text-[12px] text-ink-secondary group-hover:text-ink">
                      {n.subject} · {data.states.find((s) => s.key === n.state)?.label}
                    </span>
                    <span className="numeral block text-[10px] text-ink-faint">{n.id}</span>
                  </span>
                  <span className="flex shrink-0 items-center gap-1.5">
                    <span className="h-1 w-8 overflow-hidden rounded-full bg-white/[0.06]">
                      <span
                        className="block h-full rounded-full"
                        style={{
                          width: `${Math.max(4, n.similarity * 100)}%`,
                          background: ramp(DIVERGING.slice(2), n.similarity),
                        }}
                      />
                    </span>
                    <span className="numeral w-8 text-right text-[10px] text-ink-secondary">
                      {(n.similarity * 100).toFixed(0)}%
                    </span>
                  </span>
                </button>
              ))}
            </div>

            {liveHits && (
              <p className="mt-2.5 text-[10px] text-ink-faint">
                Live FAISS search over {data.meta.dim}-d vectors
                {crossSubject && ` · ${sample.subject} excluded`}
              </p>
            )}
          </div>

          {/* --------------------------------------------------- interpretation */}
          <div className="px-4 py-4">
            <SectionLabel>AI interpretation</SectionLabel>

            {!interpretation && (
              <>
                <p className="mb-3 mt-1.5 text-[11px] leading-relaxed text-ink-faint">
                  Summarise the {clusterIds.length}-window neighbourhood around this point:
                  composition, subject spread, discriminative dimensions and failure modes.
                </p>
                <Button
                  size="md"
                  variant="outline"
                  className="w-full"
                  onClick={() => interpret()}
                  disabled={interpreting}
                >
                  {interpreting ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Sparkles className="h-3.5 w-3.5" />
                  )}
                  Interpret this cluster
                </Button>
              </>
            )}

            <AnimatePresence>
              {interpretation && (
                <motion.div
                  initial={{ opacity: 0, y: 6 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ duration: 0.25 }}
                  className="mt-3 space-y-3.5"
                >
                  <div className="flex items-center gap-2">
                    <span
                      className={cn(
                        "rounded px-1.5 py-0.5 text-[10px]",
                        interpretation.source === "deterministic"
                          ? "bg-surface-3 text-ink-muted"
                          : "bg-accent-dim text-accent-soft",
                      )}
                    >
                      {interpretation.source === "deterministic"
                        ? "computed"
                        : `${interpretation.source} · ${interpretation.model}`}
                    </span>
                    {interpreting && <Loader2 className="h-3 w-3 animate-spin text-ink-faint" />}
                  </div>

                  <p className="text-[13px] font-medium leading-snug tracking-tight">
                    {interpretation.headline}
                  </p>
                  <p className="text-[12px] leading-relaxed text-ink-secondary">
                    {interpretation.interpretation}
                  </p>

                  {interpretation.evidence.length > 0 && (
                    <div>
                      <span className="eyebrow">Evidence</span>
                      <ul className="mt-1.5 space-y-1.5">
                        {interpretation.evidence.map((e, i) => (
                          <li key={i} className="flex gap-2 text-[11px] leading-relaxed text-ink-muted">
                            <span className="mt-[6px] h-[3px] w-[3px] shrink-0 rounded-full bg-ink-faint" />
                            <span>{e}</span>
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {interpretation.anomalies.length > 0 && (
                    <div>
                      <span className="eyebrow" style={{ color: "var(--series-2)" }}>
                        Anomalies
                      </span>
                      <ul className="mt-1.5 space-y-1.5">
                        {interpretation.anomalies.map((a, i) => (
                          <li key={i} className="flex gap-2 text-[11px] leading-relaxed text-ink-muted">
                            <AlertTriangle
                              className="mt-[2px] h-2.5 w-2.5 shrink-0"
                              style={{ color: "var(--series-2)" }}
                            />
                            <span>{a}</span>
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {interpretation.followups.length > 0 && (
                    <div>
                      <span className="eyebrow">Next</span>
                      <ul className="mt-1.5 space-y-1.5">
                        {interpretation.followups.map((f, i) => (
                          <li key={i} className="flex gap-2 text-[11px] leading-relaxed text-ink-muted">
                            <ArrowUpRight className="mt-[2px] h-2.5 w-2.5 shrink-0 text-ink-faint" />
                            <span>{f}</span>
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {stats && (
                    <div className="rounded-md border border-line bg-surface-2/50 p-2.5">
                      <div className="grid grid-cols-2 gap-x-3 gap-y-1">
                        <Row label="Windows" value={stats.n_selected} />
                        <Row label="Subjects" value={stats.n_subjects} />
                        <Row label="Purity" value={pct(stats.state_purity)} />
                        <Row label="Subject entropy" value={pct(stats.subject_entropy_ratio)} />
                      </div>
                    </div>
                  )}
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        </div>
      )}
    </aside>
  );
}
