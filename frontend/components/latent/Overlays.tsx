"use client";

import { useEffect, useState } from "react";

import { SEQUENTIAL, TASK_COLORS, stateColor, subjectColor } from "@/lib/colors";
import { useExplorer, useFilteredSamples } from "@/lib/store";
import { cn } from "@/lib/utils";

/** Cursor-following read-out for the hovered point. */
export function HoverCard() {
  const data = useExplorer((s) => s.data);
  const hoveredId = useExplorer((s) => s.hoveredId);
  const representation = useExplorer((s) => s.representation);
  const [pos, setPos] = useState<{ x: number; y: number } | null>(null);

  useEffect(() => {
    const onMove = (e: MouseEvent) => setPos({ x: e.clientX, y: e.clientY });
    window.addEventListener("mousemove", onMove);
    return () => window.removeEventListener("mousemove", onMove);
  }, []);

  const sample = data?.samples.find((s) => s.id === hoveredId);
  if (!sample || !pos || !data) return null;

  const state = data.states.find((s) => s.key === sample.state);
  const decode = sample.decode[representation];
  const flipX = pos.x > window.innerWidth - 280;
  const flipY = pos.y > window.innerHeight - 150;

  return (
    <div
      className="pointer-events-none fixed z-40"
      style={{
        left: pos.x + (flipX ? -14 : 14),
        top: pos.y + (flipY ? -14 : 14),
        transform: `translate(${flipX ? "-100%" : "0"}, ${flipY ? "-100%" : "0"})`,
      }}
    >
      <div className="panel min-w-[196px] px-3 py-2.5">
        <div className="flex items-center gap-2">
          <span
            className="h-1.5 w-1.5 rounded-full"
            style={{ background: TASK_COLORS[sample.task] }}
          />
          <span className="numeral text-[11px] text-ink">{sample.id}</span>
        </div>
        <div className="mt-2 space-y-[3px] text-[11px]">
          <div className="flex justify-between gap-4">
            <span className="text-ink-faint">State</span>
            <span className="text-ink-secondary">{state?.label}</span>
          </div>
          <div className="flex justify-between gap-4">
            <span className="text-ink-faint">Subject</span>
            <span className="numeral text-ink-secondary">{sample.subject}</span>
          </div>
          <div className="flex justify-between gap-4">
            <span className="text-ink-faint">t</span>
            <span className="numeral text-ink-secondary">{sample.t.toFixed(1)}s</span>
          </div>
          <div className="flex justify-between gap-4">
            <span className="text-ink-faint">Confidence</span>
            <span className="numeral text-ink-secondary">
              {((decode?.conf ?? sample.conf) * 100).toFixed(0)}%
            </span>
          </div>
          {!(decode?.correct ?? sample.correct) && (
            <div className="pt-0.5 text-[10px]" style={{ color: "var(--series-2)" }}>
              misclassified as{" "}
              {data.states.find((s) => s.key === (decode?.pred ?? sample.pred))?.label}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

/** Legend — always present, because identity must never be colour-alone. */
export function Legend() {
  const data = useExplorer((s) => s.data)!;
  const colorMode = useExplorer((s) => s.colorMode);
  const filters = useExplorer((s) => s.filters);
  const toggle = useExplorer((s) => s.toggle);

  return (
    <div className="pointer-events-auto absolute bottom-4 left-4 z-10">
      <div className="panel px-3.5 py-3">
        {colorMode === "task" && (
          <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
            {data.tasks.map((t) => (
              <button
                key={t.key}
                onClick={() => toggle("tasks", t.key)}
                className="group flex items-center gap-2"
                title={t.description}
              >
                <span
                  className="h-2 w-2 rounded-full transition-opacity"
                  style={{
                    background: TASK_COLORS[t.key],
                    opacity: filters.tasks.size === 0 || filters.tasks.has(t.key) ? 1 : 0.25,
                  }}
                />
                <span className="text-[11px] text-ink-secondary transition-colors group-hover:text-ink">
                  {t.label}
                </span>
              </button>
            ))}
          </div>
        )}

        {colorMode === "state" && (
          <div className="grid grid-cols-3 gap-x-4 gap-y-1.5">
            {data.tasks.map((t) => (
              <div key={t.key}>
                <div className="eyebrow mb-1">{t.label}</div>
                {t.states.map((key, i) => {
                  const st = data.states.find((s) => s.key === key);
                  return (
                    <div key={key} className="flex items-center gap-1.5 py-[1px]">
                      <span
                        className="h-1.5 w-1.5 rounded-full"
                        style={{ background: stateColor(key, t.key, i) }}
                      />
                      <span className="text-[10px] text-ink-muted">{st?.label}</span>
                    </div>
                  );
                })}
              </div>
            ))}
          </div>
        )}

        {colorMode === "subject" && (
          <div>
            <div className="eyebrow mb-1.5">Subject index</div>
            <div className="flex items-center gap-2">
              <span className="numeral text-[10px] text-ink-faint">S01</span>
              <div className="flex h-2 w-[168px] overflow-hidden rounded-full">
                {data.subjects.map((s, i) => (
                  <span
                    key={s}
                    className="flex-1"
                    style={{ background: subjectColor(i, data.subjects.length) }}
                  />
                ))}
              </div>
              <span className="numeral text-[10px] text-ink-faint">
                S{data.subjects.length.toString().padStart(2, "0")}
              </span>
            </div>
            <p className="mt-1.5 max-w-[220px] text-[10px] leading-relaxed text-ink-faint">
              An index ramp, not a categorical scale — twenty identities cannot be told apart
              by hue. Select a subject to isolate it.
            </p>
          </div>
        )}

        {colorMode === "confidence" && (
          <div>
            <div className="eyebrow mb-1.5">TRIBE confidence</div>
            <div className="flex items-center gap-2">
              <span className="numeral text-[10px] text-ink-faint">0.15</span>
              <div
                className="h-2 w-[168px] rounded-full"
                style={{ background: `linear-gradient(90deg, ${SEQUENTIAL.join(",")})` }}
              />
              <span className="numeral text-[10px] text-ink-faint">1.00</span>
            </div>
          </div>
        )}

        {colorMode === "error" && (
          <div className="flex items-center gap-4">
            <div className="flex items-center gap-2">
              <span className="h-2 w-2 rounded-full" style={{ background: "#d95926" }} />
              <span className="text-[11px] text-ink-secondary">Misclassified</span>
            </div>
            <div className="flex items-center gap-2">
              <span className="h-2 w-2 rounded-full" style={{ background: "#2a3340" }} />
              <span className="text-[11px] text-ink-muted">Correct</span>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

/** Bottom-right corpus read-out: what is on screen right now. */
export function SceneStats() {
  const data = useExplorer((s) => s.data)!;
  const filtered = useFilteredSamples();
  const representation = useExplorer((s) => s.representation);
  const projection = useExplorer((s) => s.projection);

  const meanConf =
    filtered.reduce((a, s) => a + (s.decode[representation]?.conf ?? s.conf), 0) /
    Math.max(1, filtered.length);
  const errors = filtered.filter(
    (s) => !(s.decode[representation]?.correct ?? s.correct),
  ).length;
  const subjects = new Set(filtered.map((s) => s.subject)).size;

  return (
    <div className="pointer-events-none absolute bottom-4 right-4 z-10">
      <div className="panel px-3.5 py-3">
        <div className="flex items-center gap-5">
          {[
            { label: "windows", value: filtered.length.toLocaleString() },
            { label: "subjects", value: subjects },
            { label: "mean conf", value: meanConf.toFixed(2) },
            { label: "errors", value: errors },
          ].map((s) => (
            <div key={s.label}>
              <div className="numeral text-[13px] text-ink">{s.value}</div>
              <div className="text-[10px] text-ink-faint">{s.label}</div>
            </div>
          ))}
        </div>
        <div className={cn("mt-2 border-t border-line pt-2 text-[10px] text-ink-faint")}>
          {projection.toUpperCase()} · {data.meta.dim}-d → 3-d · seed {data.meta.seed}
        </div>
      </div>
    </div>
  );
}
