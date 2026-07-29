"use client";

import { useState } from "react";
import { ChevronDown, RotateCcw } from "lucide-react";

import { TASK_COLORS, stateColor, subjectColor } from "@/lib/colors";
import { useExplorer, useFilteredSamples } from "@/lib/store";
import type { ColorMode } from "@/lib/types";
import { Button, Chip, SectionLabel, Slider, Switch } from "@/components/ui/primitives";
import { cn } from "@/lib/utils";

const COLOR_MODES: { key: ColorMode; label: string }[] = [
  { key: "task", label: "Task" },
  { key: "state", label: "State" },
  { key: "subject", label: "Subject" },
  { key: "confidence", label: "Confidence" },
  { key: "error", label: "Errors" },
];

function Segmented<T extends string>({
  options,
  value,
  onChange,
}: {
  options: { key: T; label: string }[];
  value: T;
  onChange: (v: T) => void;
}) {
  return (
    <div className="flex gap-0.5 rounded-md border border-line bg-surface-2/60 p-0.5">
      {options.map((o) => (
        <button
          key={o.key}
          onClick={() => onChange(o.key)}
          className={cn(
            "focus-ring flex-1 rounded-[5px] px-2 py-1 text-[11px] transition-colors",
            value === o.key
              ? "bg-surface-4 text-ink shadow-[0_1px_0_0_rgba(255,255,255,0.05)_inset]"
              : "text-ink-muted hover:text-ink-secondary",
          )}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

export default function ControlRail() {
  const data = useExplorer((s) => s.data)!;
  const colorMode = useExplorer((s) => s.colorMode);
  const setColorMode = useExplorer((s) => s.setColorMode);
  const projection = useExplorer((s) => s.projection);
  const setProjection = useExplorer((s) => s.setProjection);
  const filters = useExplorer((s) => s.filters);
  const toggle = useExplorer((s) => s.toggle);
  const setAll = useExplorer((s) => s.setAll);
  const setConfidence = useExplorer((s) => s.setConfidence);
  const setErrorsOnly = useExplorer((s) => s.setErrorsOnly);
  const showLinks = useExplorer((s) => s.showLinks);
  const setShowLinks = useExplorer((s) => s.setShowLinks);
  const representation = useExplorer((s) => s.representation);
  const setRepresentation = useExplorer((s) => s.setRepresentation);
  const reset = useExplorer((s) => s.reset);
  const filtered = useFilteredSamples();

  const [openSubjects, setOpenSubjects] = useState(false);

  const counts = new Map<string, number>();
  for (const s of filtered) {
    counts.set(s.task, (counts.get(s.task) ?? 0) + 1);
    counts.set(s.state, (counts.get(s.state) ?? 0) + 1);
  }

  const dirty =
    filters.tasks.size > 0 ||
    filters.states.size > 0 ||
    filters.subjects.size > 0 ||
    filters.errorsOnly ||
    filters.confidence[0] > 0;

  return (
    <div className="pointer-events-auto absolute left-4 top-4 z-10 w-[268px]">
      <div className="panel max-h-[calc(100vh-140px)] overflow-y-auto p-3.5">
        <SectionLabel
          action={
            dirty ? (
              <button
                onClick={reset}
                className="flex items-center gap-1 text-[10px] text-ink-faint transition-colors hover:text-ink"
              >
                <RotateCcw className="h-2.5 w-2.5" />
                reset
              </button>
            ) : undefined
          }
        >
          Colour by
        </SectionLabel>
        <div className="mt-2">
          <Segmented options={COLOR_MODES.slice(0, 3)} value={colorMode} onChange={setColorMode} />
          <div className="mt-1">
            <Segmented
              options={COLOR_MODES.slice(3)}
              value={colorMode}
              onChange={setColorMode}
            />
          </div>
        </div>

        <div className="mt-4">
          <SectionLabel>Representation</SectionLabel>
          <select
            value={representation}
            onChange={(e) => setRepresentation(e.target.value)}
            className="focus-ring mt-2 h-7 w-full rounded-md border border-line bg-surface-2 px-2 text-[11px] text-ink-secondary"
          >
            {data.representations.map((r) => (
              <option key={r.key} value={r.key} className="bg-surface-2">
                {r.label} · {r.dim}-d
              </option>
            ))}
          </select>
          <p className="mt-1.5 text-[10px] leading-relaxed text-ink-faint">
            Confidence, errors and retrieval follow this choice. Point positions always show
            the TRIBE v2 projection.
          </p>
        </div>

        <div className="mt-4">
          <SectionLabel>Projection</SectionLabel>
          <div className="mt-2">
            <Segmented
              options={[
                { key: "umap" as const, label: "UMAP" },
                { key: "pca" as const, label: "PCA" },
              ]}
              value={projection}
              onChange={setProjection}
            />
          </div>
          <p className="mt-1.5 text-[10px] leading-relaxed text-ink-faint">
            {projection === "umap"
              ? "Neighbourhood-preserving; distances between clusters are not metric."
              : `Linear; first three components hold ${(
                  data.meta.pcaExplainedVariance.slice(0, 3).reduce((a, b) => a + b, 0) * 100
                ).toFixed(0)}% of variance.`}
          </p>
        </div>

        <div className="mt-4 border-t border-line pt-3.5">
          <SectionLabel>Tasks</SectionLabel>
          <div className="mt-2 flex flex-wrap gap-1.5">
            {data.tasks.map((t) => (
              <Chip
                key={t.key}
                label={t.label}
                color={TASK_COLORS[t.key]}
                count={counts.get(t.key) ?? 0}
                active={filters.tasks.size === 0 || filters.tasks.has(t.key)}
                onClick={() => toggle("tasks", t.key)}
              />
            ))}
          </div>
        </div>

        <div className="mt-3.5">
          <SectionLabel>Brain states</SectionLabel>
          <div className="mt-2 flex flex-wrap gap-1.5">
            {data.states.map((s) => {
              const task = data.tasks.find((t) => t.key === s.task);
              const idx = task ? task.states.indexOf(s.key) : 0;
              return (
                <Chip
                  key={s.key}
                  label={s.label}
                  color={stateColor(s.key, s.task, Math.max(0, idx))}
                  count={counts.get(s.key) ?? 0}
                  active={filters.states.size === 0 || filters.states.has(s.key)}
                  onClick={() => toggle("states", s.key)}
                  title={s.description}
                />
              );
            })}
          </div>
        </div>

        <div className="mt-3.5">
          <button
            onClick={() => setOpenSubjects((v) => !v)}
            className="flex w-full items-center justify-between"
          >
            <span className="eyebrow">
              Subjects{filters.subjects.size > 0 && ` · ${filters.subjects.size}`}
            </span>
            <ChevronDown
              className={cn(
                "h-3 w-3 text-ink-faint transition-transform",
                openSubjects && "rotate-180",
              )}
            />
          </button>
          {openSubjects && (
            <div className="mt-2">
              <div className="grid grid-cols-5 gap-1">
                {data.subjects.map((s, i) => {
                  const active = filters.subjects.size === 0 || filters.subjects.has(s);
                  return (
                    <button
                      key={s}
                      onClick={() => toggle("subjects", s)}
                      className={cn(
                        "focus-ring numeral rounded border px-1 py-1 text-[10px] transition-colors",
                        active
                          ? "border-line-strong text-ink-secondary"
                          : "border-line text-ink-faint",
                      )}
                      style={
                        active
                          ? { borderColor: subjectColor(i, data.subjects.length) + "55" }
                          : undefined
                      }
                    >
                      {s.replace("S", "")}
                    </button>
                  );
                })}
              </div>
              {filters.subjects.size > 0 && (
                <Button
                  variant="ghost"
                  className="mt-1.5 w-full"
                  onClick={() => setAll("subjects", null)}
                >
                  Show all subjects
                </Button>
              )}
            </div>
          )}
        </div>

        <div className="mt-4 border-t border-line pt-3.5">
          <div className="flex items-center justify-between">
            <span className="eyebrow">Min confidence</span>
            <span className="numeral text-[11px] text-ink-secondary">
              {filters.confidence[0].toFixed(2)}
            </span>
          </div>
          <div className="mt-2.5">
            <Slider
              ariaLabel="Minimum decoder confidence"
              value={filters.confidence[0]}
              min={0}
              max={0.99}
              step={0.01}
              onChange={(v) => setConfidence([v, filters.confidence[1]])}
            />
          </div>
        </div>

        <div className="mt-3 space-y-1 border-t border-line pt-3">
          <Switch
            label="Misclassified only"
            checked={filters.errorsOnly}
            onChange={setErrorsOnly}
          />
          <Switch label="Similarity links" checked={showLinks} onChange={setShowLinks} />
        </div>
      </div>
    </div>
  );
}
