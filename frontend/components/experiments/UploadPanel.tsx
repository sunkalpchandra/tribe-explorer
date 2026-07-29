"use client";

import { useRef, useState } from "react";
import { Check, Loader2, Upload } from "lucide-react";

import { Button, SectionLabel } from "@/components/ui/primitives";
import { uploadEmbeddings } from "@/lib/api";
import { useExplorer } from "@/lib/store";
import { cn } from "@/lib/utils";

/** Bring-your-own-embeddings: the same pipeline, on the researcher's matrix. */
export default function UploadPanel() {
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
