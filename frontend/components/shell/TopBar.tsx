"use client";

import { usePathname } from "next/navigation";
import { Search } from "lucide-react";

import { useExplorer, useFilteredSamples } from "@/lib/store";
import { cn } from "@/lib/utils";

/**
 * Titles are per route, but four of the captions only hold for one corpus —
 * there is no adversarial head, no encoder layer and no training run behind a
 * real recording. Each entry therefore carries both readings and the header
 * picks the true one.
 */
const TITLES: Record<string, { title: string; real?: string; caption: string; realCaption?: string }> =
  {
    "/explorer": {
      title: "Latent Space",
      caption: "TRIBE v2 · 768-d encoder output, projected to three dimensions",
      realCaption: "Riemannian tangent-space features, projected to three dimensions",
    },
    "/explorer/timeline": {
      title: "Neural Timeline",
      caption: "A recording as a latent trajectory through decoder state space",
    },
    "/explorer/alignment": {
      title: "Subject Alignment",
      caption: "How much subject identity survives the adversarial head",
      realCaption: "How much subject identity survives per-subject whitening",
    },
    "/explorer/attention": {
      title: "Attention",
      real: "Spectral Maps",
      caption: "Per-head spatial and temporal read-out across 12 encoder layers",
      realCaption: "Measured band power per state, contrasted against the corpus mean",
    },
    "/explorer/comparison": {
      title: "Model Comparison",
      caption: "TRIBE v2 against its ablations and two published baselines",
      realCaption: "Aligned features against the unaligned control and two baselines",
    },
    "/explorer/experiments": {
      title: "Experiments",
      real: "Ablations",
      caption: "The training runs behind the recipe",
      realCaption: "Pipeline configurations that were built and scored, not trained",
    },
  };

export default function TopBar() {
  const pathname = usePathname();
  const entry = TITLES[pathname] ?? TITLES["/explorer"];
  const data = useExplorer((s) => s.data);
  const filtered = useFilteredSamples();
  const total = data?.samples.length ?? 0;
  const isFiltered = filtered.length !== total;
  const synthetic = data?.meta.synthetic ?? true;
  const meta = {
    title: (synthetic ? entry.title : entry.real ?? entry.title),
    caption: (synthetic ? entry.caption : entry.realCaption ?? entry.caption),
  };

  return (
    <header className="flex h-[52px] shrink-0 items-center gap-5 border-b border-line bg-surface-1/40 px-5 backdrop-blur-xl">
      <div className="min-w-0">
        <h1 className="truncate text-[13px] font-medium tracking-tight">{meta.title}</h1>
        <p className="truncate text-2xs text-ink-faint">{meta.caption}</p>
      </div>

      <div className="ml-auto flex items-center gap-4">
        <div className="hidden items-center gap-1.5 text-2xs md:flex">
          <span className={cn("numeral", isFiltered ? "text-ink" : "text-ink-secondary")}>
            {filtered.length.toLocaleString()}
          </span>
          <span className="text-ink-faint">/ {total.toLocaleString()} windows</span>
          {isFiltered && (
            <span className="ml-1 rounded-full bg-accent-dim px-1.5 py-0.5 text-[10px] text-accent-soft">
              filtered
            </span>
          )}
        </div>

        <button
          onClick={() =>
            window.dispatchEvent(
              new KeyboardEvent("keydown", { key: "k", metaKey: true, bubbles: true }),
            )
          }
          className="focus-ring flex h-7 items-center gap-2 rounded-md border border-line bg-surface-2 px-2.5
                     text-[12px] text-ink-faint transition-colors hover:border-line-strong hover:text-ink-secondary"
        >
          <Search className="h-3 w-3" />
          <span className="hidden sm:inline">Search</span>
          <span className="kbd ml-1">⌘K</span>
        </button>
      </div>
    </header>
  );
}
