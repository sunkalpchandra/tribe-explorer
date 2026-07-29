"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  Boxes,
  FlaskConical,
  GitCompare,
  Layers,
  Radio,
  Waves,
} from "lucide-react";

import { currentDataset, datasetAvailable, datasetHref, type DatasetKey } from "@/lib/api";
import { useExplorer } from "@/lib/store";
import { cn } from "@/lib/utils";

/**
 * Two view names depend on which corpus is loaded, because the views genuinely
 * differ: a synthetic corpus has attention maps and a training ledger, and a
 * real one has measured topographies and a pipeline sweep. Relabelling them is
 * the cheapest way to stop the nav promising something the page cannot deliver.
 */
function nav(synthetic: boolean) {
  return [
    { href: "/explorer", label: "Latent Space", icon: Boxes, key: "1" },
    { href: "/explorer/timeline", label: "Timeline", icon: Waves, key: "2" },
    { href: "/explorer/alignment", label: "Subject Alignment", icon: GitCompare, key: "3" },
    {
      href: "/explorer/attention",
      label: synthetic ? "Attention" : "Spectral Maps",
      icon: Radio,
      key: "4",
    },
    { href: "/explorer/comparison", label: "Model Comparison", icon: Layers, key: "5" },
    {
      href: "/explorer/experiments",
      label: synthetic ? "Experiments" : "Ablations",
      icon: FlaskConical,
      key: "6",
    },
  ];
}

const CORPORA: { key: DatasetKey; short: string; hint: string }[] = [
  { key: "demo", short: "Synthetic", hint: "TRIBE v2 simulated corpus" },
  { key: "real", short: "Real EEG", hint: "PhysioNet / MOABB recordings" },
];

/**
 * Switching corpus replaces every id, label and embedding in the store, so it
 * is a navigation rather than a state change — a plain link, and the URL stays
 * shareable.
 */
function CorpusSwitcher({ pathname }: { pathname: string }) {
  // The route is statically prerendered, so the server has no query string and
  // marks `demo` active. Reading the real value in an effect forces a re-render
  // after hydration — computing it during render leaves React showing the
  // server's markup, which highlighted the wrong corpus.
  const [active, setActive] = useState<DatasetKey>("demo");
  const [ready, setReady] = useState<Record<string, boolean>>({ demo: true, real: true });
  const status = useExplorer((s) => s.status);

  useEffect(() => {
    setActive(currentDataset());
  }, []);

  useEffect(() => {
    // Only the *other* corpora need probing: the active one is demonstrably
    // available, since the app is rendering it. Waiting for the artifact to
    // finish loading also keeps this HEAD off the same URL the store is
    // currently downloading — racing a GET and a HEAD for one multi-megabyte
    // file gets the HEAD cancelled by the browser.
    if (status !== "ready" && status !== "error") return;
    let cancelled = false;
    const others = CORPORA.filter((c) => c.key !== active);
    Promise.all(others.map((c) => datasetAvailable(c.key))).then((flags) => {
      if (cancelled) return;
      setReady((prev) => ({
        ...prev,
        [active]: status === "ready",
        ...Object.fromEntries(others.map((c, i) => [c.key, flags[i]])),
      }));
    });
    return () => {
      cancelled = true;
    };
  }, [active, status]);

  return (
    <div>
      <div className="eyebrow">Corpus</div>
      <div className="mt-1.5 flex gap-1 rounded-md border border-line bg-surface-2/50 p-0.5">
        {CORPORA.map((c) => {
          const on = c.key === active;
          const available = ready[c.key] !== false;
          if (!available) {
            return (
              <span
                key={c.key}
                title={
                  "Not built yet — run: cd backend && python scripts/generate_real_dataset.py"
                }
                className="flex-1 cursor-not-allowed rounded-[4px] px-2 py-1 text-center text-[11px] text-ink-faint/50"
              >
                {c.short}
              </span>
            );
          }
          return (
            // Deliberately an <a>, not a <Link>: see datasetHref. A soft
            // navigation would leave the previous corpus loaded.
            <a
              key={c.key}
              href={datasetHref(c.key, pathname)}
              title={c.hint}
              className={cn(
                "focus-ring flex-1 rounded-[4px] px-2 py-1 text-center text-[11px] transition-colors",
                on ? "bg-surface-3 text-ink" : "text-ink-secondary hover:bg-surface-2 hover:text-ink",
              )}
            >
              {c.short}
            </a>
          );
        })}
      </div>
    </div>
  );
}

export default function Sidebar() {
  const pathname = usePathname();
  const data = useExplorer((s) => s.data);
  const tier = useExplorer((s) => s.tier);
  const tierDetail = useExplorer((s) => s.tierDetail);
  const synthetic = data?.meta.synthetic ?? true;
  const NAV = nav(synthetic);

  return (
    <aside className="flex h-full w-[216px] shrink-0 flex-col border-r border-line bg-surface-1/50">
      <Link
        href="/"
        // A static export under a basePath has no RSC payload at `<base>.txt`,
        // so prefetching the landing route only produces a 404 in the console.
        prefetch={false}
        className="flex h-[52px] shrink-0 items-center gap-2.5 border-b border-line px-4 transition-colors hover:bg-surface-2/40"
      >
        <div className="relative h-3.5 w-3.5">
          <span className="absolute inset-0 rounded-[3px] border border-accent/60" />
          <span className="absolute inset-[3px] rounded-[1px] bg-accent/70" />
        </div>
        <span className="text-[13px] font-medium tracking-tight">TRIBE Explorer</span>
      </Link>

      <nav className="flex-1 overflow-y-auto px-2 py-3">
        <div className="mb-1.5 px-2">
          <span className="eyebrow">Views</span>
        </div>
        {NAV.map(({ href, label, icon: Icon, key }) => {
          const active = pathname === href;
          return (
            <Link
              key={href}
              href={href}
              className={cn(
                "group relative flex h-8 items-center gap-2.5 rounded-md px-2 text-[13px] transition-colors",
                active
                  ? "bg-surface-3 text-ink"
                  : "text-ink-secondary hover:bg-surface-2/70 hover:text-ink",
              )}
            >
              {active && (
                <span className="absolute -left-2 top-1/2 h-4 w-[2px] -translate-y-1/2 rounded-full bg-accent" />
              )}
              <Icon
                className={cn(
                  "h-[13px] w-[13px] shrink-0 transition-colors",
                  active ? "text-accent-soft" : "text-ink-faint group-hover:text-ink-secondary",
                )}
              />
              <span className="truncate">{label}</span>
              <span className="kbd ml-auto opacity-0 transition-opacity group-hover:opacity-100">
                {key}
              </span>
            </Link>
          );
        })}
      </nav>

      <div className="shrink-0 space-y-3 border-t border-line px-4 py-4">
        <CorpusSwitcher pathname={pathname} />

        <div>
          <div className="eyebrow">{synthetic ? "Checkpoint" : "Recordings"}</div>
          <div className="mt-1.5 flex items-baseline gap-2">
            <span className="truncate text-[13px] font-medium" title={data?.meta.model}>
              {synthetic ? "TRIBE v2" : (data?.meta.dataset?.key ?? "real EEG")}
            </span>
            <span className="numeral shrink-0 text-2xs text-ink-faint">
              {synthetic ? "214M" : `${data?.meta.nSubjects ?? "—"} subj`}
            </span>
          </div>
          <div className="numeral mt-0.5 text-2xs text-ink-faint">
            {data ? `${data.meta.nSamples.toLocaleString()} × ${data.meta.dim}-d` : "loading…"}
          </div>
          {!synthetic && data?.meta.dataset && (
            <div className="mt-1 text-2xs leading-snug text-ink-faint/80">
              {data.meta.dataset.citation}
            </div>
          )}
        </div>

        <div className="flex items-center gap-2">
          <span
            className={cn(
              "relative flex h-1.5 w-1.5 shrink-0 rounded-full",
              tier === "live" ? "bg-[--series-3]" : "bg-ink-faint",
            )}
          >
            {tier === "live" && (
              <span className="absolute inset-0 animate-pulse-ring rounded-full bg-[--series-3]" />
            )}
          </span>
          <span className="truncate text-2xs text-ink-faint" title={tierDetail}>
            {tier === "live" ? "API connected" : "Static artifact"}
          </span>
        </div>
      </div>
    </aside>
  );
}
