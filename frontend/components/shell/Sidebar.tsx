"use client";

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

import { useExplorer } from "@/lib/store";
import { cn } from "@/lib/utils";

const NAV = [
  { href: "/explorer", label: "Latent Space", icon: Boxes, key: "1" },
  { href: "/explorer/timeline", label: "Timeline", icon: Waves, key: "2" },
  { href: "/explorer/alignment", label: "Subject Alignment", icon: GitCompare, key: "3" },
  { href: "/explorer/attention", label: "Attention", icon: Radio, key: "4" },
  { href: "/explorer/comparison", label: "Model Comparison", icon: Layers, key: "5" },
  { href: "/explorer/experiments", label: "Experiments", icon: FlaskConical, key: "6" },
];

export default function Sidebar() {
  const pathname = usePathname();
  const data = useExplorer((s) => s.data);
  const tier = useExplorer((s) => s.tier);
  const tierDetail = useExplorer((s) => s.tierDetail);

  return (
    <aside className="flex h-full w-[216px] shrink-0 flex-col border-r border-line bg-surface-1/50">
      <Link
        href="/"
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
        <div>
          <div className="eyebrow">Checkpoint</div>
          <div className="mt-1.5 flex items-baseline gap-2">
            <span className="text-[13px] font-medium">TRIBE v2</span>
            <span className="numeral text-2xs text-ink-faint">214M</span>
          </div>
          <div className="numeral mt-0.5 text-2xs text-ink-faint">
            {data ? `${data.meta.nSamples.toLocaleString()} × ${data.meta.dim}-d` : "loading…"}
          </div>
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
