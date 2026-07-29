"use client";

import dynamic from "next/dynamic";

import ControlRail from "@/components/latent/ControlRail";
import { HoverCard, Legend, SceneStats } from "@/components/latent/Overlays";

const LatentScene = dynamic(() => import("@/components/latent/LatentScene"), {
  ssr: false,
  loading: () => (
    <div className="absolute inset-0 flex items-center justify-center">
      <span className="text-[12px] text-ink-faint">Initialising WebGL scene…</span>
    </div>
  ),
});

export default function LatentSpacePage() {
  return (
    <div className="relative h-full w-full">
      <LatentScene />

      {/* Vignette keeps the point field legible against the floating panels. */}
      <div className="pointer-events-none absolute inset-0 bg-[radial-gradient(ellipse_at_center,transparent_62%,rgba(8,8,11,0.6)_100%)]" />

      <div className="pointer-events-none absolute inset-0">
        <ControlRail />
        <Legend />
        <SceneStats />
      </div>

      <HoverCard />
    </div>
  );
}
