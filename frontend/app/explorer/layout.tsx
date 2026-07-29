"use client";

import { useEffect } from "react";
import { AlertCircle, Loader2 } from "lucide-react";

import CommandPalette from "@/components/shell/CommandPalette";
import ContextPanel from "@/components/shell/ContextPanel";
import Sidebar from "@/components/shell/Sidebar";
import TopBar from "@/components/shell/TopBar";
import { useExplorer } from "@/lib/store";

export default function ExplorerLayout({ children }: { children: React.ReactNode }) {
  const init = useExplorer((s) => s.init);
  const status = useExplorer((s) => s.status);
  const error = useExplorer((s) => s.error);

  useEffect(() => {
    void init();
  }, [init]);

  return (
    <div className="flex h-screen overflow-hidden bg-surface-0">
      <Sidebar />

      <div className="flex min-w-0 flex-1 flex-col">
        <TopBar />
        <main className="relative min-h-0 flex-1 overflow-hidden">
          {status === "loading" && (
            <div className="absolute inset-0 z-10 flex items-center justify-center gap-2.5 bg-surface-0">
              <Loader2 className="h-3.5 w-3.5 animate-spin text-ink-faint" />
              <span className="text-[12px] text-ink-faint">Loading latent corpus…</span>
            </div>
          )}
          {status === "error" && (
            <div className="absolute inset-0 z-10 flex items-center justify-center bg-surface-0 px-8">
              <div className="max-w-[46ch] text-center">
                <AlertCircle className="mx-auto h-4 w-4 text-[--series-2]" />
                <p className="mt-3 text-[13px] text-ink">Could not load the corpus.</p>
                <p className="mt-1.5 text-[12px] leading-relaxed text-ink-faint">{error}</p>
                <p className="mt-3 text-[11px] leading-relaxed text-ink-faint">
                  Generate it with{" "}
                  <code className="numeral text-ink-muted">
                    python backend/scripts/generate_dataset.py
                  </code>
                  , which writes the artifact into{" "}
                  <code className="numeral text-ink-muted">frontend/public/data</code>.
                </p>
              </div>
            </div>
          )}
          {status === "ready" && children}
        </main>
      </div>

      <ContextPanel />
      <CommandPalette />
    </div>
  );
}
