"use client";

import { AnimatePresence, motion } from "framer-motion";
import { useRouter } from "next/navigation";
import { useEffect, useMemo, useRef, useState } from "react";
import { CornerDownLeft, Search } from "lucide-react";

import { TASK_COLORS } from "@/lib/colors";
import { useExplorer } from "@/lib/store";
import { cn } from "@/lib/utils";

interface Item {
  id: string;
  label: string;
  hint?: string;
  group: string;
  color?: string;
  run: () => void;
}

/**
 * ⌘K. Navigation, colour modes, filters and — the part that matters — direct
 * lookup of any sample by id or subject, which is how you get back to a window
 * you saw ten minutes ago.
 */
export default function CommandPalette() {
  const router = useRouter();
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [cursor, setCursor] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const listRef = useRef<HTMLDivElement>(null);

  const data = useExplorer((s) => s.data);
  const select = useExplorer((s) => s.select);
  const setColorMode = useExplorer((s) => s.setColorMode);
  const setAll = useExplorer((s) => s.setAll);
  const reset = useExplorer((s) => s.reset);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setOpen((v) => !v);
        return;
      }
      if (e.key === "Escape") setOpen(false);

      const target = e.target as HTMLElement | null;
      const typing =
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.isContentEditable);
      if (typing || e.metaKey || e.ctrlKey || e.altKey) return;

      const routes: Record<string, string> = {
        "1": "/explorer",
        "2": "/explorer/timeline",
        "3": "/explorer/alignment",
        "4": "/explorer/attention",
        "5": "/explorer/comparison",
        "6": "/explorer/experiments",
      };
      if (routes[e.key]) router.push(routes[e.key]);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [router]);

  useEffect(() => {
    if (open) {
      setQuery("");
      setCursor(0);
      requestAnimationFrame(() => inputRef.current?.focus());
    }
  }, [open]);

  const items = useMemo<Item[]>(() => {
    const base: Item[] = [
      { id: "nav-latent", label: "Latent Space", hint: "1", group: "Go to", run: () => router.push("/explorer") },
      { id: "nav-time", label: "Neural Timeline", hint: "2", group: "Go to", run: () => router.push("/explorer/timeline") },
      { id: "nav-align", label: "Subject Alignment", hint: "3", group: "Go to", run: () => router.push("/explorer/alignment") },
      { id: "nav-attn", label: "Attention", hint: "4", group: "Go to", run: () => router.push("/explorer/attention") },
      { id: "nav-cmp", label: "Model Comparison", hint: "5", group: "Go to", run: () => router.push("/explorer/comparison") },
      { id: "nav-exp", label: "Experiments", hint: "6", group: "Go to", run: () => router.push("/explorer/experiments") },
      { id: "color-task", label: "Colour by task", group: "View", run: () => setColorMode("task") },
      { id: "color-state", label: "Colour by brain state", group: "View", run: () => setColorMode("state") },
      { id: "color-subject", label: "Colour by subject", group: "View", run: () => setColorMode("subject") },
      { id: "color-conf", label: "Colour by TRIBE confidence", group: "View", run: () => setColorMode("confidence") },
      { id: "color-err", label: "Colour by decoding error", group: "View", run: () => setColorMode("error") },
      { id: "reset", label: "Clear all filters and selection", group: "View", run: () => reset() },
    ];

    if (data) {
      for (const task of data.tasks) {
        base.push({
          id: `filter-${task.key}`,
          label: `Isolate ${task.label}`,
          group: "Filter",
          color: TASK_COLORS[task.key],
          run: () => {
            setAll("tasks", [task.key]);
            router.push("/explorer");
          },
        });
      }
      for (const subject of data.subjects) {
        base.push({
          id: `subject-${subject}`,
          label: `Isolate subject ${subject}`,
          group: "Filter",
          run: () => {
            setAll("subjects", [subject]);
            router.push("/explorer");
          },
        });
      }
      const q = query.trim().toUpperCase();
      if (q.length >= 2) {
        for (const s of data.samples) {
          if (!s.id.toUpperCase().includes(q)) continue;
          base.push({
            id: `sample-${s.id}`,
            label: s.id,
            hint: `${s.subject} · ${s.state} · ${s.t.toFixed(0)}s`,
            group: "Samples",
            color: TASK_COLORS[s.task],
            run: () => {
              router.push("/explorer");
              select(s.id);
            },
          });
          if (base.length > 220) break;
        }
      }
    }
    return base;
  }, [data, query, router, select, setAll, setColorMode, reset]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return items.filter((i) => i.group !== "Samples").slice(0, 40);
    return items
      .filter(
        (i) =>
          i.label.toLowerCase().includes(q) ||
          i.group.toLowerCase().includes(q) ||
          i.hint?.toLowerCase().includes(q),
      )
      .slice(0, 60);
  }, [items, query]);

  useEffect(() => setCursor(0), [query]);

  useEffect(() => {
    listRef.current
      ?.querySelector(`[data-index="${cursor}"]`)
      ?.scrollIntoView({ block: "nearest" });
  }, [cursor]);

  const groups = useMemo(() => {
    const out = new Map<string, Item[]>();
    filtered.forEach((i) => out.set(i.group, [...(out.get(i.group) ?? []), i]));
    return [...out.entries()];
  }, [filtered]);

  let flatIndex = -1;

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          className="fixed inset-0 z-50 flex items-start justify-center pt-[16vh]"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.14 }}
        >
          <div
            className="absolute inset-0 bg-black/65 backdrop-blur-[2px]"
            onClick={() => setOpen(false)}
          />
          <motion.div
            initial={{ opacity: 0, y: -8, scale: 0.985 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: -6, scale: 0.99 }}
            transition={{ duration: 0.16, ease: [0.16, 1, 0.3, 1] }}
            className="panel relative w-[560px] max-w-[92vw] overflow-hidden"
          >
            <div className="flex items-center gap-2.5 border-b border-line px-4">
              <Search className="h-3.5 w-3.5 shrink-0 text-ink-faint" />
              <input
                ref={inputRef}
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "ArrowDown") {
                    e.preventDefault();
                    setCursor((c) => Math.min(filtered.length - 1, c + 1));
                  } else if (e.key === "ArrowUp") {
                    e.preventDefault();
                    setCursor((c) => Math.max(0, c - 1));
                  } else if (e.key === "Enter") {
                    e.preventDefault();
                    filtered[cursor]?.run();
                    setOpen(false);
                  }
                }}
                placeholder="Search views, filters, or a sample id (e.g. S04_R01_W020)…"
                className="h-11 w-full bg-transparent text-[13px] text-ink outline-none placeholder:text-ink-faint"
              />
              <span className="kbd shrink-0">esc</span>
            </div>

            <div ref={listRef} className="max-h-[46vh] overflow-y-auto p-1.5">
              {groups.length === 0 && (
                <p className="px-3 py-8 text-center text-[12px] text-ink-faint">No matches.</p>
              )}
              {groups.map(([group, groupItems]) => (
                <div key={group} className="mb-1">
                  <div className="px-2.5 py-1.5">
                    <span className="eyebrow">{group}</span>
                  </div>
                  {groupItems.map((item) => {
                    flatIndex += 1;
                    const idx = flatIndex;
                    return (
                      <button
                        key={item.id}
                        data-index={idx}
                        onMouseEnter={() => setCursor(idx)}
                        onClick={() => {
                          item.run();
                          setOpen(false);
                        }}
                        className={cn(
                          "flex w-full items-center gap-2.5 rounded-md px-2.5 py-1.5 text-left text-[13px] transition-colors",
                          idx === cursor ? "bg-surface-3 text-ink" : "text-ink-secondary",
                        )}
                      >
                        {item.color && (
                          <span
                            className="h-1.5 w-1.5 shrink-0 rounded-full"
                            style={{ background: item.color }}
                          />
                        )}
                        <span className="truncate">{item.label}</span>
                        {item.hint && (
                          <span className="numeral ml-auto shrink-0 text-2xs text-ink-faint">
                            {item.hint}
                          </span>
                        )}
                        {idx === cursor && (
                          <CornerDownLeft className="h-3 w-3 shrink-0 text-ink-faint" />
                        )}
                      </button>
                    );
                  })}
                </div>
              ))}
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
