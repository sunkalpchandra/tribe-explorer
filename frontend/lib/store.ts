"use client";

import { create } from "zustand";

import { apiStatus, explainSelection, loadDataset, type ApiTier } from "./api";
import { summariseSelection, templateInterpretation } from "./explain";
import type { ColorMode, Dataset, Interpretation, Sample, SelectionStats } from "./types";

interface Filters {
  tasks: Set<string>;
  states: Set<string>;
  subjects: Set<string>;
  confidence: [number, number];
  errorsOnly: boolean;
}

interface ExplorerState {
  data: Dataset | null;
  status: "idle" | "loading" | "ready" | "error";
  error: string | null;
  tier: ApiTier;
  tierDetail: string;

  representation: string;
  colorMode: ColorMode;
  projection: "umap" | "pca";
  showLinks: boolean;
  showTrails: boolean;

  selectedId: string | null;
  clusterIds: string[];
  hoveredId: string | null;
  focusRequest: { xyz: [number, number, number]; nonce: number } | null;

  filters: Filters;
  query: string;

  interpretation: Interpretation | null;
  stats: SelectionStats | null;
  interpreting: boolean;

  init: () => Promise<void>;
  select: (id: string | null, opts?: { focus?: boolean }) => void;
  hover: (id: string | null) => void;
  setCluster: (ids: string[]) => void;
  interpret: (ids?: string[]) => Promise<void>;
  setRepresentation: (rep: string) => void;
  setColorMode: (mode: ColorMode) => void;
  setProjection: (p: "umap" | "pca") => void;
  toggle: (kind: "tasks" | "states" | "subjects", key: string) => void;
  setAll: (kind: "tasks" | "states" | "subjects", keys: string[] | null) => void;
  setConfidence: (range: [number, number]) => void;
  setErrorsOnly: (v: boolean) => void;
  setQuery: (q: string) => void;
  setShowLinks: (v: boolean) => void;
  setShowTrails: (v: boolean) => void;
  reset: () => void;
}

const emptyFilters = (): Filters => ({
  tasks: new Set(),
  states: new Set(),
  subjects: new Set(),
  confidence: [0, 1],
  errorsOnly: false,
});

/**
 * The representation every view defaults to. Artifacts declare it, because the
 * synthetic corpus calls it `tribe_v2` and the real one `tribe_ea`; the
 * fallback to the first entry keeps an artifact that declares neither working.
 */
export function primaryRepresentation(data: Dataset): string {
  return data.meta.primaryRepresentation ?? data.representations[0]?.key ?? "tribe_v2";
}

/** The unaligned control, used wherever alignment is shown as a before/after. */
export function preRepresentation(data: Dataset): string {
  if (data.meta.preRepresentation) return data.meta.preRepresentation;
  const primary = primaryRepresentation(data);
  return (
    data.representations.find((r) => r.key !== primary && r.key.startsWith(primary.split("_")[0]))
      ?.key ??
    data.representations.find((r) => r.key !== primary)?.key ??
    primary
  );
}

export const useExplorer = create<ExplorerState>((set, get) => ({
  data: null,
  status: "idle",
  error: null,
  tier: "unknown",
  tierDetail: "",

  // Replaced by the artifact's own primary representation on load — the
  // synthetic and real corpora do not name theirs the same thing.
  representation: "tribe_v2",
  colorMode: "task",
  projection: "umap",
  showLinks: true,
  showTrails: false,

  selectedId: null,
  clusterIds: [],
  hoveredId: null,
  focusRequest: null,

  filters: emptyFilters(),
  query: "",

  interpretation: null,
  stats: null,
  interpreting: false,

  async init() {
    if (get().status === "loading" || get().status === "ready") return;
    set({ status: "loading", error: null });
    try {
      const data = await loadDataset();
      set({
        data,
        status: "ready",
        projection: data.meta.projection,
        representation: primaryRepresentation(data),
      });
      apiStatus().then(({ tier, detail }) => set({ tier, tierDetail: detail }));
    } catch (err) {
      set({ status: "error", error: err instanceof Error ? err.message : String(err) });
    }
  },

  select(id, opts) {
    const { data } = get();
    if (!id || !data) {
      set({ selectedId: null, clusterIds: [], interpretation: null, stats: null });
      return;
    }
    const sample = data.samples.find((s) => s.id === id) ?? null;
    if (!sample) return;
    set({
      selectedId: id,
      clusterIds: [id, ...sample.neighbors.map((n) => n.id)],
      focusRequest: opts?.focus === false ? get().focusRequest : { xyz: sample.xyz, nonce: Date.now() },
      interpretation: null,
      stats: null,
    });
  },

  hover(id) {
    if (get().hoveredId !== id) set({ hoveredId: id });
  },

  setCluster(ids) {
    set({ clusterIds: ids, interpretation: null, stats: null });
  },

  async interpret(ids) {
    const { data, clusterIds, representation } = get();
    if (!data) return;
    const target = ids ?? clusterIds;
    if (target.length === 0) return;

    set({ interpreting: true });
    const byId = new Map(data.samples.map((s) => [s.id, s]));
    const selection = target.map((id) => byId.get(id)).filter((s): s is Sample => !!s);

    // Optimistic: render the deterministic reading immediately, then upgrade
    // to the LLM answer if the backend has a key configured.
    const localStats = summariseSelection(data, selection, representation);
    set({ stats: localStats, interpretation: templateInterpretation(data, localStats) });

    const remote = await explainSelection({ ids: target, representation });
    if (remote && remote.interpretation.source !== "deterministic") {
      set({ stats: remote.stats, interpretation: remote.interpretation });
    }
    set({ interpreting: false });
  },

  setRepresentation(rep) {
    set({ representation: rep, interpretation: null, stats: null });
  },
  setColorMode(colorMode) {
    set({ colorMode });
  },
  setProjection(projection) {
    set({ projection });
  },

  toggle(kind, key) {
    const filters = get().filters;
    const next = new Set(filters[kind]);
    if (next.has(key)) next.delete(key);
    else next.add(key);
    set({ filters: { ...filters, [kind]: next } });
  },

  setAll(kind, keys) {
    const filters = get().filters;
    set({ filters: { ...filters, [kind]: new Set(keys ?? []) } });
  },

  setConfidence(confidence) {
    set({ filters: { ...get().filters, confidence } });
  },

  setErrorsOnly(errorsOnly) {
    set({ filters: { ...get().filters, errorsOnly } });
  },

  setQuery(query) {
    set({ query });
  },

  setShowLinks(showLinks) {
    set({ showLinks });
  },
  setShowTrails(showTrails) {
    set({ showTrails });
  },

  reset() {
    set({
      filters: emptyFilters(),
      query: "",
      selectedId: null,
      clusterIds: [],
      interpretation: null,
      stats: null,
    });
  },
}));

/** A sample passes when every *active* filter admits it. Empty set = no filter. */
export function passesFilters(
  s: Sample,
  filters: Filters,
  representation: string,
): boolean {
  if (filters.tasks.size && !filters.tasks.has(s.task)) return false;
  if (filters.states.size && !filters.states.has(s.state)) return false;
  if (filters.subjects.size && !filters.subjects.has(s.subject)) return false;
  const conf = s.decode[representation]?.conf ?? s.conf;
  if (conf < filters.confidence[0] || conf > filters.confidence[1]) return false;
  if (filters.errorsOnly && (s.decode[representation]?.correct ?? s.correct)) return false;
  return true;
}

export function useFilteredSamples(): Sample[] {
  const data = useExplorer((s) => s.data);
  const filters = useExplorer((s) => s.filters);
  const representation = useExplorer((s) => s.representation);
  if (!data) return [];
  return data.samples.filter((s) => passesFilters(s, filters, representation));
}
