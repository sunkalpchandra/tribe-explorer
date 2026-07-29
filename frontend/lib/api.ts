/**
 * Data access with a deliberate two-tier design.
 *
 * The Explorer ships a precomputed artifact in `public/data`, so every view
 * works with no backend at all — which is what makes the demo a link you can
 * send someone. When the FastAPI service *is* reachable it takes over for the
 * things that genuinely need it: live FAISS retrieval over the full 768-d
 * vectors, statistics for arbitrary selections, and LLM interpretations.
 *
 * Nothing silently degrades: `apiStatus()` reports which tier is in play and
 * the UI says so.
 */

import type { Dataset, Interpretation, SelectionStats } from "./types";

export const API_URL =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") ?? "http://127.0.0.1:8000";

/**
 * Which corpus to show. `demo` is the synthetic one and always exists; `real`
 * is built from PhysioNet or MOABB recordings by
 * `backend/scripts/generate_real_dataset.py` and may legitimately be absent.
 *
 * Selection is by URL (`?dataset=real`) so a particular corpus is a shareable
 * link, falling back to the build-time default. It is read once at module load
 * rather than reactively: switching corpora replaces every id, label and
 * embedding in the store, so it is a navigation, not a state change.
 */
export type DatasetKey = "demo" | "real";

export const STATIC_FILES: Record<DatasetKey, string> = {
  demo: "/data/tribe_demo.json",
  real: "/data/tribe_real.json",
};

const DEFAULT_DATASET = ((process.env.NEXT_PUBLIC_DATASET as DatasetKey) ?? "demo") as DatasetKey;

export function currentDataset(): DatasetKey {
  if (typeof window === "undefined") return DEFAULT_DATASET;
  const q = new URLSearchParams(window.location.search).get("dataset");
  return q === "real" || q === "demo" ? q : DEFAULT_DATASET;
}

/** Href for the same page against a different corpus. */
export function datasetHref(key: DatasetKey, pathname: string): string {
  return key === "demo" ? pathname : `${pathname}?dataset=${key}`;
}

export type ApiTier = "live" | "static" | "unknown";

let cachedDataset: Promise<Dataset> | null = null;
let liveProbe: Promise<boolean> | null = null;

async function withTimeout<T>(p: Promise<T>, ms: number): Promise<T> {
  return Promise.race([
    p,
    new Promise<T>((_, reject) => setTimeout(() => reject(new Error("timeout")), ms)),
  ]);
}

export async function isLive(): Promise<boolean> {
  if (!liveProbe) {
    liveProbe = withTimeout(fetch(`${API_URL}/api/health?dataset=${currentDataset()}`), 1200)
      .then((r) => r.ok)
      .catch(() => false);
  }
  return liveProbe;
}

export async function apiStatus(): Promise<{ tier: ApiTier; detail: string }> {
  try {
    const res = await withTimeout(
      fetch(`${API_URL}/api/health?dataset=${currentDataset()}`),
      1500,
    );
    if (!res.ok) throw new Error(String(res.status));
    const body = await res.json();
    const providers = body.providers ?? {};
    const llm = providers.openai ? "OpenAI" : providers.anthropic ? "Anthropic" : "none";
    return {
      tier: "live",
      detail: `${body.retrieval ?? "numpy"} retrieval · LLM: ${llm}`,
    };
  } catch {
    return { tier: "static", detail: "precomputed artifact · no backend" };
  }
}

/** The dataset itself is identical on both tiers; prefer whichever answers. */
export function loadDataset(): Promise<Dataset> {
  if (!cachedDataset) {
    const key = currentDataset();
    cachedDataset = fetch(STATIC_FILES[key])
      .then((r) => {
        if (!r.ok) throw new Error(`static artifact ${r.status}`);
        return r.json() as Promise<Dataset>;
      })
      .catch(async () => {
        const r = await fetch(`${API_URL}/api/dataset?dataset=${key}`);
        if (!r.ok) {
          throw new Error(
            key === "real"
              ? "The real-recording corpus has not been built yet. Run: " +
                "cd backend && python scripts/generate_real_dataset.py"
              : `dataset unavailable (${r.status})`,
          );
        }
        return (await r.json()) as Dataset;
      });
  }
  return cachedDataset;
}

/**
 * Whether a corpus can be shown at all. The static bundle is checked first
 * because that is the tier the frontend prefers, and a HEAD request avoids
 * pulling several megabytes just to learn that a file exists.
 */
export async function datasetAvailable(key: DatasetKey): Promise<boolean> {
  try {
    const res = await withTimeout(fetch(STATIC_FILES[key], { method: "HEAD" }), 2000);
    if (res.ok) return true;
  } catch {
    /* fall through to the API */
  }
  try {
    const res = await withTimeout(fetch(`${API_URL}/api/health?dataset=${key}`), 1500);
    if (!res.ok) return false;
    return (await res.json()).status === "ok";
  } catch {
    return false;
  }
}

/** Which corpora the backend can serve. Null when there is no backend. */
export async function listDatasets(): Promise<
  { key: string; ready: boolean; label?: string; synthetic?: boolean }[] | null
> {
  if (!(await isLive())) return null;
  try {
    const res = await withTimeout(fetch(`${API_URL}/api/datasets`), 2000);
    if (!res.ok) return null;
    return (await res.json()).datasets ?? null;
  } catch {
    return null;
  }
}

export interface SearchHit {
  id: string;
  similarity: number;
  subject: string;
  task: string;
  state: string;
  t: number;
  conf: number;
  i: number;
}

/** Live FAISS search; callers fall back to the precomputed neighbour lists. */
export async function searchNeighbors(params: {
  id?: string;
  ids?: string[];
  k?: number;
  representation?: string;
  excludeSubject?: boolean;
}): Promise<{ results: SearchHit[]; backend: string; excludedSubjects: string[] } | null> {
  if (!(await isLive())) return null;
  try {
    const res = await withTimeout(
      fetch(`${API_URL}/api/search`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          id: params.id,
          ids: params.ids,
          k: params.k ?? 12,
          representation: params.representation,
          dataset: currentDataset(),
          exclude_subject: params.excludeSubject ?? false,
        }),
      }),
      5000,
    );
    if (!res.ok) return null;
    return await res.json();
  } catch {
    return null;
  }
}

export async function explainSelection(params: {
  ids: string[];
  representation?: string;
}): Promise<{ stats: SelectionStats; interpretation: Interpretation } | null> {
  if (!(await isLive())) return null;
  try {
    const res = await withTimeout(
      fetch(`${API_URL}/api/explain`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          ids: params.ids,
          representation: params.representation,
          dataset: currentDataset(),
        }),
      }),
      60_000,
    );
    if (!res.ok) return null;
    return await res.json();
  } catch {
    return null;
  }
}

export async function uploadEmbeddings(
  file: File,
  labels?: File | null,
): Promise<Record<string, unknown>> {
  const form = new FormData();
  form.append("file", file);
  if (labels) form.append("labels", labels);
  const res = await fetch(`${API_URL}/api/upload`, { method: "POST", body: form });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(detail || `upload failed (${res.status})`);
  }
  return res.json();
}
