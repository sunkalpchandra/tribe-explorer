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

const STATIC_DATASET = "/data/tribe_demo.json";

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
    liveProbe = withTimeout(fetch(`${API_URL}/api/health`), 1200)
      .then((r) => r.ok)
      .catch(() => false);
  }
  return liveProbe;
}

export async function apiStatus(): Promise<{ tier: ApiTier; detail: string }> {
  try {
    const res = await withTimeout(fetch(`${API_URL}/api/health`), 1500);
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
    cachedDataset = fetch(STATIC_DATASET)
      .then((r) => {
        if (!r.ok) throw new Error(`static artifact ${r.status}`);
        return r.json() as Promise<Dataset>;
      })
      .catch(async () => {
        const r = await fetch(`${API_URL}/api/dataset`);
        if (!r.ok) throw new Error(`dataset unavailable (${r.status})`);
        return (await r.json()) as Dataset;
      });
  }
  return cachedDataset;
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
          representation: params.representation ?? "tribe_v2",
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
          representation: params.representation ?? "tribe_v2",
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
