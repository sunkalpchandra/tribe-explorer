/**
 * Client-side selection statistics and interpretation.
 *
 * This mirrors `backend/app/tribe/explain.py` so the Explorer says the same
 * things with or without a backend. The difference is the substrate: the
 * backend works on the full 768-d vectors, this works on the 32-d PCA codes
 * shipped with every sample (which preserve the neighbourhood structure these
 * statistics depend on) and on the per-sample top-dimension z-scores.
 *
 * When the backend is reachable the Explorer prefers it — an LLM interpretation
 * is strictly richer. This path guarantees the panel is never empty.
 */

import type { Dataset, Interpretation, Sample, SelectionStats } from "./types";
import { cosine } from "./utils";

function centroid(vectors: number[][]): number[] {
  const out = new Array(vectors[0]?.length ?? 0).fill(0);
  for (const v of vectors) for (let i = 0; i < v.length; i++) out[i] += v[i];
  return out.map((v) => v / Math.max(1, vectors.length));
}

function entropy(counts: number[]): number {
  const total = counts.reduce((a, b) => a + b, 0) || 1;
  const h = -counts.reduce((acc, c) => {
    const p = c / total;
    return p > 0 ? acc + p * Math.log(p) : acc;
  }, 0);
  // A single-category selection yields -0, which formats as "-0%". Normalise it.
  return h === 0 ? 0 : h;
}

function tally(values: string[]): Record<string, number> {
  return values.reduce<Record<string, number>>((acc, v) => {
    acc[v] = (acc[v] ?? 0) + 1;
    return acc;
  }, {});
}

export function summariseSelection(
  data: Dataset,
  selection: Sample[],
  representation?: string,
): SelectionStats {
  const rep = representation ?? data.meta.primaryRepresentation ?? data.representations[0].key;
  const stateDefs = new Map(data.states.map((s) => [s.key, s]));
  const taskDefs = new Map(data.tasks.map((t) => [t.key, t]));

  const stateCounts = tally(selection.map((s) => s.state));
  const taskCounts = tally(selection.map((s) => s.task));
  const subjectCounts = tally(selection.map((s) => s.subject));

  const [domState, domStateN] = Object.entries(stateCounts).sort((a, b) => b[1] - a[1])[0];
  const [domTask, domTaskN] = Object.entries(taskCounts).sort((a, b) => b[1] - a[1])[0];

  const subjEnt = entropy(Object.values(subjectCounts));
  const subjEntMax = Math.log(Math.max(2, data.subjects.length));

  const conf = selection.map((s) => s.decode[rep]?.conf ?? s.conf);
  const ent = selection.map((s) => s.decode[rep]?.entropy ?? s.entropy);
  const correct = selection.map((s) =>
    (s.decode[rep]?.correct ?? s.correct) ? 1 : 0,
  );
  const mean = (a: number[]) => a.reduce((x, y) => x + y, 0) / Math.max(1, a.length);

  // Dimension attribution: mean z-score across the selection, over the raw
  // latent dimensions each sample reports as its own extremes.
  const dimSums = new Map<number, { sum: number; n: number }>();
  for (const s of selection) {
    for (const { d, z } of s.dims) {
      const rec = dimSums.get(d) ?? { sum: 0, n: 0 };
      rec.sum += z;
      rec.n += 1;
      dimSums.set(d, rec);
    }
  }
  const topDims = [...dimSums.entries()]
    .map(([dim, { sum, n }]) => ({ dim, d: Number((sum / n).toFixed(2)), support: n }))
    .filter((x) => x.support >= Math.max(2, selection.length * 0.25))
    .sort((a, b) => Math.abs(b.d) - Math.abs(a.d))
    .slice(0, 6)
    .map(({ dim, d }) => ({ dim, d }));

  // Geometry in the 32-d code space.
  const selCodes = selection.map((s) => s.code);
  const c = centroid(selCodes);
  const compactness = 1 - mean(selCodes.map((v) => cosine(v, c)));

  const chosen = new Set(selection.map((s) => s.id));
  const rivals = data.states
    .filter((st) => st.key !== domState)
    .map((st) => {
      const rows = data.samples.filter((s) => s.state === st.key && !chosen.has(s.id));
      if (rows.length < 5) return null;
      return { state: st.key, sim: Number(cosine(c, centroid(rows.map((r) => r.code))).toFixed(4)) };
    })
    .filter((x): x is { state: string; sim: number } => x !== null)
    .sort((a, b) => b.sim - a.sim)
    .slice(0, 3);

  const corpusCentroid = centroid(data.samples.map((s) => s.code));
  const corpusCompactness =
    1 - mean(data.samples.map((s) => cosine(s.code, corpusCentroid)));

  const worst = [...selection]
    .sort(
      (a, b) =>
        (a.decode[rep]?.conf ?? a.conf) - (b.decode[rep]?.conf ?? b.conf),
    )
    .slice(0, 3);

  return {
    representation: rep,
    n_selected: selection.length,
    n_total: data.samples.length,
    state_counts: stateCounts,
    task_counts: taskCounts,
    subject_counts: subjectCounts,
    n_subjects: Object.keys(subjectCounts).length,
    dominant_state: domState,
    dominant_state_label: stateDefs.get(domState)?.label ?? domState,
    state_purity: domStateN / selection.length,
    dominant_task: domTask,
    dominant_task_label: taskDefs.get(domTask)?.label ?? domTask,
    task_purity: domTaskN / selection.length,
    subject_entropy: subjEnt,
    subject_entropy_max: subjEntMax,
    subject_entropy_ratio: subjEnt / subjEntMax,
    mean_confidence: mean(conf),
    min_confidence: Math.min(...conf),
    mean_entropy: mean(ent),
    accuracy: mean(correct),
    mean_transition_weight: mean(selection.map((s) => s.transition)),
    top_dimensions: topDims,
    nearest_other_states: rivals,
    compactness,
    corpus_compactness: corpusCompactness,
    state_description: stateDefs.get(domState)?.description ?? "",
    task_description: taskDefs.get(domTask)?.description ?? "",
    low_confidence_examples: worst.map((s) => ({
      id: s.id,
      subject: s.subject,
      state: s.state,
      conf: s.decode[rep]?.conf ?? s.conf,
      pred: s.decode[rep]?.pred ?? s.pred,
    })),
  };
}

export function templateInterpretation(
  data: Dataset,
  st: SelectionStats,
): Interpretation {
  const label = (key: string) => data.states.find((s) => s.key === key)?.label ?? key;
  const p = (v: number) => `${Math.round(v * 100)}%`;
  const subjects = Object.entries(st.subject_counts)
    .sort((a, b) => b[1] - a[1])
    .map(([k]) => k);

  const core =
    st.state_purity >= 0.75
      ? `This region is a coherent ${st.dominant_state_label} cluster: ${p(
          st.state_purity,
        )} of the ${st.n_selected} selected windows carry that label.`
      : st.task_purity >= 0.75
        ? `This region encodes ${st.dominant_task_label} at the task level (${p(
            st.task_purity,
          )} of ${st.n_selected} windows) but does not resolve a single brain state — ${
            st.dominant_state_label
          } is only ${p(st.state_purity)} of it.`
        : `This is a mixed region rather than a cluster: ${st.n_selected} windows spanning ${
            Object.keys(st.state_counts).length
          } brain states with no majority label (${st.dominant_state_label} leads at ${p(
            st.state_purity,
          )}).`;

  const invariance =
    st.subject_entropy_ratio >= 0.75
      ? `Subjects are spread near-uniformly across it (${st.n_subjects} subjects, ${p(
          st.subject_entropy_ratio,
        )} of maximum entropy) — the signature of subject-invariant encoding: the representation is grouping these windows by what the brain is doing, not by whose brain it is.`
      : st.subject_entropy_ratio >= 0.45
        ? `Subject coverage is partial (${st.n_subjects} subjects at ${p(
            st.subject_entropy_ratio,
          )} of maximum entropy); the cluster is shared but leans toward ${subjects
            .slice(0, 3)
            .join(", ")}.`
        : `Subject coverage is narrow (${st.n_subjects} subjects, ${p(
            st.subject_entropy_ratio,
          )} of maximum entropy, dominated by ${subjects[0]}). Treat this as a possibly subject-specific pocket rather than a shared latent state.`;

  const physiology = st.state_description.replace(/\.$/, "");
  const interpretation = physiology
    ? `${core} ${invariance} Neurophysiologically this is the signature of ${
        physiology.charAt(0).toLowerCase() + physiology.slice(1)
      } — consistent with the geometry, though the projection alone cannot establish the generator.`
    : `${core} ${invariance}`;

  const evidence = [
    `${st.n_selected}/${st.n_total} windows selected; label purity ${p(st.state_purity)} for ${st.dominant_state_label}.`,
    `${st.n_subjects} subjects present; subject entropy ${p(st.subject_entropy_ratio)} of maximum.`,
    `Mean decoder confidence ${st.mean_confidence.toFixed(2)} with normalised entropy ${st.mean_entropy.toFixed(
      2,
    )}; prototype accuracy ${p(st.accuracy)}.`,
  ];
  if (st.top_dimensions.length) {
    evidence.push(
      `Most discriminative latent dimensions: ${st.top_dimensions
        .slice(0, 3)
        .map((d) => `d${d.dim} (z=${d.d >= 0 ? "+" : ""}${d.d.toFixed(2)})`)
        .join(", ")}.`,
    );
  }
  evidence.push(
    `Selection sits ${st.compactness.toFixed(3)} mean cosine distance from its own centroid vs ${st.corpus_compactness.toFixed(
      3,
    )} for the corpus as a whole.`,
  );
  if (st.nearest_other_states[0]) {
    evidence.push(
      `Nearest competing state centroid is ${label(st.nearest_other_states[0].state)} at cosine ${st.nearest_other_states[0].sim.toFixed(
        2,
      )}.`,
    );
  }

  const anomalies: string[] = [];
  if (st.mean_confidence < 0.7) {
    anomalies.push(
      `Low mean confidence (${st.mean_confidence.toFixed(
        2,
      )}) — this region sits near a decision boundary rather than inside a well-formed basin.`,
    );
  }
  if (st.mean_transition_weight > 0.25) {
    anomalies.push(
      `${p(
        st.mean_transition_weight,
      )} average transition weight: much of this selection is state-boundary windows, not steady-state activity.`,
    );
  }
  if (st.nearest_other_states[0] && st.nearest_other_states[0].sim > 0.6) {
    anomalies.push(
      `Heavy overlap with ${label(st.nearest_other_states[0].state)} (cosine ${st.nearest_other_states[0].sim.toFixed(
        2,
      )}); the two manifolds are not linearly separable here.`,
    );
  }
  for (const ex of st.low_confidence_examples.slice(0, 2)) {
    if (ex.conf >= 0.55) continue;
    anomalies.push(
      ex.pred !== ex.state
        ? `${ex.id} (${ex.subject}) is labelled ${label(ex.state)} but decoded as ${label(
            ex.pred,
          )} at ${ex.conf.toFixed(2)}.`
        : `${ex.id} (${ex.subject}) decodes to the right state but at only ${ex.conf.toFixed(
            2,
          )} — the posterior is nearly flat there.`,
    );
  }

  // A real corpus has no adversarial head and no attention maps to inspect, so
  // the suggested next steps have to point at things that exist.
  const synthetic = data.meta.synthetic;
  const followups = [
    synthetic
      ? "Switch the Subject Alignment view to the pre-alignment representation to see how much of this structure the adversarial head is responsible for."
      : "Switch the Subject Alignment view to the pre-alignment representation to see how much of this structure survives without per-subject whitening.",
    `Open the Timeline for ${subjects[0]} and check whether these windows are temporally contiguous or scattered across the session.`,
  ];
  if (st.nearest_other_states[0]) {
    followups.push(
      `Inspect the ${synthetic ? "attention maps" : "band topographies"} for ${label(
        st.nearest_other_states[0].state,
      )} to see whether the overlap is spatial or purely temporal.`,
    );
  }

  return {
    headline: `${st.dominant_state_label} · ${p(st.state_purity)} pure · ${st.n_subjects} subjects`,
    interpretation,
    evidence,
    anomalies,
    followups,
    source: "deterministic",
    model: null,
  };
}
