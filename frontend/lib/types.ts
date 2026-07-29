/**
 * Shapes of the artifact, produced either by `generate_dataset.py` (synthetic)
 * or `generate_real_dataset.py` (PhysioNet / MOABB recordings).
 *
 * The two share every field that is a computation over embeddings, and differ
 * only where the honest answer differs: a synthetic corpus has `attention` and
 * `experiments` because there is a model behind it, and a real one has
 * `spectral` and `sweep` because there is not. `meta.synthetic` says which, and
 * the four blocks are optional so that TypeScript makes the branch mandatory
 * rather than optional.
 */

export interface DatasetSource {
  key: string;
  name: string;
  citation: string;
  url: string;
  channels: number;
  notes: string;
}

export interface Meta {
  model: string;
  modelLongName: string;
  generatedAt: string;
  seed: number;
  nSamples: number;
  dim: number;
  nSubjects: number;
  sfreq: number;
  windowSec: number;
  hopSec: number;
  projection: "umap" | "pca";
  retrieval: "faiss" | "numpy";
  pcaExplainedVariance: number[];
  synthetic: boolean;
  /** Which representation the views default to. Older artifacts omit it. */
  primaryRepresentation?: string;
  /** The unaligned control the alignment view compares against. */
  preRepresentation?: string;
  /** Present only on real corpora. */
  dataset?: DatasetSource;
}

export interface TaskDef {
  key: string;
  label: string;
  accent: string;
  description: string;
  states: string[];
}

export interface StateDef {
  key: string;
  label: string;
  task: string;
  description: string;
  baseConf: number;
}

export interface RepresentationDef {
  key: string;
  label: string;
  dim: number;
  short: string;
  description: string;
}

export interface Neighbor {
  id: string;
  sim: number;
}

export interface DecodeResult {
  conf: number;
  entropy: number;
  correct: boolean;
  pred: string;
}

export interface Sample {
  id: string;
  i: number;
  subject: string;
  session: string;
  task: string;
  state: string;
  t: number;
  w: number;
  block: number;
  transition: number;
  quality: number;
  xyz: [number, number, number];
  xyzPca: [number, number, number];
  xy: [number, number];
  xyPre: [number, number];
  conf: number;
  entropy: number;
  pred: string;
  correct: boolean;
  code: number[];
  dims: { d: number; z: number }[];
  neighbors: Neighbor[];
  decode: Record<string, DecodeResult>;
}

export interface SessionDef {
  id: string;
  subject: string;
  samples: number[];
}

export type MetricKey =
  | "state_silhouette"
  | "subject_silhouette"
  | "subject_decodability"
  | "loso_state_accuracy"
  | "within_subject_accuracy"
  | "compactness"
  | "retrieval_at_10"
  | "cross_subject_retrieval"
  | "effective_dim"
  | "ece";

export interface Metrics {
  byRepresentation: Record<string, Record<string, number>>;
  labels: Record<string, string>;
  higherIsBetter: Record<string, boolean>;
  units: Record<string, string>;
  confusion: { order: string[]; matrix: number[][] };
  reliability: { bin: number; n: number; acc: number | null; conf: number | null }[];
}

export interface AttentionHead {
  head: number;
  role: string;
  note: string;
  spatial_by_layer: number[][];
  temporal: number[];
  entropy: number;
}

export interface Attention {
  channels: string[];
  montage: Record<string, [number, number]>;
  n_layers: number;
  n_heads: number;
  n_time_tokens: number;
  window_sec: number;
  head_roles: { head: number; role: string; note: string }[];
  states: Record<string, { heads: AttentionHead[] }>;
  ablation: Record<
    string,
    { base_acc: number; heads: { head: number; role: string; delta_acc: number; acc: number }[] }
  >;
}

export interface ExperimentRun {
  id: string;
  name: string;
  status: "shipped" | "ablation" | "baseline";
  tag: string;
  params_m: number;
  layers: number;
  width: number;
  steps: number;
  gpu_hours: number;
  hours_data: number;
  subjects_train: number;
  objective: string;
  final_loso: number;
  delta_vs_base: number;
  note: string;
  curve: { step: number; loso: number; loss: number }[];
}

export interface Scaling {
  axis: string;
  points: { subjects: number; loso: number; ci: number }[];
}

export interface Experiments {
  runs: ExperimentRun[];
  scaling: Scaling;
}

/* ---------------------------------------------------------------- real data */

export interface BandDef {
  key: string;
  label: string;
  lo: number;
  hi: number;
  note: string;
}

export interface StateBand {
  key: string;
  /** Per channel, 0..1, where 0.5 is no change against the corpus mean. */
  spatial: number[];
  /** The same quantity in dB, unclamped — what the read-out actually shows. */
  db: number[];
  /** Half-range of the shared colour scale for this band, in dB. */
  scale: number;
  temporal: number[];
  /** Largest contrast in either direction — often a suppression. */
  peakChannel: string;
  peakDb: number;
  /** Strongest enhancement against the corpus mean. */
  maxChannel: string;
  maxDb: number;
  /** Strongest suppression — for sensorimotor mu, this is the effect. */
  minChannel: string;
  minDb: number;
}

export interface RegionAblation {
  key: string;
  label: string;
  channels: string[];
  nChannels: number;
  acc: number;
  deltaAcc: number;
}

export interface Spectral {
  channels: string[];
  montage: Record<string, [number, number]>;
  sfreq: number;
  windowSec: number;
  nTimeBins: number;
  bands: BandDef[];
  states: Record<string, { n: number; bands: StateBand[] }>;
  ablation: Record<string, { baseAcc: number; regions: RegionAblation[] }>;
}

export interface SweepRun {
  id: string;
  name: string;
  status: "shipped" | "ablation" | "baseline";
  tag: string;
  note: string;
  dim: number;
  loso: number;
  losoStd: number;
  deltaVsPrimary: number;
  seconds: number;
}

export interface Sweep {
  runs: SweepRun[];
  scaling: Scaling;
  note: string;
}

export interface Dataset {
  meta: Meta;
  tasks: TaskDef[];
  states: StateDef[];
  representations: RepresentationDef[];
  subjects: string[];
  samples: Sample[];
  sessions: SessionDef[];
  metrics: Metrics;
  alignment: { subjects: string[]; aligned: number[][]; pre: number[][] };
  stateDimensions: Record<string, { dim: number; d: number }[]>;
  comparisonProjections: Record<string, [number, number, number][]>;
  /** Synthetic corpora only — there is no transformer behind a real recording. */
  attention?: Attention;
  /** Synthetic corpora only — nothing was trained for a real recording. */
  experiments?: Experiments;
  /** Real corpora only: measured band topographies and region ablation. */
  spectral?: Spectral;
  /** Real corpora only: pipeline ablations that were actually run. */
  sweep?: Sweep;
}

export interface Interpretation {
  headline: string;
  interpretation: string;
  evidence: string[];
  anomalies: string[];
  followups: string[];
  source: "openai" | "anthropic" | "deterministic";
  model: string | null;
}

export interface SelectionStats {
  representation: string;
  n_selected: number;
  n_total: number;
  state_counts: Record<string, number>;
  task_counts: Record<string, number>;
  subject_counts: Record<string, number>;
  n_subjects: number;
  dominant_state: string;
  dominant_state_label: string;
  state_purity: number;
  dominant_task: string;
  dominant_task_label: string;
  task_purity: number;
  subject_entropy: number;
  subject_entropy_max: number;
  subject_entropy_ratio: number;
  mean_confidence: number;
  min_confidence: number;
  mean_entropy: number;
  accuracy: number;
  mean_transition_weight: number;
  top_dimensions: { dim: number; d: number }[];
  nearest_other_states: { state: string; label?: string; sim: number }[];
  compactness: number;
  corpus_compactness: number;
  state_description: string;
  task_description: string;
  synthetic?: boolean;
  low_confidence_examples: {
    id: string;
    subject: string;
    state: string;
    state_label?: string;
    conf: number;
    pred: string;
    pred_label?: string;
  }[];
}

export type ColorMode = "task" | "state" | "subject" | "confidence" | "error";
