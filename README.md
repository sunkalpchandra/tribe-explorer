# TRIBE Explorer

**Visual analytics for the latent representations of neural foundation models.**

TRIBE Explorer is an interpretability workbench for **TRIBE v2** — *Temporal Reasoning &
Inference for Dynamic Embedded Neural Translation* — a foundation model that encodes raw
EEG into a 768-dimensional latent space. It answers the questions you actually have about
a representation you did not train yourself: what did it learn, how are subjects
represented, where is it uncertain, and how does any of that change over time.

It runs on **two corpora**, switchable in the sidebar:

- **Synthetic** (default) — a generative simulator of TRIBE v2's latent geometry.
- **Real EEG** — recordings from [PhysioNet](#real-recordings-physionet-and-moabb) and
  [MOABB](#real-recordings-physionet-and-moabb), encoded by a reproducible
  signal-processing pipeline. Same views, same metrics, real numbers.

Every view works on either, and the app always says which one you are looking at.

![Latent Space](docs/screenshots/latent-space.png)

---

## Contents

- [Why this exists](#why-this-exists)
- [Quickstart](#quickstart)
- [Architecture](#architecture)
- [The four areas](#the-four-areas)
- [The demo corpus](#the-demo-corpus-and-what-is-real-about-it)
- [Real recordings: PhysioNet and MOABB](#real-recordings-physionet-and-moabb)
- [Metrics glossary](#metrics-glossary)
- [The AI Latent Explainer](#the-ai-latent-explainer)
- [Bring your own embeddings](#bring-your-own-embeddings)
- [API reference](#api-reference)
- [Design notes](#design-notes)
- [Supporting neural foundation model research](#supporting-neural-foundation-model-research)
- [Project layout](#project-layout)
- [Limitations](#limitations)

---

## Why this exists

Neural foundation models are trained on thousands of hours of recordings from thousands of
people, and then handed to researchers as a checkpoint and a benchmark number. The
benchmark tells you whether the model works. It tells you nothing about *how*.

The specific thing a neural foundation model has to get right is **subject invariance**.
Every brain is wired differently; a decoder that learns "this is subject 7" instead of
"this is left-hand imagery" scores well within a session and collapses on a new person.
That failure is invisible in an accuracy number and obvious in a latent-space projection —
which is the argument for this tool.

TRIBE Explorer makes four things directly inspectable:

1. **Structure** — which brain states occupy their own region of the manifold, and which overlap.
2. **Invariance** — how much subject identity survives the alignment objective.
3. **Uncertainty** — where the decoder's posterior is flat, and whether it is calibrated.
4. **Time** — how a recording moves through latent space, and what happens at state boundaries.

---

## Quickstart

Two processes. The frontend also runs standalone — it ships a precomputed artifact, so
`npm run dev` alone gives you every view.

### Backend

```bash
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Generate the corpus: synthesis → UMAP → FAISS → metrics → artifact
python scripts/generate_dataset.py

uvicorn app.main:app --reload --port 8000
```

Optionally add the real-recording corpus — this is what makes the **Real EEG** entry in the
sidebar work (see [Real recordings](#real-recordings-physionet-and-moabb)):

```bash
pip install -r requirements-real.txt
python scripts/generate_real_dataset.py      # downloads ~200 MB on first run
```

The invariants of the real-data path are covered by tests that need no network:

```bash
python tests/test_real_pipeline.py           # or: python -m pytest tests/ -q
```

### Deployed build

Pushes to `main` that touch `frontend/` publish a static export to GitHub Pages via
[`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml). That works
because both corpora ship as precomputed artifacts, so every view functions with no backend
— the app reports itself on the static tier and disables the two features that genuinely
need a server (live FAISS retrieval over the full vectors, and LLM interpretations).

To reproduce the deployed build locally:

```bash
cd frontend
GITHUB_PAGES=true PAGES_BASE_PATH=/tribe-explorer npm run build   # -> frontend/out
```

The export config is gated behind `GITHUB_PAGES` because `output: "export"` disables
`next start`, which the local workflow below uses.

### Frontend

```bash
cd frontend
npm install
npm run dev            # http://localhost:3000
```

Optional — LLM-written interpretations:

```bash
cp .env.example backend/.env      # add OPENAI_API_KEY (or ANTHROPIC_API_KEY)
```

Without a key, the Explorer renders the deterministic interpretation instead. It reads the
same computed statistics, so the panel is never empty and never fabricates.

### Optional: the reference encoder

```bash
pip install -r backend/requirements-model.txt      # adds PyTorch
python -c "
from app.tribe.model import TribeV2, TribeConfig
import torch
m = TribeV2(TribeConfig())
print(m(torch.randn(2, 64, 500), subject_ids=torch.tensor([0, 1])).shape, m.n_parameters)
"
```

---

## Architecture

```
┌────────────────────────────────────────────────────────────────────────────────┐
│  OFFLINE — python scripts/generate_dataset.py                                  │
│                                                                                │
│   synth.py            projections.py        index.py          metrics.py       │
│   ┌──────────┐        ┌───────────┐        ┌──────────┐      ┌─────────────┐   │
│   │ latent   │        │  UMAP 3-d │        │  FAISS   │      │ silhouette  │   │
│   │ corpus   │───────▶│  UMAP 2-d │──┐  ┌─▶│ IndexFlat│─┐ ┌─▶│ LOSO probe  │   │
│   │ 1000×768 │        │  PCA  3-d │  │  │  │    IP    │ │ │  │ retrieval   │   │
│   │ ×4 reps  │        └───────────┘  │  │  └──────────┘ │ │  │ ECE         │   │
│   └────┬─────┘                       ▼  │               ▼ │  └─────────────┘   │
│        │              attention.py  ┌───┴───────────────┴──────┐                │
│        └─────────────▶ topomaps ───▶│      artifact.py         │                │
│                       experiments   │  tribe_demo.json (1.9MB) │                │
│                       ledger        │  tribe_embeddings.npz    │                │
│                                     └───────────┬──────────────┘                │
└─────────────────────────────────────────────────┼──────────────────────────────┘
                                                  │
                    ┌─────────────────────────────┴───────────────┐
                    ▼                                             ▼
     ┌──────────────────────────────┐              ┌──────────────────────────────┐
     │  FastAPI  ·  app/main.py     │              │  Next.js 14 · App Router     │
     │                              │              │                              │
     │  /api/dataset   full artifact│◀─── fallback ─│  lib/api.ts  two-tier loader │
     │  /api/search    live FAISS   │              │    tier 1: live API           │
     │  /api/explain   stats + LLM  │◀─────────────│    tier 2: static artifact    │
     │  /api/upload    your vectors │              │                              │
     │  /api/attention /metrics     │              │  R3F scenes · SVG/canvas figs │
     └──────────────────────────────┘              └──────────────────────────────┘
```

**The two-tier design is the important part.** Every view works from the precomputed
artifact with no backend at all, which is what makes the demo a link you can send someone.
When the API *is* reachable it takes over the things that genuinely need it: FAISS search
over the full 768-d vectors, statistics for arbitrary selections, LLM interpretation, and
uploads. Nothing silently degrades — the sidebar reports which tier is live.

```mermaid
flowchart LR
    A[Raw EEG<br/>64ch @ 250Hz] --> B[TRIBE v2 encoder]
    B --> C[768-d latent]
    C --> D[UMAP / PCA]
    C --> E[FAISS index]
    C --> F[Linear probes]
    D --> G[Latent Space<br/>Timeline<br/>Alignment]
    E --> H[Nearest Neural Memory]
    F --> I[Model Comparison]
    G & H & I --> J[AI Latent Explainer]
```

---

## The four areas

### 1 · Latent Space

![Latent Space](docs/screenshots/latent-space.png)

A thousand encoded windows in an interactive WebGL projection. Colour by task, brain
state, subject, decoder confidence, or decoding error. Select a point and its nearest
neural memories illuminate, connected by similarity links, while the camera eases toward
the cluster. The right panel carries the window's metadata, its **latent fingerprint**
(the dimensions on which it is most extreme), its nearest neighbours, and an
interpretation of the region.

Filters compose: task, state, subject, minimum confidence, misclassified-only. `⌘K` opens
a command palette that also resolves any sample by id.

### 2 · Neural Timeline

![Timeline](docs/screenshots/timeline.png)

A recording as a trajectory. The left panel traces the session's path through the 2-d
projection with time as colour; the right stacks four time-aligned rows — labelled state,
decoded state, posterior confidence, and normalised entropy. Scrub or play the session and
watch confidence dip and entropy rise at every state boundary, which is where essentially
all of the decoding error lives.

### 3 · Subject Alignment

![Alignment](docs/screenshots/alignment.png)

The claim that TRIBE reduces subject variability, made falsifiable. The same 1,000 windows
are shown in two representations — the encoder stem *before* the subject-adversarial block
and the TRIBE v2 output *after* it — and morphed between, with the two projections
Procrustes-aligned so the transition shows structure collapsing rather than an arbitrary
rotation.

Below, two 20×20 subject-centroid similarity matrices. On this corpus a linear probe
recovers subject identity from the pre-alignment representation with **99.9%** accuracy
against a 5% chance rate; after alignment that falls to **29.1%**, while cross-subject
retrieval rises from **70.9%** to **80.4%**.

### 4 · Attention

![Attention](docs/screenshots/attention.png)

Per-head spatial attention on a real 10-20/10-10 montage, interpolated with Shepard
inverse-distance weighting the way electrophysiologists draw topographies. Step through 12
encoder layers and watch selectivity sharpen with depth; the head atlas shows all eight
heads at once; leave-one-head-out ablations per task quantify what each head is worth.

Head roles are the kind of specialisation that emerges in trained transformers —
sensorimotor lateralisation, an occipital alpha gate, a parietal P300 detector, a
broadband artefact sink whose removal slightly *helps*.

On the **Real EEG** corpus this view becomes **Spectral Maps**: the same montage and the
same interpolation, showing measured power per band per state as a signed contrast against
the corpus mean, and an electrode-region ablation in place of the head ablation. There is no
transformer behind a recording, so there are no heads and no layers to step through — the
view says so on screen rather than reusing the vocabulary.

### Plus: Model Comparison and Experiments

![Comparison](docs/screenshots/comparison.png)

Two latent universes side by side, a ten-metric evaluation table scored by the same code on
the same windows, a row-normalised confusion matrix, and a reliability diagram. Effective
dimensionality is reported but deliberately **not scored** — a representation can spend
dimensions on noise as easily as on structure.

![Experiments](docs/screenshots/experiments.png)

The ablation ledger behind the recipe: what each objective term buys, what it costs in
GPU-hours, and the scaling curve showing that pretraining *subject count* matters more than
raw hours.

---

## The demo corpus, and what is real about it

The public TRIBE v2 checkpoint is not distributed with this repository, so the Explorer
ships a **generative simulator of its latent space** rather than a pile of random numbers.
This is stated in the UI and in the artifact metadata (`meta.synthetic: true`).

`backend/app/tribe/synth.py` reproduces the structural properties that make a foundation
model's representation worth inspecting:

| Property | How it is generated |
|---|---|
| **Hierarchy** | Task centroids with brain-state sub-clusters in a rank-13 subspace of R^768 |
| **Subject shift** | A rank-8 subject-identity subspace; how much leaks in is what separates the four representations |
| **Temporal structure** | Semi-Markov state schedules — consecutive windows correlate, and boundaries produce genuine between-cluster samples |
| **Nonstationarity** | A per-session Ornstein-Uhlenbeck drift (impedance, fatigue) the model must tolerate |
| **Calibration** | Confidence comes from a prototype classifier run in each representation space, so uncertainty is a *consequence* of the geometry rather than a decoration |
| **Overlap** | Attention lapse and drowsiness share a low-vigilance axis, so the two manifolds genuinely are not linearly separable |

**Everything downstream is computed, not authored.** The silhouettes, leave-one-subject-out
probe accuracies, retrieval precisions, calibration error, confusion matrix and dimension
attributions in the UI are all produced by `metrics.py` from the embeddings. Point a real
checkpoint's activations at the same pipeline and the same code produces the real numbers.

The four representations compared throughout:

| Representation | Dim | Cross-subject decoding | Subject leakage ↓ | Cross-subject retrieval |
|---|---:|---:|---:|---:|
| **TRIBE v2** | 768 | **87.1%** | **29.1%** | **80.4%** |
| TRIBE v2 (pre-alignment) | 768 | 86.0% | 99.9% | 70.9% |
| EEG Transformer (baseline) | 512 | 78.6% | 75.5% | 64.1% |
| CSP + LDA (classical) | 128 | 50.8% | 64.2% | 30.2% |

Note the pre-alignment row: it decodes *almost as well* as the full model. Alignment does
not buy raw accuracy — it buys invariance, and the leakage and retrieval columns are where
that shows up. Reporting it this way rather than picking the flattering comparison is the
point.

Regenerate at any size:

```bash
python scripts/generate_dataset.py --subjects 40 --windows 80 --seed 7
```

---

## Real recordings: PhysioNet and MOABB

The synthetic corpus exists because the TRIBE v2 checkpoint is not public. That is a fine
reason to simulate a latent space, and a bad reason to never test the tool against a real
one — so the Explorer also builds its corpus from freely available EEG.

```bash
cd backend
pip install -r requirements-real.txt        # adds mne + moabb

python scripts/generate_real_dataset.py --list
python scripts/generate_real_dataset.py                        # PhysioNet, 20 subjects
python scripts/generate_real_dataset.py --dataset moabb:bnci2014_001
python scripts/generate_real_dataset.py --subjects 40 --quick   # skip sweep + ablation
```

The first run downloads and caches under `~/mne_data` (~200 MB for twenty PhysioNet
subjects); later runs are compute-bound. Then pick **Real EEG** in the sidebar, or open
`/explorer?dataset=real`.

### The datasets

| Key | Corpus | Subjects | Channels | Why it is here |
|---|---|---:|---:|---|
| `physionet_eegmmidb` | [PhysioNet EEGMMIDB](https://physionet.org/content/eegmmidb/1.0.0/) | 109 | 64 | Motor *execution* and *imagery* of the same movement, plus eyes-open and eyes-closed baselines. The only corpus here with more than one task family, and free of any data-use agreement |
| `moabb:bnci2014_001` | BCI Competition IV-2a | 9 | 22 | The reference MI benchmark; four classes over two sessions on different days, so it shows session drift as well as subject drift |
| `moabb:bnci2014_004` | BCI Competition IV-2b | 9 | 3 | Three bipolar channels only — the low-density end, where alignment has almost nothing to work with |
| `moabb:zhou2016` | Zhou 2016 | 4 | 14 | Three classes, three sessions, small cohort |
| `moabb:weibo2014` | Weibo 2014 | 10 | 60 | Simple *and* compound imagery (both hands, hand+foot), where representations tend to come apart |
| `moabb:cho2017` | Cho 2017 | 52 | 64 | The largest cohort — big enough for the subject-scaling curve to be worth reading |

Adding a dataset means writing one adapter that returns a `RecordingBundle`
([`sources/base.py`](backend/app/tribe/sources/base.py)) and changing nothing else.
MOABB's ~30 other corpora are a one-line addition to `SPECS` in
[`moabb_mi.py`](backend/app/tribe/sources/moabb_mi.py).

### What encodes them

There is no pretrained checkpoint in this repository, and the Explorer does not pretend
otherwise. Real recordings are encoded by **reproducible signal-processing pipelines** that
run on a laptop in seconds — which is what lets every metric on screen be a genuine
measurement of genuine data:

| Representation | What it is |
|---|---|
| **Riemannian + EA** | Per-window covariance, whitened by each subject's own mean covariance (Euclidean alignment; He & Wu, 2020), projected to the tangent space. The real counterpart of an alignment objective: subject identity is removed by construction rather than learned away |
| Riemannian (pre-alignment) | Identical features with the whitening removed. The control |
| CSP + log-variance | The classical supervised pipeline |
| Band power | Log power in five bands per channel, no spatial filtering. The weak baseline |

Swap any of these for a real model's forward pass and nothing downstream changes.

### What is honestly different

Three blocks of the artifact cannot mean the same thing for a recording as for a simulated
model, so they are replaced rather than reinterpreted:

| Synthetic | Real | Why |
|---|---|---|
| Attention maps over 12 layers × 8 heads | **Measured band topographies** — power per state per band, contrasted in dB against the corpus mean | There is no transformer. Dressing a measurement up as a model read-out would be the most dishonest thing this project could do |
| Leave-one-head-out ablation | **Electrode-region ablation** — accuracy when a scalp region's channels are removed and the representation is rebuilt from what is left | Same question (which part is load-bearing), answered by actually removing the signal |
| Training ledger: params, GPU-hours, loss curves | **Pipeline sweep** — configurations that were built and scored while the artifact was generated, with real wall-clock times | Nothing was trained. `/api/experiments` returns 404 on a real corpus and says so |

Per-window confidences are **leave-one-subject-out**: every window is scored by a probe
fitted on the other subjects only. The confidence you hover and the headline accuracy are
the same number seen two ways, and the calibration curve measures generalisation rather
than memory.

### The result

PhysioNet EEGMMIDB, 20 subjects, 2,240 windows, eight brain states (chance 12.5%):

| Representation | Dim | Cross-subject decoding | Subject leakage ↓ | Cross-subject retrieval | Calibration error ↓ |
|---|---:|---:|---:|---:|---:|
| **Riemannian + EA** | 256 | **25.7%** | **54.5%** | **23.3%** | 0.523 |
| Riemannian (pre-alignment) | 256 | 23.0% | 100.0% | 18.1% | 0.590 |
| CSP + log-variance | 16 | 26.4% | 95.2% | 17.6% | 0.090 |
| Band power | 256 | 21.0% | 99.6% | 18.3% | 0.511 |

The story the synthetic corpus tells is reproduced on real data: **alignment does not buy
raw accuracy — it buys invariance.** The pre-alignment features identify *which subject a
window came from* with 100% accuracy; alignment cuts that to 55% while *raising*
cross-subject decoding. That is the entire argument for subject-adversarial training,
measured rather than asserted.

Two sanity checks worth knowing passed, because they are the ones that would reveal a
broken pipeline:

- **Alpha blocking is present, at the right electrode, in both directions.** Eyes-closed
  rest shows `+5.7 dB` of alpha at PO8; eyes-open shows `-1.8 dB` at that same electrode.
  This is the most reliable effect in EEG — if it were absent or reversed, nothing else in
  the artifact should be believed.
- **The confusion matrix confuses the right things.** Imagined left-hand movement is
  mistaken for *executed* left-hand movement almost as often as it is decoded correctly, and
  the two inter-trial rest conditions are mutually confused. Both are the same underlying
  brain state recorded under different instructions, so a representation that separated them
  cleanly would be reading run identity, not physiology.

Eight-way accuracy is modest in absolute terms, and it should be: two of the eight classes
are the same resting condition, and imagery-versus-execution of the same limb is genuinely
hard. Per task family the numbers are much higher — the region-ablation panel reports
**49%** for motor imagery, **56%** for motor execution, **74%** for resting state.

One result cuts against the primary representation and is reported rather than buried: the
classical CSP pipeline is **far better calibrated** (ECE 0.090 against 0.523). Its 16
dimensions leave the probe much less room to be confidently wrong, while the 256-dimensional
tangent-space features produce sharp posteriors that a 26% accuracy does not justify. The
Model Comparison view shows the reliability curve, and it bends the wrong way. Take the
confidence shading in the other views as a *ranking* on this corpus, not a probability.

---

## Metrics glossary

| Metric | Meaning | Better |
|---|---|---|
| `state_silhouette` | Cosine silhouette w.r.t. brain state — how cleanly states occupy their own region | higher |
| `subject_silhouette` | Same, w.r.t. subject identity | **lower** |
| `subject_decodability` | 5-fold linear-probe accuracy predicting *who* the subject is. Chance = 1/n | **lower** |
| `loso_state_accuracy` | Leave-one-subject-out probe over nine brain states. The headline number | higher |
| `within_subject_accuracy` | 4-fold probe inside each subject. Data-limited — compare across representations, not against LOSO | higher |
| `compactness` | mean intra-class / mean inter-class distance | **lower** |
| `retrieval_at_10` | Fraction of the 10 nearest neighbours sharing the query's state | higher |
| `cross_subject_retrieval` | Same, with the query subject excluded. The strictest invariance test | higher |
| `ece` | Expected calibration error of the decoder posterior | **lower** |
| `effective_dim` | Participation ratio of the covariance spectrum | *reported, not scored* |

---

## The AI Latent Explainer

Select a cluster and the Explainer produces an interpretation in three stages:

1. **Compute** (`explain.py::summarise_selection`) — composition, label purity, subject
   entropy relative to its maximum, confidence and entropy, prototype accuracy, transition
   weight, Cohen's *d* dimension attribution, the nearest *competing* state centroid,
   compactness against the corpus, and the lowest-confidence members.
2. **Write** — those statistics go to OpenAI (or Anthropic) under a schema-constrained
   request with a system prompt that requires every claim to cite a supplied number and to
   mark neuroscientific reading as interpretation rather than fact.
3. **Fall back** — with no key configured, a deterministic renderer produces the same
   structure from the same statistics. Every sentence it emits is a rendered number.

The client carries its own copy of both the statistics and the renderer (`lib/explain.ts`,
operating on the 32-d PCA codes shipped with each sample), so interpretation works with no
backend at all. When the backend is reachable the LLM answer replaces it in place.

A real example, generated with no API key:

> **Eyes-Open Rest · 100% pure · 3 subjects**
>
> This region is a coherent Eyes-Open Rest cluster: 100% of the 13 selected windows carry
> that label. Subject coverage is partial (3 subjects at 61% of maximum entropy); the
> cluster is shared but leans toward S08, S09, S20. Neurophysiologically this is the
> signature of a desynchronised baseline with moderate occipital alpha — consistent with
> the geometry, though the projection alone cannot establish the generator.

---

## Bring your own embeddings

`POST /api/upload` runs a researcher's own matrix through the identical pipeline —
UMAP projection, FAISS index, and the full evaluation suite when labels are supplied.
The Experiments view exposes it directly.

```bash
curl -X POST http://127.0.0.1:8000/api/upload \
  -F "file=@embeddings.npy" \
  -F "labels=@metadata.csv"
```

`embeddings.npy` is any `(n, d)` matrix (`.npy` / `.npz` / `.csv`). `metadata.csv` is
optional and needs a `state` column, plus a `subject` column to unlock the cross-subject
metrics. The response carries 3-d and 2-d projections, neighbour lists, and the scores.

---

## API reference

Every read route takes `?dataset=demo` (default) or `?dataset=real`, so one running service
answers for both corpora. `TRIBE_DATASET=real` changes the default.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | Tier, retrieval backend, configured LLM providers, which corpora are built |
| `GET` | `/api/datasets` | The corpora this service can serve, and whether each has been generated |
| `GET` | `/api/dataset` | The full artifact — identical to the static bundle |
| `GET` | `/api/samples/{id}` | One window |
| `POST` | `/api/search` | FAISS retrieval by id, centroid of ids, or raw vector; optional cross-subject exclusion |
| `POST` | `/api/explain` | Selection statistics plus an interpretation |
| `GET` | `/api/metrics` | Evaluation, confusion matrix, reliability curve |
| `GET` | `/api/alignment` | Subject-centroid similarity matrices |
| `GET` | `/api/attention` | Attention maps; filterable by `state` and `layer`. **Synthetic only** — 404 on a real corpus, which has no transformer |
| `GET` | `/api/experiments` | Run ledger and scaling curve. **Synthetic only** — nothing was trained for a real corpus |
| `GET` | `/api/spectral` | Measured band topographies and electrode-region ablation. **Real only** |
| `GET` | `/api/sweep` | Pipeline configurations that were built and scored, plus the subject-scaling curve. **Real only** |
| `GET` | `/api/sources` | Datasets `generate_real_dataset.py` can build a corpus from |
| `POST` | `/api/upload` | Your own embeddings through the same pipeline |

The four corpus-specific routes return 404 with an explanation pointing at their counterpart
rather than fabricating a response. Interactive docs at `http://127.0.0.1:8000/docs`.

---

## Design notes

**The UI is monochrome so that colour always means something.** Surfaces, borders and type
are greyscale with a single indigo accent reserved for interactive state; every hue on
screen belongs to a data mark.

**The categorical palette is validated, not chosen by eye.** The obvious palette for this
product — blue and purple — fails colour-vision separation badly: ΔE 0.3 for protanopia,
and 8.7 even with normal vision, meaning the two task colours would be indistinguishable.
The shipped trio (`#3987e5` blue / `#d95926` orange / `#199e70` green) clears every gate on
the all-pairs test against the dark surface (worst ΔE 9.4 deutan, 20.9 normal-vision).
Purple survives as interface chrome only.

Colour is assigned by the job it does:

| Encoding | Job | Treatment |
|---|---|---|
| Task | categorical | Three fixed hues, never cycled |
| Brain state | composite | Hue inherits from the parent task; lightness steps within the family — nine unrelated hues would be unreadable |
| Subject | index ramp | Twenty identities cannot be told apart by hue, so the ramp shows spread and selection carries identity. Labelled as such in the legend |
| Confidence / attention | sequential | One hue, dim → bright |
| Cohen's *d*, Δ accuracy | diverging | Two poles with a neutral grey midpoint |
| Correct / misclassified | status | Reserved, always paired with a label |

A legend is always present for multi-series figures, so identity is never colour-alone.

**The charts are hand-rolled.** No chart library: `components/charts/Chart.tsx` supplies a
frame with margins, recessive grid, axes, tooltips, heatmap and colour-key primitives, and
every figure is built on it — so tick style, grid weight and label placement are identical
across all six views.

---

## Supporting neural foundation model research

Concretely, the workflow this tool is built for:

- **Debug an alignment objective.** Train with and without the adversarial head, load both
  as representations, and read the subject-leakage and cross-subject retrieval columns.
  The morph view shows *where* invariance came from — whether subject clusters collapsed
  into shared structure or the state structure was flattened along with them.
- **Find the failure modes before the benchmark does.** Colour by decoding error and the
  misclassifications concentrate visibly at state boundaries and in the low-vigilance
  overlap between attention lapse and drowsiness — a fact that no single accuracy number
  surfaces.
- **Audit calibration before shipping.** The reliability diagram tells you whether the
  posterior can be read as a probability, which is what makes an "uncertain" flag in a
  downstream BCI meaningful rather than decorative.
- **Justify the recipe.** The ablation ledger and the subject-count scaling curve are the
  artefacts that answer "why this architecture" in a design review.
- **Onboard a new checkpoint in minutes.** Upload an embedding matrix and get the same
  projections, retrieval and metrics without writing analysis code.

The generative simulator doubles as a **test harness**: because the ground-truth structure
is known — which dimensions carry state, which carry subject identity, which states were
designed to overlap — you can verify that an interpretability method recovers the structure
you put in before trusting it on a representation whose structure you do not know.

---

## Project layout

```
tribe-explorer/
├── backend/
│   ├── app/
│   │   ├── main.py                 FastAPI: dataset, search, explain, upload
│   │   └── tribe/
│   │       ├── config.py           Taxonomy, montage geometry, representation knobs
│   │       ├── synth.py            The generative simulator
│   │       ├── projections.py      UMAP / PCA / Procrustes
│   │       ├── index.py            FAISS wrapper (numpy fallback)
│   │       ├── metrics.py          Silhouettes, LOSO probes, retrieval, ECE
│   │       ├── attention.py        Topographies on a 10-20 montage (synthetic)
│   │       ├── experiments.py      Ablation ledger and scaling law (synthetic)
│   │       ├── explain.py          Statistics + LLM + deterministic renderer
│   │       ├── model.py            Reference TRIBE v2 encoder (PyTorch, optional)
│   │       ├── artifact.py         Assembles the synthetic artifact
│   │       │
│   │       ├── sources/            ── real recordings ──
│   │       │   ├── base.py         RecordingBundle: the contract every adapter fulfils
│   │       │   ├── montage.py      10-05 projection and scalp regions
│   │       │   ├── physionet.py    PhysioNet EEGMMIDB via MNE
│   │       │   └── moabb_mi.py     MOABB motor-imagery datasets + taxonomy
│   │       ├── encoders.py         Riemannian / CSP / band-power encoders
│   │       ├── decoding.py         Leave-one-subject-out posteriors
│   │       ├── spectral.py         Measured topographies + region ablation
│   │       ├── sweeps.py           Pipeline ablations and the scaling curve
│   │       └── real.py             Assembles the real artifact (same schema)
│   ├── tests/test_real_pipeline.py Invariants of the real-data path
│   └── scripts/
│       ├── generate_dataset.py     Synthetic corpus
│       └── generate_real_dataset.py  Real corpus
└── frontend/
    ├── app/
    │   ├── page.tsx                Landing
    │   └── explorer/               Six views under a shared shell
    ├── components/
    │   ├── latent/                 R3F scene, control rail, overlays
    │   ├── charts/Chart.tsx        The figure toolkit
    │   ├── attention/Topomap.tsx   IDW scalp interpolation
    │   ├── comparison/             Side-by-side latent universes
    │   └── shell/                  Sidebar, top bar, ⌘K palette, context panel
    ├── lib/                        Types, colours, store, two-tier API, explainer
    └── public/data/
        ├── tribe_demo.json         The synthetic artifact
        └── tribe_real.json         The real artifact (after generating it)
```

---

## Limitations

- **The default corpus is synthetic.** It is a simulator of TRIBE v2's latent geometry, not
  a recording of one, and the training runs in the Experiments view are a plausible ledger
  rather than real logs. The pipeline that measures it is real; point it at a checkpoint.
  The **Real EEG** corpus is genuine data throughout — but it is encoded by a
  signal-processing pipeline, *not* by a pretrained foundation model, and the app does not
  claim otherwise: it has no attention view and no training ledger because it has no model.
- **Eight-way accuracy on the real corpus is 26%** against 12.5% chance. That is a real
  number on a hard problem, not a competitive benchmark result: two of the eight classes are
  the same resting condition and imagery-versus-execution of one limb is close to
  indistinguishable. Read it per task family instead.
- **The real corpus's primary representation is poorly calibrated** (ECE 0.52). Confidence
  shading on real data ranks windows; it is not a probability. See
  [The result](#the-result).
- **UMAP distances are not metric.** Between-cluster distance in the projection carries no
  quantitative meaning — hence the PCA toggle, so any structure can be checked against a
  linear projection.
- **`within_subject_accuracy` is data-limited** at ~50 windows per subject against nine
  classes (~112 windows against eight on the real corpus). It is comparable across
  representations, not against LOSO.
- **Attention maps are a plausible read-out**, not extracted weights. The montage geometry
  and the interpolation are real; the values are generated. On the real corpus this view is
  replaced by measured band topographies, which are not a read-out of anything — they are
  the signal.
- **`CSP + log-variance` is fitted on the whole corpus** rather than per fold, because the
  Explorer needs one fixed space per representation. Its cross-subject number is an upper
  bound, and the UI says so.
- **The upload endpoint is unauthenticated** and capped at 20,000 rows. It is a local
  research tool, not a deployment target.

---

## Stack

Next.js 14 · TypeScript · Tailwind CSS · React Three Fiber · Framer Motion · Zustand ·
FastAPI · NumPy · SciPy · scikit-learn · UMAP · FAISS · MNE-Python and MOABB (real
recordings, optional) · PyTorch (reference encoder, optional)

## License

MIT — see [LICENSE](LICENSE).
