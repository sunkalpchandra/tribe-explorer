import Link from "next/link";
import dynamic from "next/dynamic";
import { ArrowRight, Boxes, GitCompare, Radio, Waves } from "lucide-react";

import { BASE_PATH } from "@/lib/api";

const NeuralField = dynamic(() => import("@/components/landing/NeuralField"), { ssr: false });

const CAPABILITIES = [
  {
    icon: Boxes,
    title: "Latent Space",
    body: "A thousand encoded windows in an interactive 3-d projection. Select a point and its nearest neural memories illuminate, connected by similarity.",
  },
  {
    icon: Waves,
    title: "Neural Timeline",
    body: "A recording as a latent trajectory: state transitions, decoder posterior, and the uncertainty that spikes at every boundary.",
  },
  {
    icon: GitCompare,
    title: "Subject Alignment",
    body: "Morph between the pre-alignment and aligned representations and watch twenty subject-specific clusters collapse into shared structure.",
  },
  {
    icon: Radio,
    title: "Attention & Ablations",
    body: "Per-head spatial maps on a 10-20 montage, head-role taxonomy, and leave-one-head-out ablations per task.",
  },
];

const STATS = [
  { value: "768", label: "latent dimensions" },
  { value: "1,000", label: "encoded windows" },
  { value: "20", label: "subjects" },
  { value: "9", label: "brain states" },
];

export default function LandingPage() {
  return (
    <main className="relative min-h-screen overflow-hidden">
      <div className="pointer-events-none absolute inset-0 grid-bg opacity-[0.55]" />
      <div className="absolute inset-0">
        <NeuralField />
      </div>
      <div className="pointer-events-none absolute inset-0 bg-[radial-gradient(ellipse_at_60%_45%,transparent_10%,rgba(8,8,11,0.72)_60%,#08080b_92%)]" />

      <div className="relative">
        <header className="mx-auto flex max-w-[1200px] items-center justify-between px-8 py-7">
          <div className="flex items-center gap-2.5">
            <div className="relative h-4 w-4">
              <span className="absolute inset-0 rounded-[3px] border border-accent/60" />
              <span className="absolute inset-[3px] rounded-[1px] bg-accent/70" />
            </div>
            <span className="text-[13px] font-medium tracking-tight">TRIBE Explorer</span>
          </div>
          <nav className="flex items-center gap-7 text-[13px] text-ink-secondary">
            <Link href="/explorer/comparison" className="transition-colors hover:text-ink">
              Benchmarks
            </Link>
            <Link href="/explorer/experiments" className="transition-colors hover:text-ink">
              Experiments
            </Link>
            <a
              href="https://github.com/sunkalpchandra/tribe-explorer"
              className="transition-colors hover:text-ink"
              target="_blank"
              rel="noreferrer"
            >
              Source
            </a>
          </nav>
        </header>

        <section className="mx-auto max-w-[1200px] px-8 pb-24 pt-[12vh]">
          <div className="max-w-[820px]">
            <div
              className="mb-9 inline-flex animate-fade-up items-center gap-2.5 rounded-full border border-line
                         bg-surface-1/70 py-1 pl-1.5 pr-3.5 backdrop-blur-md"
            >
              <span className="rounded-full bg-accent/15 px-2 py-0.5 text-2xs font-medium text-accent-soft">
                v2
              </span>
              <span className="text-2xs text-ink-secondary">
                Temporal Reasoning &amp; Inference for Dynamic Embedded Neural Translation
              </span>
            </div>

            <h1
              className="animate-fade-up text-[clamp(2.4rem,4.6vw,3.9rem)] font-semibold
                         leading-[1.02] tracking-tightest"
              style={{ animationDelay: "60ms" }}
            >
              Visualizing the hidden
              <br />
              representations of neural
              <br />
              <span className="text-ink-secondary">foundation models.</span>
            </h1>

            <p
              className="mt-8 max-w-[62ch] animate-fade-up text-[17px] leading-relaxed text-ink-secondary"
              style={{ animationDelay: "130ms" }}
            >
              Explore how TRIBE v2 transforms neural activity into structured latent
              representations — what the model learned, how subjects are represented, where
              the geometry is uncertain, and how those representations change over time.
            </p>

            <div
              className="mt-11 flex animate-fade-up flex-wrap items-center gap-3"
              style={{ animationDelay: "200ms" }}
            >
              <Link
                href="/explorer"
                className="group inline-flex h-10 items-center gap-2 rounded-md bg-ink px-5 text-[13px]
                           font-medium text-surface-0 transition-all hover:bg-white"
              >
                Launch Explorer
                <ArrowRight className="h-3.5 w-3.5 transition-transform group-hover:translate-x-0.5" />
              </Link>
              {/* An <a>: the corpus is chosen at load time, so entering the
                  real one is a document navigation. See lib/api datasetHref. */}
              <a
                href={`${BASE_PATH}/explorer?dataset=real`}
                className="inline-flex h-10 items-center gap-2 rounded-md border border-line-strong
                           bg-surface-1/60 px-5 text-[13px] text-ink-secondary backdrop-blur-md
                           transition-colors hover:border-white/25 hover:text-ink"
              >
                Open real EEG corpus
              </a>
              <span className="ml-1 hidden items-center gap-1.5 text-2xs text-ink-faint sm:inline-flex">
                <span className="kbd">⌘</span>
                <span className="kbd">K</span>
                anywhere
              </span>
            </div>

            <dl
              className="mt-20 grid max-w-[640px] animate-fade-up grid-cols-2 gap-x-10 gap-y-7 sm:grid-cols-4"
              style={{ animationDelay: "260ms" }}
            >
              {STATS.map((s) => (
                <div key={s.label}>
                  <dt className="numeral text-[26px] font-medium tracking-tight">{s.value}</dt>
                  <dd className="mt-1 text-2xs text-ink-muted">{s.label}</dd>
                </div>
              ))}
            </dl>
          </div>
        </section>

        <section className="relative border-t border-line bg-surface-0/70 backdrop-blur-xl">
          <div className="mx-auto grid max-w-[1200px] grid-cols-1 gap-px bg-line px-0 md:grid-cols-2 lg:grid-cols-4">
            {CAPABILITIES.map(({ icon: Icon, title, body }) => (
              <div key={title} className="group bg-surface-0 p-8 transition-colors hover:bg-surface-1">
                <Icon className="h-4 w-4 text-ink-muted transition-colors group-hover:text-accent-soft" />
                <h3 className="mt-5 text-[14px] font-medium tracking-tight">{title}</h3>
                <p className="mt-2.5 text-[13px] leading-relaxed text-ink-muted">{body}</p>
              </div>
            ))}
          </div>
        </section>

        <footer className="border-t border-line">
          <div className="mx-auto flex max-w-[1200px] flex-col gap-3 px-8 py-8 text-2xs text-ink-faint sm:flex-row sm:items-center sm:justify-between">
            <p className="max-w-[80ch]">
              Two corpora. The default is synthetic — a generative simulator of TRIBE v2&apos;s
              latent geometry — and the second is real EEG from PhysioNet and MOABB, encoded by
              a reproducible signal-processing pipeline rather than a pretrained model. Every
              metric on screen is computed from whichever is loaded, not authored, and the app
              says which one you are looking at.
            </p>
            <p className="numeral">TRIBE Explorer 2.0</p>
          </div>
        </footer>
      </div>
    </main>
  );
}
