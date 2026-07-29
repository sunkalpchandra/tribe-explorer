import type { Metadata, Viewport } from "next";
import { Inter, JetBrains_Mono } from "next/font/google";

import "./globals.css";

const sans = Inter({
  subsets: ["latin"],
  variable: "--font-sans",
  display: "swap",
});

const mono = JetBrains_Mono({
  subsets: ["latin"],
  variable: "--font-mono",
  display: "swap",
});

export const metadata: Metadata = {
  title: "TRIBE Explorer — latent representations of neural foundation models",
  description:
    "Visual analytics for the hidden representations of TRIBE v2: latent space, neural timelines, subject alignment, attention, and model comparison.",
  keywords: [
    "neural foundation model",
    "EEG",
    "brain-computer interface",
    "representation learning",
    "interpretability",
    "embedding projector",
  ],
};

export const viewport: Viewport = {
  themeColor: "#08080b",
  colorScheme: "dark",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${sans.variable} ${mono.variable}`}>
      <body className="min-h-screen bg-surface-0 font-sans">{children}</body>
    </html>
  );
}
