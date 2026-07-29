import type { Config } from "tailwindcss";

/**
 * The UI chrome is monochrome by design — colour is reserved for data marks, so
 * that a hue on screen always means something. The three data hues live in
 * lib/colors.ts and are validated for colour-vision deficiency; the tokens here
 * are surfaces, ink and a single indigo accent used only for interactive state.
 */
const config: Config = {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}", "./lib/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        surface: {
          0: "#08080b",
          1: "#0c0c11",
          2: "#111117",
          3: "#16161d",
          4: "#1c1c25",
        },
        ink: {
          DEFAULT: "#ececf1",
          secondary: "#9c9caa",
          muted: "#6a6a78",
          faint: "#43434f",
        },
        line: {
          DEFAULT: "rgba(255,255,255,0.07)",
          strong: "rgba(255,255,255,0.13)",
        },
        accent: {
          DEFAULT: "#6e7bf2",
          soft: "#8b95f5",
          dim: "rgba(110,123,242,0.14)",
        },
      },
      fontFamily: {
        sans: ["var(--font-sans)", "ui-sans-serif", "system-ui", "sans-serif"],
        mono: ["var(--font-mono)", "ui-monospace", "SFMono-Regular", "monospace"],
      },
      fontSize: {
        "2xs": ["0.6875rem", { lineHeight: "1rem", letterSpacing: "0.02em" }],
      },
      letterSpacing: {
        tightest: "-0.045em",
      },
      borderRadius: {
        xs: "3px",
      },
      boxShadow: {
        panel: "0 1px 0 0 rgba(255,255,255,0.04) inset, 0 24px 60px -30px rgba(0,0,0,0.9)",
        glow: "0 0 0 1px rgba(110,123,242,0.4), 0 0 28px -6px rgba(110,123,242,0.45)",
      },
      backgroundImage: {
        grid: "linear-gradient(rgba(255,255,255,0.028) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,0.028) 1px, transparent 1px)",
      },
      keyframes: {
        "fade-up": {
          "0%": { opacity: "0", transform: "translateY(6px)" },
          "100%": { opacity: "1", transform: "translateY(0)" },
        },
        shimmer: {
          "0%": { backgroundPosition: "-200% 0" },
          "100%": { backgroundPosition: "200% 0" },
        },
        "pulse-ring": {
          "0%": { opacity: "0.5", transform: "scale(0.9)" },
          "70%": { opacity: "0", transform: "scale(1.6)" },
          "100%": { opacity: "0", transform: "scale(1.6)" },
        },
      },
      animation: {
        "fade-up": "fade-up 0.5s cubic-bezier(0.16,1,0.3,1) both",
        shimmer: "shimmer 2.4s linear infinite",
        "pulse-ring": "pulse-ring 2.2s ease-out infinite",
      },
    },
  },
  plugins: [],
};

export default config;
