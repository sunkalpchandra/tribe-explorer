/** @type {import('next').NextConfig} */

/**
 * Two build modes.
 *
 * Locally the app is a normal Next server (`npm run dev` / `npm start`) talking
 * to the FastAPI service for live retrieval and interpretations.
 *
 * With `GITHUB_PAGES=true` it builds as a fully static export instead, which is
 * what the Pages deployment publishes. That works because the Explorer was
 * designed for it: the artifacts in `public/data` are the whole corpus, so every
 * view functions with no backend at all — and the app reports itself as running
 * on the static tier rather than pretending a backend is there.
 *
 * The export config is gated rather than unconditional because `output:
 * "export"` disables `next start`, which the local workflow depends on.
 */
const isPages = process.env.GITHUB_PAGES === "true";

// Project Pages are served from /<repo>, so assets and the artifact fetches need
// that prefix. Overridable for a user site or custom domain, where it is empty.
const basePath = isPages ? (process.env.PAGES_BASE_PATH ?? "/tribe-explorer") : "";

const nextConfig = {
  reactStrictMode: true,
  transpilePackages: ["three"],
  ...(isPages
    ? {
        output: "export",
        basePath,
        assetPrefix: basePath,
        // No image optimiser sits behind a static export.
        images: { unoptimized: true },
      }
    : {}),
  env: {
    // Empty on Pages: there is no backend to reach, and probing localhost from a
    // public page would only produce console noise. The data layer treats an
    // empty URL as "static tier" and does not attempt the request.
    NEXT_PUBLIC_API_URL:
      process.env.NEXT_PUBLIC_API_URL ?? (isPages ? "" : "http://127.0.0.1:8000"),
    NEXT_PUBLIC_BASE_PATH: basePath,
  },
};

export default nextConfig;
