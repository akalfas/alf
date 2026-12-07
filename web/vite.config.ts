import {
  copyFileSync,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  unlinkSync,
  writeFileSync,
} from "node:fs";
import { createRequire } from "node:module";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { build as esbuild } from "esbuild";
import { defineConfig, Plugin } from "vite";
import react from "@vitejs/plugin-react";

const __dirname = dirname(fileURLToPath(import.meta.url));
const nodeRequire = createRequire(import.meta.url);

const ORT_RUNTIME_FILES = [
  "ort-wasm-simd-threaded.mjs",
  "ort-wasm-simd-threaded.wasm",
];

type RouteSeoSpec = {
  slug: "povestea" | "story" | "sub-capota" | "under-the-hood";
  part: 1 | 2;
  lang: "ro" | "en";
  locale: "ro_RO" | "en_US";
  inLanguage: "ro-RO" | "en-US";
  roUrl: string;
  enUrl: string;
  title: string;
  headline: string;
  description: string;
  image: string;
  datePublished: string;
  dateModified: string;
};

const ARTICLE_ROUTES: RouteSeoSpec[] = [
  {
    slug: "povestea",
    part: 1,
    lang: "ro",
    locale: "ro_RO",
    inLanguage: "ro-RO",
    roUrl: "https://alf.cotlacot.ro/povestea",
    enUrl: "https://alf.cotlacot.ro/story",
    title: "Alf, Partea 1: De la o filmare pe stradă la un desen viu",
    headline:
      "Cum l-am adus pe Alf, câinele meu, dintr-un clip de pe stradă într-o ilustrație vie pe web",
    description:
      "Cum am păstrat mersul real al câinelui meu într-un desen 2D pe 24 de oase pe care îl ghidezi cu degetul sau prin cinci comenzi vocale în română.",
    image: "https://alf.cotlacot.ro/og-alf.jpg",
    datePublished: "2026-12-03",
    dateModified: "2026-12-07",
  },
  {
    slug: "story",
    part: 1,
    lang: "en",
    locale: "en_US",
    inLanguage: "en-US",
    roUrl: "https://alf.cotlacot.ro/povestea",
    enUrl: "https://alf.cotlacot.ro/story",
    title: "Alf, Part 1: Turning a street clip into a live 2D dog",
    headline:
      "How I brought my dog Alf from a phone clip on the street into a living ink drawing on the web",
    description:
      "Keeping my Norwegian Elkhound’s real stride inside a minimal 2D ink drawing on 24 bones that you can steer by touch or Romanian voice commands.",
    image: "https://alf.cotlacot.ro/og-alf.jpg",
    datePublished: "2026-12-03",
    dateModified: "2026-12-07",
  },
  {
    slug: "sub-capota",
    part: 2,
    lang: "ro",
    locale: "ro_RO",
    inLanguage: "ro-RO",
    roUrl: "https://alf.cotlacot.ro/sub-capota",
    enUrl: "https://alf.cotlacot.ro/under-the-hood",
    title: "Alf, Partea 2: Patru pixeli pe labă vs. patru megabytes",
    headline:
      "Șase manuale de specialitate, un câine adevărat și întrebarea „contribuția mea unde e?”",
    description:
      "Ce a scos la iveală un review la rece peste 15.000 de linii de cod: 322 KB scena vs. 4 MB vocea în fundal, patru pixeli pe labă și unde lipsește empatia AI.",
    image: "https://alf.cotlacot.ro/og-alf-part2.jpg",
    datePublished: "2026-12-06",
    dateModified: "2026-12-07",
  },
  {
    slug: "under-the-hood",
    part: 2,
    lang: "en",
    locale: "en_US",
    inLanguage: "en-US",
    roUrl: "https://alf.cotlacot.ro/sub-capota",
    enUrl: "https://alf.cotlacot.ro/under-the-hood",
    title: "Part 2 of Alf: Four pixels vs. four megabytes",
    headline:
      "Six textbooks, a real dog, and the question “where was my contribution?”",
    description:
      "What a cold review across 15,000 lines of AI-assisted code turned up: 322 KB stage vs. 4 MB background voice, four paw pixels, and AI’s missing empathy.",
    image: "https://alf.cotlacot.ro/og-alf-part2.jpg",
    datePublished: "2026-12-06",
    dateModified: "2026-12-07",
  },
];

async function prerenderArticlesHtml(): Promise<Record<RouteSeoSpec["slug"], string>> {
  const bundled = await esbuild({
    stdin: {
      contents: `
        import React from "react";
        import { renderToString } from "react-dom/server";
        import { StoryPage } from "./story/StoryPage";
        import { ReviewStoryPage } from "./story/ReviewStoryPage";
        const noop = () => {};
        export function renderAll() {
          return {
            "povestea": renderToString(
              React.createElement(StoryPage, {
                bundle: null,
                lang: "ro",
                onSwitchLang: noop,
                onOpenStage: noop,
                onOpenPart2: noop,
              })
            ),
            "story": renderToString(
              React.createElement(StoryPage, {
                bundle: null,
                lang: "en",
                onSwitchLang: noop,
                onOpenStage: noop,
                onOpenPart2: noop,
              })
            ),
            "sub-capota": renderToString(
              React.createElement(ReviewStoryPage, {
                bundle: null,
                lang: "ro",
                onSwitchLang: noop,
                onOpenStage: noop,
                onOpenPart1: noop,
              })
            ),
            "under-the-hood": renderToString(
              React.createElement(ReviewStoryPage, {
                bundle: null,
                lang: "en",
                onSwitchLang: noop,
                onOpenStage: noop,
                onOpenPart1: noop,
              })
            ),
          };
        }
      `,
      resolveDir: resolve(__dirname, "src"),
      loader: "tsx",
    },
    bundle: true,
    platform: "node",
    format: "cjs",
    write: false,
    external: ["react", "react-dom/server", "react/jsx-runtime"],
  });

  const code = bundled.outputFiles[0].text;
  const mod = { exports: {} as { renderAll: () => Record<RouteSeoSpec["slug"], string> } };
  const fn = new Function("require", "module", "exports", code);
  fn(nodeRequire, mod, mod.exports);
  return mod.exports.renderAll();
}

/**
 * Serves only the lightweight CPU SIMD128 WASM runtime (~14 MB, ~3.5 MB gzip) at `/ort/*`
 * in dev, deduplicates the hashed `.wasm` copy on build, and pre-renders full static HTML
 * + Schema.org JSON-LD (linked to `cotlacot.ro`) for all four bilingual article routes.
 */
function ortWasmAndPrerenderPlugin(): Plugin {
  const ortDistDir = resolve(__dirname, "node_modules/onnxruntime-web/dist");

  return {
    name: "alf-ort-wasm-and-prerender",
    configureServer(server) {
      server.middlewares.use("/ort", (req, res, next) => {
        const cleanName = (req.url ?? "").replace(/^\/+/, "").split("?")[0];
        if (!ORT_RUNTIME_FILES.includes(cleanName)) {
          next();
          return;
        }
        const filePath = resolve(ortDistDir, cleanName);
        if (!existsSync(filePath)) {
          next();
          return;
        }
        res.setHeader(
          "Content-Type",
          cleanName.endsWith(".wasm") ? "application/wasm" : "text/javascript; charset=utf-8"
        );
        res.setHeader("Cache-Control", "public, max-age=3600");
        res.end(readFileSync(filePath));
      });
    },
    async closeBundle() {
      const targetDir = resolve(__dirname, "dist/ort");
      mkdirSync(targetDir, { recursive: true });
      for (const fileName of ORT_RUNTIME_FILES) {
        const src = resolve(ortDistDir, fileName);
        if (existsSync(src)) {
          copyFileSync(src, resolve(targetDir, fileName));
        }
      }

      // Drop the duplicate hashed `ort-wasm-*.wasm` (~14 MB) emitted into `dist/assets/`
      // by Vite's static `new URL(..., import.meta.url)` scan inside `onnxruntime-web`;
      // `kwsWorker.ts` points `ort.env.wasm.wasmPaths` directly at `/ort/`.
      const assetsDir = resolve(__dirname, "dist/assets");
      if (existsSync(assetsDir)) {
        for (const entry of readdirSync(assetsDir)) {
          if (entry.startsWith("ort-wasm-") && entry.endsWith(".wasm")) {
            unlinkSync(resolve(assetsDir, entry));
          }
        }
      }

      const distIndexPath = resolve(__dirname, "dist/index.html");
      if (!existsSync(distIndexPath)) return;

      const baseHtml = readFileSync(distIndexPath, "utf-8");
      const renderedBySlug = await prerenderArticlesHtml();

      for (const r of ARTICLE_ROUTES) {
        const url = `https://alf.cotlacot.ro/${r.slug}`;
        const alternateUrl = r.lang === "ro" ? r.enUrl : r.roUrl;
        const alternateLang = r.lang === "ro" ? "en-US" : "ro-RO";
        const jsonLd = {
          "@context": "https://schema.org",
          "@graph": [
            {
              "@type": "TechArticle",
              "@id": `${url}#article`,
              headline: r.headline,
              name: r.title,
              description: r.description,
              inLanguage: r.inLanguage,
              datePublished: r.datePublished,
              dateModified: r.dateModified,
              url,
              mainEntityOfPage: url,
              image: r.image,
              author: {
                "@type": "Person",
                "@id": "https://cotlacot.ro/#andrei-kalfas",
                name: "Andrei Kalfas",
                url: "https://cotlacot.ro/",
              },
              publisher: {
                "@type": "Organization",
                "@id": "https://cotlacot.ro/#organization",
                name: "Cot la Cot",
                url: "https://cotlacot.ro/",
                logo: {
                  "@type": "ImageObject",
                  url: "https://cotlacot.ro/icon-192.png",
                  width: 192,
                  height: 192,
                },
              },
              isPartOf: {
                "@type": "WebSite",
                "@id": "https://cotlacot.ro/#website",
                name: "Cot la Cot",
                url: "https://cotlacot.ro/",
              },
              about: {
                "@id": "https://alf.cotlacot.ro/#app",
              },
              ...(r.lang === "ro"
                ? {
                    workTranslation: {
                      "@type": "TechArticle",
                      "@id": `${alternateUrl}#article`,
                      url: alternateUrl,
                      inLanguage: alternateLang,
                    },
                  }
                : {
                    translationOfWork: {
                      "@type": "TechArticle",
                      "@id": `${alternateUrl}#article`,
                      url: alternateUrl,
                      inLanguage: alternateLang,
                    },
                  }),
            },
          ],
        };

        const metaBlock = [
          `<title>${r.title}</title>`,
          `    <meta name="description" content="${r.description}" />`,
          `    <link rel="canonical" href="${url}" />`,
          `    <link rel="alternate" hreflang="ro" href="${r.roUrl}" />`,
          `    <link rel="alternate" hreflang="en" href="${r.enUrl}" />`,
          `    <link rel="alternate" hreflang="x-default" href="${r.enUrl}" />`,
          `    <link rel="sitemap" type="application/xml" href="https://alf.cotlacot.ro/sitemap.xml" />`,
          `    <meta property="og:type" content="article" />`,
          `    <meta property="og:locale" content="${r.locale}" />`,
          `    <meta property="og:site_name" content="Alf · Cot la Cot" />`,
          `    <meta property="og:title" content="${r.title}" />`,
          `    <meta property="og:description" content="${r.description}" />`,
          `    <meta property="og:url" content="${url}" />`,
          `    <meta property="og:image" content="${r.image}" />`,
          `    <meta property="og:image:width" content="1200" />`,
          `    <meta property="og:image:height" content="630" />`,
          `    <meta property="article:published_time" content="${r.datePublished}" />`,
          `    <meta property="article:modified_time" content="${r.dateModified}" />`,
          `    <meta name="twitter:card" content="summary_large_image" />`,
          `    <meta name="twitter:title" content="${r.title}" />`,
          `    <meta name="twitter:description" content="${r.description}" />`,
          `    <meta name="twitter:image" content="${r.image}" />`,
          `    <script type="application/ld+json">${JSON.stringify(jsonLd)}</script>`,
          `    <!-- SOCIAL_META_END -->`,
        ].join("\n");

        const articleMarkup = renderedBySlug[r.slug];
        const routeHtml = baseHtml
          .replace('<html lang="ro">', `<html lang="${r.lang}">`)
          .replace(/<title>[\s\S]*?<!-- SOCIAL_META_END -->/, metaBlock)
          .replace('<div id="root"></div>', `<div id="root">${articleMarkup}</div>`);

        writeFileSync(resolve(__dirname, `dist/${r.slug}.html`), routeHtml, "utf-8");
        const subDir = resolve(__dirname, `dist/${r.slug}`);
        mkdirSync(subDir, { recursive: true });
        writeFileSync(resolve(subDir, "index.html"), routeHtml, "utf-8");
      }
    },
  };
}

export default defineConfig(() => {
  const certPath = process.env.VITE_TLS_CERT ?? resolve(__dirname, ".certs/cert.pem");
  const keyPath = process.env.VITE_TLS_KEY ?? resolve(__dirname, ".certs/key.pem");
  const useHttps =
    process.env.VITE_HTTPS === "1" && existsSync(certPath) && existsSync(keyPath);

  if (process.env.VITE_HTTPS === "1" && !useHttps) {
    console.warn(
      "[Alf HTTPS] Missing web/.certs/{cert,key}.pem — run ./scripts/setup_local_https.sh first!"
    );
  }

  return {
    plugins: [react(), ortWasmAndPrerenderPlugin()],
    optimizeDeps: {
      exclude: ["onnxruntime-web"],
    },
    server: {
      https: useHttps
        ? {
            cert: readFileSync(certPath),
            key: readFileSync(keyPath),
          }
        : undefined,
      allowedHosts: [".local", ".trycloudflare.com", "localhost", "127.0.0.1"],
    },
  };
});
