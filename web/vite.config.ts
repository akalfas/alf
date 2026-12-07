import {
  copyFileSync,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  unlinkSync,
  writeFileSync,
} from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig, Plugin } from "vite";
import react from "@vitejs/plugin-react";

const __dirname = dirname(fileURLToPath(import.meta.url));

const ORT_RUNTIME_FILES = [
  "ort-wasm-simd-threaded.mjs",
  "ort-wasm-simd-threaded.wasm",
];

/**
 * Serves only the lightweight CPU SIMD128 WASM runtime (~14 MB, ~3.5 MB gzip) at `/ort/*`
 * in dev and copies it into `dist/ort/` on build, avoiding committing binary WASM to git
 * or bundling the 28 MB WebGPU JSEP binary.
 */
function ortWasmStaticPlugin(): Plugin {
  const ortDistDir = resolve(__dirname, "node_modules/onnxruntime-web/dist");

  return {
    name: "alf-ort-wasm-static",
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
    closeBundle() {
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

      // Emit route-specific static HTML shells so non-JS social preview scrapers
      // (LinkedInBot, WhatsApp, Slackbot) receive bilingual Open Graph metadata
      // on `/story`, `/povestea`, `/under-the-hood`, and `/sub-capota` while keeping `noindex`.
      const distIndexPath = resolve(__dirname, "dist/index.html");
      if (existsSync(distIndexPath)) {
        const baseHtml = readFileSync(distIndexPath, "utf-8");
        const socialRoutes = [
          {
            slug: "povestea",
            lang: "ro",
            title: "Alf, Partea 1: De la o filmare pe stradă la un desen viu",
            description:
              "Cum am păstrat mersul real al câinelui meu într-un desen 2D pe care îl ghidezi cu degetul sau cu vocea.",
            image: "https://alf.cotlacot.ro/og-alf.jpg",
          },
          {
            slug: "story",
            lang: "en",
            title: "Alf, Part 1: Turning a street clip into a live 2D dog",
            description:
              "Keeping my Norwegian Elkhound’s real stride inside a minimal 2D ink drawing you can steer by touch or voice.",
            image: "https://alf.cotlacot.ro/og-alf.jpg",
          },
          {
            slug: "sub-capota",
            lang: "ro",
            title: "Alf, Partea 2: Patru pixeli pe labă vs. patru megabytes",
            description:
              "Șase manuale de specialitate, un review la rece peste 15.000 de linii de cod și întrebarea „contribuția mea unde e?”.",
            image: "https://alf.cotlacot.ro/og-alf-part2.jpg",
          },
          {
            slug: "under-the-hood",
            lang: "en",
            title: "Part 2 of Alf: Four pixels vs. four megabytes",
            description:
              "Six specialized textbooks, a cold review across 15,000 lines of code, and the question “where was my contribution?”.",
            image: "https://alf.cotlacot.ro/og-alf-part2.jpg",
          },
        ];

        for (const r of socialRoutes) {
          const url = `https://alf.cotlacot.ro/${r.slug}`;
          const metaBlock = [
            `<title>${r.title}</title>`,
            `    <meta name="description" content="${r.description}" />`,
            `    <meta property="og:type" content="article" />`,
            `    <meta property="og:site_name" content="Alf · Cot la Cot" />`,
            `    <meta property="og:title" content="${r.title}" />`,
            `    <meta property="og:description" content="${r.description}" />`,
            `    <meta property="og:url" content="${url}" />`,
            `    <meta property="og:image" content="${r.image}" />`,
            `    <meta property="og:image:width" content="1200" />`,
            `    <meta property="og:image:height" content="630" />`,
            `    <meta name="twitter:card" content="summary_large_image" />`,
            `    <meta name="twitter:title" content="${r.title}" />`,
            `    <meta name="twitter:description" content="${r.description}" />`,
            `    <meta name="twitter:image" content="${r.image}" />`,
            `    <!-- SOCIAL_META_END -->`,
          ].join("\n");

          const routeHtml = baseHtml
            .replace('<html lang="ro">', `<html lang="${r.lang}">`)
            .replace(/<title>[\s\S]*?<!-- SOCIAL_META_END -->/, metaBlock);

          writeFileSync(resolve(__dirname, `dist/${r.slug}.html`), routeHtml, "utf-8");
          const subDir = resolve(__dirname, `dist/${r.slug}`);
          mkdirSync(subDir, { recursive: true });
          writeFileSync(resolve(subDir, "index.html"), routeHtml, "utf-8");
        }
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
    plugins: [react(), ortWasmStaticPlugin()],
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
