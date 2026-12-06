import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, unlinkSync } from "node:fs";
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
