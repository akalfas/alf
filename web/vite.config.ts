import { copyFileSync, existsSync, mkdirSync, readFileSync } from "node:fs";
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
    },
  };
}

export default defineConfig({
  plugins: [react(), ortWasmStaticPlugin()],
  optimizeDeps: {
    exclude: ["onnxruntime-web"],
  },
  server: {
    allowedHosts: [".trycloudflare.com", "localhost", "127.0.0.1"],
  },
});
