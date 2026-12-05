/**
 * Stage 2 Web Worker running `onnxruntime-web` WASM SIMD128 inference every 35 ms
 * on 1,000 ms right-aligned (`[1, 40, 98]`) Log-Mel windows.
 *
 * Why single-threaded WASM (`numThreads = 1`)?
 * Multi-threaded WASM requires `SharedArrayBuffer`, which forces `Cross-Origin-Embedder-Policy`
 * headers that break external links and social embeds. Because `alf_kws_ro.onnx` is only 592 KB,
 * a single WASM SIMD128 thread already finishes inference in ~1 ms without special headers.
 */

import * as ort from "onnxruntime-web/wasm";
import { LogMelExtractor, MelFilterbankConfig } from "../dsp/logMel";
import type { ProsodySummary } from "../worklet/alfAudioWorklet";

export type KwsClassName =
  | "sezi"
  | "culcat"
  | "pas"
  | "stop"
  | "bravo"
  | "unknown"
  | "noise";

export const KWS_CLASSES: readonly KwsClassName[] = [
  "sezi",
  "culcat",
  "pas",
  "stop",
  "bravo",
  "unknown",
  "noise",
] as const;

export type KwsCommandName = "sezi" | "culcat" | "pas" | "stop" | "bravo";

const NUM_CLASSES = 7;
const NUM_COMMANDS = 5;
const IDX_UNKNOWN = 5;
const IDX_NOISE = 6;

export interface WorkerInitMessage {
  type: "INIT";
  modelUrl: string;
  filterbankUrl: string;
  wasmPaths: string;
  commandThreshold?: number;
  unknownMaxProb?: number;
  cooldownMs?: number;
}

export interface WorkerInferMessage {
  type: "INFER_WINDOW";
  samples: Float32Array;
  prosody: ProsodySummary;
  bypassSmoothing?: boolean;
}

export interface WorkerConfigMessage {
  type: "UPDATE_CONFIG";
  commandThreshold?: number;
  unknownMaxProb?: number;
  cooldownMs?: number;
}

export interface WorkerResetMessage {
  type: "RESET_STATE";
}

export type MainToWorkerMessage =
  | WorkerInitMessage
  | WorkerInferMessage
  | WorkerConfigMessage
  | WorkerResetMessage;

export interface WorkerReadyMessage {
  type: "READY";
  warmupMs: number;
}

export interface WorkerFrameResultMessage {
  type: "FRAME_RESULT";
  probs: Record<KwsClassName, number>;
  rawProbs: Record<KwsClassName, number>;
  dspMs: number;
  ortMs: number;
  totalMs: number;
}

export interface WorkerCommandDetectedMessage {
  type: "COMMAND_DETECTED";
  command: KwsCommandName;
  confidence: number;
  probs: Record<KwsClassName, number>;
  prosody: ProsodySummary;
  totalMs: number;
}

export interface WorkerErrorMessage {
  type: "ERROR";
  message: string;
}

export type WorkerToMainMessage =
  | WorkerReadyMessage
  | WorkerFrameResultMessage
  | WorkerCommandDetectedMessage
  | WorkerErrorMessage;

let session: ort.InferenceSession | null = null;
let extractor: LogMelExtractor | null = null;
let melScratch: Float32Array | null = null;
let melTensor: ort.Tensor | null = null;

let commandThreshold = 0.84;
let unknownMaxProb = 0.30;
let cooldownMs = 650;

const prevProbs1 = new Float32Array(NUM_CLASSES);
const prevProbs2 = new Float32Array(NUM_CLASSES);
let histFrames = 0;
const lastCommandFiredAt = new Float64Array(NUM_COMMANDS);
let lastAnyCommandFiredAt = 0;
let busy = false;

function softmaxInto(logits: ArrayLike<number>, out: Float32Array): void {
  let maxVal = -Infinity;
  for (let i = 0; i < NUM_CLASSES; i++) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  let sum = 0.0;
  for (let i = 0; i < NUM_CLASSES; i++) {
    const e = Math.exp(logits[i] - maxVal);
    out[i] = e;
    sum += e;
  }
  const inv = 1.0 / Math.max(sum, 1e-12);
  for (let i = 0; i < NUM_CLASSES; i++) {
    out[i] *= inv;
  }
}

function toProbRecord(arr: Float32Array): Record<KwsClassName, number> {
  return {
    sezi: arr[0],
    culcat: arr[1],
    pas: arr[2],
    stop: arr[3],
    bravo: arr[4],
    unknown: arr[5],
    noise: arr[6],
  };
}

const currProbs = new Float32Array(NUM_CLASSES);
const fast2Probs = new Float32Array(NUM_CLASSES);
const smoothedProbs = new Float32Array(NUM_CLASSES);

async function handleInit(msg: WorkerInitMessage): Promise<void> {
  if (typeof msg.commandThreshold === "number") commandThreshold = msg.commandThreshold;
  if (typeof msg.unknownMaxProb === "number") unknownMaxProb = msg.unknownMaxProb;
  if (typeof msg.cooldownMs === "number") cooldownMs = msg.cooldownMs;

  ort.env.wasm.wasmPaths = msg.wasmPaths;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.simd = true;

  const [fbRes, modelRes] = await Promise.all([
    fetch(msg.filterbankUrl),
    fetch(msg.modelUrl),
  ]);
  if (!fbRes.ok) throw new Error(`Failed to fetch filterbank: HTTP ${fbRes.status}`);
  if (!modelRes.ok) throw new Error(`Failed to fetch ONNX model: HTTP ${modelRes.status}`);

  const fbConfig = (await fbRes.json()) as MelFilterbankConfig;
  const modelBytes = new Uint8Array(await modelRes.arrayBuffer());

  extractor = new LogMelExtractor(fbConfig);
  melScratch = new Float32Array(fbConfig.n_mels * fbConfig.num_frames);
  melTensor = new ort.Tensor("float32", melScratch, [
    1,
    fbConfig.n_mels,
    fbConfig.num_frames,
  ]);

  const t0 = performance.now();
  session = await ort.InferenceSession.create(modelBytes, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });

  // Warm up WASM SIMD kernels once so the first spoken command has zero JIT spike
  extractor.extractInto(new Float32Array(fbConfig.window_samples), melScratch);
  await session.run({ log_mel: melTensor });
  const warmupMs = Number((performance.now() - t0).toFixed(1));

  const ready: WorkerReadyMessage = { type: "READY", warmupMs };
  self.postMessage(ready);
}

async function handleInfer(msg: WorkerInferMessage): Promise<void> {
  if (!session || !extractor || !melScratch || !melTensor) return;
  if (busy && !msg.bypassSmoothing) return; // Drop frame if previous inference is still running
  busy = true;

  try {
    const t0 = performance.now();
    extractor.extractInto(msg.samples, melScratch);
    const tDsp = performance.now();
    const outputs = await session.run({ log_mel: melTensor });
    const tDone = performance.now();

    const logits = outputs.logits.data as Float32Array;
    softmaxInto(logits, currProbs);

    if (msg.bypassSmoothing) {
      fast2Probs.set(currProbs);
      smoothedProbs.set(currProbs);
    } else if (histFrames === 0) {
      prevProbs1.set(currProbs);
      fast2Probs.set(currProbs);
      smoothedProbs.set(currProbs);
      histFrames = 1;
    } else if (histFrames === 1) {
      for (let i = 0; i < NUM_CLASSES; i++) {
        const avg2 = 0.5 * (prevProbs1[i] + currProbs[i]);
        fast2Probs[i] = avg2;
        smoothedProbs[i] = avg2;
      }
      prevProbs2.set(prevProbs1);
      prevProbs1.set(currProbs);
      histFrames = 2;
    } else {
      // 2-frame smoothing (70 ms) for crisp monosyllables (`pas`, `stop`);
      // 3-frame smoothing (105 ms) for disyllables (`sezi`, `culcat`, `bravo`)
      const inv3 = 1.0 / 3.0;
      for (let i = 0; i < NUM_CLASSES; i++) {
        fast2Probs[i] = 0.5 * (prevProbs1[i] + currProbs[i]);
        smoothedProbs[i] = (prevProbs2[i] + prevProbs1[i] + currProbs[i]) * inv3;
      }
      prevProbs2.set(prevProbs1);
      prevProbs1.set(currProbs);
    }

    const dspMs = Number((tDsp - t0).toFixed(2));
    const ortMs = Number((tDone - tDsp).toFixed(2));
    const totalMs = Number((tDone - t0).toFixed(2));
    const probsObj = toProbRecord(smoothedProbs);

    const frameMsg: WorkerFrameResultMessage = {
      type: "FRAME_RESULT",
      probs: probsObj,
      rawProbs: toProbRecord(currProbs),
      dspMs,
      ortMs,
      totalMs,
    };
    self.postMessage(frameMsg);

    // Distance-invariant right-alignment & room-floor check on the 1,000 ms (16,000-sample) window:
    // 1. Estimate ambient floor from the quietest 100 ms block (1,600 samples) inside the window.
    // 2. Require recent speech energy in the rightmost 550 ms (`samples[7200..16000]`) above floor,
    //    AND at least 38% of the oldest 400 ms (`samples[0..6400]`) so stale words exiting the
    //    far-left edge after ~750 ms of silence never trigger false "Bravo" ghosts!
    let gateAllows = Boolean(msg.bypassSmoothing);
    if (!gateAllows) {
      const s = msg.samples;
      const n = s.length;
      let minBlockRms = Infinity;
      const blockLen = 1600;
      for (let b = 0; b + blockLen <= n; b += blockLen) {
        let bSq = 0;
        for (let i = b; i < b + blockLen; i++) {
          bSq += s[i] * s[i];
        }
        const bRms = Math.sqrt(bSq / blockLen);
        if (bRms < minBlockRms) minBlockRms = bRms;
      }

      const leftEnd = Math.min(6400, n);
      let leftSq = 0;
      for (let i = 0; i < leftEnd; i++) {
        leftSq += s[i] * s[i];
      }
      const leftRms = Math.sqrt(leftSq / Math.max(1, leftEnd));

      const rightStart = Math.max(0, n - 8800);
      let rightSq = 0;
      let rightPeak = 0;
      for (let i = rightStart; i < n; i++) {
        const v = s[i];
        rightSq += v * v;
        const a = v < 0 ? -v : v;
        if (a > rightPeak) rightPeak = a;
      }
      const rightRms = Math.sqrt(rightSq / Math.max(1, n - rightStart));

      gateAllows =
        rightPeak >= 0.003 &&
        rightRms >= Math.max(0.0018, minBlockRms * 1.45) &&
        rightRms >= leftRms * 0.38;
    }

    if (gateAllows) {
      let bestIdx = 0;
      let bestProb = 0;
      for (let c = 0; c < NUM_COMMANDS; c++) {
        // Use 2-frame window on crisp monosyllables (`pas` = 2, `stop` = 3), 3-frame on disyllables
        const p = c === 2 || c === 3 ? fast2Probs[c] : smoothedProbs[c];
        if (p > bestProb) {
          bestProb = p;
          bestIdx = c;
        }
      }

      const isShortMono = bestIdx === 2 || bestIdx === 3;
      const effectiveThresh = isShortMono ? Math.min(commandThreshold, 0.78) : commandThreshold;
      const unkVal = isShortMono ? fast2Probs[IDX_UNKNOWN] : smoothedProbs[IDX_UNKNOWN];
      const noiseVal = isShortMono ? fast2Probs[IDX_NOISE] : smoothedProbs[IDX_NOISE];

      const now = performance.now();
      if (
        bestProb >= effectiveThresh &&
        unkVal < unknownMaxProb &&
        noiseVal < 0.30 &&
        now - lastCommandFiredAt[bestIdx] >= cooldownMs &&
        now - lastAnyCommandFiredAt >= 420
      ) {
        lastCommandFiredAt[bestIdx] = now;
        lastAnyCommandFiredAt = now;
        // Reset probability smoothing history so the consumed utterance leaves zero residue
        prevProbs1.fill(0);
        prevProbs2.fill(0);
        histFrames = 0;

        const cmdMsg: WorkerCommandDetectedMessage = {
          type: "COMMAND_DETECTED",
          command: KWS_CLASSES[bestIdx] as KwsCommandName,
          confidence: Number(bestProb.toFixed(4)),
          probs: probsObj,
          prosody: msg.prosody,
          totalMs,
        };
        self.postMessage(cmdMsg);
      }
    }
  } finally {
    busy = false;
  }
}

self.onmessage = async (event: MessageEvent<MainToWorkerMessage>) => {
  const msg = event.data;
  try {
    if (msg.type === "INIT") {
      await handleInit(msg);
    } else if (msg.type === "INFER_WINDOW") {
      await handleInfer(msg);
    } else if (msg.type === "UPDATE_CONFIG") {
      if (typeof msg.commandThreshold === "number") commandThreshold = msg.commandThreshold;
      if (typeof msg.unknownMaxProb === "number") unknownMaxProb = msg.unknownMaxProb;
      if (typeof msg.cooldownMs === "number") cooldownMs = msg.cooldownMs;
    } else if (msg.type === "RESET_STATE") {
      prevProbs1.fill(0);
      prevProbs2.fill(0);
      histFrames = 0;
      lastCommandFiredAt.fill(0);
      lastAnyCommandFiredAt = 0;
      busy = false;
    }
  } catch (err) {
    const errMsg: WorkerErrorMessage = {
      type: "ERROR",
      message: err instanceof Error ? err.message : String(err),
    };
    self.postMessage(errMsg);
  }
};
