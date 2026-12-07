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
import {
  KWS_CLASSES,
  KwsClassName,
  KwsCommandName,
  KwsDecisionTracker,
} from "./kwsGating";

export { KWS_CLASSES };
export type { KwsClassName, KwsCommandName };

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
const decisionTracker = new KwsDecisionTracker();
let busy = false;

async function handleInit(msg: WorkerInitMessage): Promise<void> {
  decisionTracker.updateConfig(msg);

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
  if (busy && !msg.bypassSmoothing) return;
  busy = true;

  try {
    const t0 = performance.now();
    extractor.extractInto(msg.samples, melScratch);
    const tDsp = performance.now();
    const outputs = await session.run({ log_mel: melTensor });
    const tDone = performance.now();

    const logits = outputs.logits.data as Float32Array;
    const dspMs = Number((tDsp - t0).toFixed(2));
    const ortMs = Number((tDone - tDsp).toFixed(2));
    const totalMs = Number((tDone - t0).toFixed(2));

    const evalRes = decisionTracker.evaluateLogits(
      logits,
      msg.samples,
      performance.now(),
      Boolean(msg.bypassSmoothing)
    );

    const frameMsg: WorkerFrameResultMessage = {
      type: "FRAME_RESULT",
      probs: evalRes.probs,
      rawProbs: evalRes.rawProbs,
      dspMs,
      ortMs,
      totalMs,
    };
    self.postMessage(frameMsg);

    if (evalRes.detected) {
      const cmdMsg: WorkerCommandDetectedMessage = {
        type: "COMMAND_DETECTED",
        command: evalRes.detected.command,
        confidence: evalRes.detected.confidence,
        probs: evalRes.probs,
        prosody: msg.prosody,
        totalMs,
      };
      self.postMessage(cmdMsg);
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
      decisionTracker.updateConfig(msg);
    } else if (msg.type === "RESET_STATE") {
      decisionTracker.reset();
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
