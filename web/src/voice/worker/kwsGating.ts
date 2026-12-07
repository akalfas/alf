/**
 * Pure probability-smoothing, right-aligned energy gating, and cooldown state machine
 * for Alf's Stage 2 Romanian keyword spotter (`kwsWorker.ts`).
 *
 * Why right-aligned energy gating (`RIGHT_TO_LEFT_RMS_MIN_RATIO = 0.38`)?
 * The AudioWorklet streams a continuous 1,000 ms (16,000-sample) sliding circular buffer every
 * 35 ms. Without checking that recent energy sits in the rightmost 550 ms, a spoken monosyllable
 * like "Pas" slowly slides toward the oldest 400 ms (`samples[0..6400]`) ~700 ms later; its
 * truncated tail inside a mostly silent window could otherwise look like the final syllable of
 * "Bravo" and fire a phantom reward.
 */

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

export const NUM_CLASSES = 7;
export const NUM_COMMANDS = 5;
export const IDX_PAS = 2;
export const IDX_STOP = 3;
export const IDX_UNKNOWN = 5;
export const IDX_NOISE = 6;

export const KWS_GATE_TUNING = {
  /** Default softmax probability threshold for 2-syllable commands (`sezi`, `culcat`, `bravo`). */
  DEFAULT_COMMAND_THRESHOLD: 0.84,
  /** Slightly lower cap for short unvoiced/plosive monosyllables (`pas`, `stop`). */
  MONOSYLLABLE_MAX_THRESHOLD: 0.78,
  /** Maximum allowed `unknown` confuser probability when accepting a command. */
  DEFAULT_UNKNOWN_MAX_PROB: 0.3,
  /** Maximum allowed `noise` class probability when accepting a command. */
  NOISE_MAX_PROB: 0.3,
  /** Minimum refractory period (ms) before the exact same command can fire again. */
  DEFAULT_SAME_CMD_COOLDOWN_MS: 650,
  /** Minimum refractory period (ms) between any two consecutive detected commands. */
  GLOBAL_ANY_CMD_COOLDOWN_MS: 420,

  /** Block length (100 ms @ 16 kHz) used to estimate local ambient room noise floor. */
  AMBIENT_BLOCK_SAMPLES: 1600,
  /** Oldest portion of the 1,000 ms window (first 400 ms @ 16 kHz). */
  STALE_LEFT_WINDOW_SAMPLES: 6400,
  /** Most recent portion of the 1,000 ms window (last 550 ms @ 16 kHz). */
  RECENT_RIGHT_WINDOW_SAMPLES: 8800,

  /** Minimum absolute peak amplitude in the recent 550 ms region to reject dead-mic silence. */
  MIN_RIGHT_PEAK: 0.003,
  /** Minimum absolute RMS floor in the recent 550 ms region. */
  MIN_RIGHT_RMS_ABS: 0.0018,
  /** Required ratio of recent speech RMS above the quietest 100 ms ambient block in the window. */
  AMBIENT_FLOOR_RMS_RATIO: 1.45,
  /** Required ratio of recent (right 550 ms) RMS vs. stale (left 400 ms) RMS to block exiting syllables. */
  RIGHT_TO_LEFT_RMS_MIN_RATIO: 0.38,
} as const;

export function softmaxInto(logits: ArrayLike<number>, out: Float32Array): void {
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

export function toProbRecord(arr: Float32Array): Record<KwsClassName, number> {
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

/**
 * Verifies that active vocal energy sits in the recent right-hand portion of the 1,000 ms window
 * rather than being stale audio sliding off the left edge into silence.
 */
export function evaluateRightAlignedAudioGate(samples: Float32Array): boolean {
  const n = samples.length;
  if (n === 0) return false;

  let minBlockRms = Infinity;
  const blockLen = KWS_GATE_TUNING.AMBIENT_BLOCK_SAMPLES;
  for (let b = 0; b + blockLen <= n; b += blockLen) {
    let bSq = 0;
    for (let i = b; i < b + blockLen; i++) {
      bSq += samples[i] * samples[i];
    }
    const bRms = Math.sqrt(bSq / blockLen);
    if (bRms < minBlockRms) minBlockRms = bRms;
  }
  if (!Number.isFinite(minBlockRms)) {
    minBlockRms = 0;
  }

  const leftEnd = Math.min(KWS_GATE_TUNING.STALE_LEFT_WINDOW_SAMPLES, n);
  let leftSq = 0;
  for (let i = 0; i < leftEnd; i++) {
    leftSq += samples[i] * samples[i];
  }
  const leftRms = Math.sqrt(leftSq / Math.max(1, leftEnd));

  const rightStart = Math.max(0, n - KWS_GATE_TUNING.RECENT_RIGHT_WINDOW_SAMPLES);
  let rightSq = 0;
  let rightPeak = 0;
  for (let i = rightStart; i < n; i++) {
    const v = samples[i];
    rightSq += v * v;
    const a = v < 0 ? -v : v;
    if (a > rightPeak) rightPeak = a;
  }
  const rightRms = Math.sqrt(rightSq / Math.max(1, n - rightStart));

  return (
    rightPeak >= KWS_GATE_TUNING.MIN_RIGHT_PEAK &&
    rightRms >=
      Math.max(
        KWS_GATE_TUNING.MIN_RIGHT_RMS_ABS,
        minBlockRms * KWS_GATE_TUNING.AMBIENT_FLOOR_RMS_RATIO
      ) &&
    rightRms >= leftRms * KWS_GATE_TUNING.RIGHT_TO_LEFT_RMS_MIN_RATIO
  );
}

export interface KwsStepEvaluation {
  probs: Record<KwsClassName, number>;
  rawProbs: Record<KwsClassName, number>;
  detected: { command: KwsCommandName; confidence: number } | null;
}

export class KwsDecisionTracker {
  commandThreshold: number = KWS_GATE_TUNING.DEFAULT_COMMAND_THRESHOLD;
  unknownMaxProb: number = KWS_GATE_TUNING.DEFAULT_UNKNOWN_MAX_PROB;
  cooldownMs: number = KWS_GATE_TUNING.DEFAULT_SAME_CMD_COOLDOWN_MS;

  private readonly currProbs = new Float32Array(NUM_CLASSES);
  private readonly prevProbs1 = new Float32Array(NUM_CLASSES);
  private readonly prevProbs2 = new Float32Array(NUM_CLASSES);
  private readonly fast2Probs = new Float32Array(NUM_CLASSES);
  private readonly smoothedProbs = new Float32Array(NUM_CLASSES);
  private readonly lastCommandFiredAt = new Float64Array(NUM_COMMANDS);
  private histFrames = 0;
  private lastAnyCommandFiredAt = -1e9;

  constructor() {
    this.lastCommandFiredAt.fill(-1e9);
  }

  updateConfig(cfg: {
    commandThreshold?: number;
    unknownMaxProb?: number;
    cooldownMs?: number;
  }): void {
    if (typeof cfg.commandThreshold === "number") this.commandThreshold = cfg.commandThreshold;
    if (typeof cfg.unknownMaxProb === "number") this.unknownMaxProb = cfg.unknownMaxProb;
    if (typeof cfg.cooldownMs === "number") this.cooldownMs = cfg.cooldownMs;
  }

  reset(): void {
    this.prevProbs1.fill(0);
    this.prevProbs2.fill(0);
    this.histFrames = 0;
    this.lastCommandFiredAt.fill(-1e9);
    this.lastAnyCommandFiredAt = -1e9;
  }

  evaluateLogits(
    logits: ArrayLike<number>,
    samples: Float32Array,
    nowMs: number,
    bypassSmoothing = false
  ): KwsStepEvaluation {
    softmaxInto(logits, this.currProbs);

    if (bypassSmoothing) {
      this.fast2Probs.set(this.currProbs);
      this.smoothedProbs.set(this.currProbs);
    } else if (this.histFrames === 0) {
      this.prevProbs1.set(this.currProbs);
      this.fast2Probs.set(this.currProbs);
      this.smoothedProbs.set(this.currProbs);
      this.histFrames = 1;
    } else if (this.histFrames === 1) {
      for (let i = 0; i < NUM_CLASSES; i++) {
        const avg2 = 0.5 * (this.prevProbs1[i] + this.currProbs[i]);
        this.fast2Probs[i] = avg2;
        this.smoothedProbs[i] = avg2;
      }
      this.prevProbs2.set(this.prevProbs1);
      this.prevProbs1.set(this.currProbs);
      this.histFrames = 2;
    } else {
      const inv3 = 1.0 / 3.0;
      for (let i = 0; i < NUM_CLASSES; i++) {
        this.fast2Probs[i] = 0.5 * (this.prevProbs1[i] + this.currProbs[i]);
        this.smoothedProbs[i] =
          (this.prevProbs2[i] + this.prevProbs1[i] + this.currProbs[i]) * inv3;
      }
      this.prevProbs2.set(this.prevProbs1);
      this.prevProbs1.set(this.currProbs);
    }

    const probs = toProbRecord(this.smoothedProbs);
    const rawProbs = toProbRecord(this.currProbs);

    const gateAllows = bypassSmoothing || evaluateRightAlignedAudioGate(samples);
    if (!gateAllows) {
      return { probs, rawProbs, detected: null };
    }

    let bestIdx = 0;
    let bestProb = 0;
    for (let c = 0; c < NUM_COMMANDS; c++) {
      const isMono = c === IDX_PAS || c === IDX_STOP;
      const p = isMono ? this.fast2Probs[c] : this.smoothedProbs[c];
      if (p > bestProb) {
        bestProb = p;
        bestIdx = c;
      }
    }

    const isShortMono = bestIdx === IDX_PAS || bestIdx === IDX_STOP;
    const effectiveThresh = isShortMono
      ? Math.min(this.commandThreshold, KWS_GATE_TUNING.MONOSYLLABLE_MAX_THRESHOLD)
      : this.commandThreshold;
    const unkVal = isShortMono ? this.fast2Probs[IDX_UNKNOWN] : this.smoothedProbs[IDX_UNKNOWN];
    const noiseVal = isShortMono ? this.fast2Probs[IDX_NOISE] : this.smoothedProbs[IDX_NOISE];

    if (
      bestProb >= effectiveThresh &&
      unkVal < this.unknownMaxProb &&
      noiseVal < KWS_GATE_TUNING.NOISE_MAX_PROB &&
      nowMs - this.lastCommandFiredAt[bestIdx] >= this.cooldownMs &&
      nowMs - this.lastAnyCommandFiredAt >= KWS_GATE_TUNING.GLOBAL_ANY_CMD_COOLDOWN_MS
    ) {
      this.lastCommandFiredAt[bestIdx] = nowMs;
      this.lastAnyCommandFiredAt = nowMs;
      this.prevProbs1.fill(0);
      this.prevProbs2.fill(0);
      this.histFrames = 0;

      return {
        probs,
        rawProbs,
        detected: {
          command: KWS_CLASSES[bestIdx] as KwsCommandName,
          confidence: Number(bestProb.toFixed(4)),
        },
      };
    }

    return { probs, rawProbs, detected: null };
  }
}
