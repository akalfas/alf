/**
 * Stage 1 (<50 ms) AudioWorklet processor:
 * - Anti-aliased FIR low-pass + fractional resampling from hardware rate (48/44.1 kHz) -> 16 kHz
 * - Vocal-band (300–3500 Hz) + adaptive RMS voice onset detector (<35 ms reflex trigger)
 * - Prosody tracker (peak energy, duration, pitch/ZCR slope, rapid repetition counter)
 * - 12,000-sample (750 ms) causal ring buffer streaming 35 ms strides + 400 ms hangover
 */

export interface ProsodySummary {
  rmsPeak: number;
  durationMs: number;
  pitchTrend: "rising" | "steady" | "falling";
  pitchSlopeHz: number;
  enthusiasm: number;
  repetitionCount: number;
}

export interface WorkletOnsetMessage {
  type: "VOICE_ONSET";
  rms: number;
  noiseFloor: number;
  vocalRatio: number;
  repetitionCount: number;
  workletTimeMs: number;
}

export interface WorkletWindowMessage {
  type: "WINDOW_16K";
  samples: Float32Array;
  isActiveSpeech: boolean;
  rms: number;
  noiseFloor: number;
  vocalRatio: number;
  prosody: ProsodySummary;
  workletTimeMs: number;
}

export interface WorkletMeterMessage {
  type: "AUDIO_METER";
  rms: number;
  peak: number;
  noiseFloor: number;
  vocalRatio: number;
  isSpeech: boolean;
}

export type WorkletToMainMessage =
  | WorkletOnsetMessage
  | WorkletWindowMessage
  | WorkletMeterMessage;

const WORKLET_PROCESSOR_SOURCE = /* js */ `
class AlfKwsAudioProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.targetRate = 16000;
    this.hwRate = sampleRate || 48000;
    this.stepRatio = this.hwRate / this.targetRate;

    // 9-tap windowed-sinc anti-aliasing FIR low-pass (cutoff ~7200 Hz)
    this.firLen = 9;
    this.firCoeffs = new Float32Array(this.firLen);
    this.firHist = new Float32Array(this.firLen);
    this.firPos = 0;
    const fc = Math.min(0.45, 7200.0 / this.hwRate);
    const mid = (this.firLen - 1) * 0.5;
    let coeffSum = 0.0;
    for (let i = 0; i < this.firLen; i++) {
      const x = i - mid;
      const sinc = x === 0 ? 2.0 * fc : Math.sin(2.0 * Math.PI * fc * x) / (Math.PI * x);
      const win = 0.54 - 0.46 * Math.cos((2.0 * Math.PI * i) / (this.firLen - 1));
      this.firCoeffs[i] = sinc * win;
      coeffSum += this.firCoeffs[i];
    }
    for (let i = 0; i < this.firLen; i++) {
      this.firCoeffs[i] /= coeffSum;
    }

    // Resampler fractional phase state
    this.resamplePhase = 0.0;
    this.prevFilteredSample = 0.0;

    // Cascaded 1-pole vocal band (300 Hz - 3500 Hz) state @ hardware rate
    this.hpAlpha = Math.exp((-2.0 * Math.PI * 300.0) / this.hwRate);
    this.lpAlpha = 1.0 - Math.exp((-2.0 * Math.PI * 3500.0) / this.hwRate);
    this.hpPrevX = 0.0;
    this.hpPrevY = 0.0;
    this.lpPrevY = 0.0;

    // 1000 ms circular ring buffer @ 16 kHz (16,000 samples)
    this.ringLen = 16000;
    this.ring = new Float32Array(this.ringLen);
    this.ringWrite = 0;
    this.total16kSamples = 0;
    this.samplesSinceEmit = 0;
    this.strideSamples = 560;    // Continuous 35 ms stride @ 16 kHz (distance-invariant KWS!)
    this.hangoverSamples = 6400; // 400 ms hangover @ 16 kHz
    this.hangoverRemaining = 0;

    // Adaptive VAD & Stage 1 (<40 ms) reflex state (tuned for raw 50cm-1.5m hands-free mic)
    this.noiseFloor = 0.0025;
    this.absFloor = 0.0045;
    this.inSpeech = false;
    this.aboveCount = 0;
    this.belowCount = 0;
    this.quantaCounter = 0;

    // Prosody & repetition state
    this.utteranceStartSample = 0;
    this.utteranceRmsPeak = 0.0;
    this.earlyZcrHz = 0.0;
    this.earlyZcrFrames = 0;
    this.lateZcrHz = 0.0;
    this.recentOnsetTimesMs = [];

    this.port.onmessage = (ev) => {
      if (ev.data && ev.data.type === "CLEAR_RING") {
        this.ring.fill(0);
        this.ringWrite = 0;
        this.total16kSamples = 0;
        this.samplesSinceEmit = 0;
        this.hangoverRemaining = 0;
        this.inSpeech = false;
        this.aboveCount = 0;
        this.belowCount = 0;
      }
    };
  }

  filterSample(x) {
    this.firHist[this.firPos] = x;
    let acc = 0.0;
    let idx = this.firPos;
    for (let k = 0; k < this.firLen; k++) {
      acc += this.firCoeffs[k] * this.firHist[idx];
      idx = idx === 0 ? this.firLen - 1 : idx - 1;
    }
    this.firPos = (this.firPos + 1) % this.firLen;
    return acc;
  }

  snapshotRingBuffer() {
    const out = new Float32Array(this.ringLen);
    const tailLen = this.ringLen - this.ringWrite;
    out.set(this.ring.subarray(this.ringWrite), 0);
    if (this.ringWrite > 0) {
      out.set(this.ring.subarray(0, this.ringWrite), tailLen);
    }
    return out;
  }

  buildProsody() {
    const durSamples = Math.max(0, this.total16kSamples - this.utteranceStartSample);
    const durationMs = Math.min(1500, Math.round((durSamples / this.targetRate) * 1000));
    const slope = this.lateZcrHz - this.earlyZcrHz;
    let pitchTrend = "steady";
    if (slope > 45) pitchTrend = "rising";
    else if (slope < -45) pitchTrend = "falling";

    const normEnergy = Math.min(1.0, this.utteranceRmsPeak / Math.max(0.08, this.noiseFloor * 12.0));
    const normDur = Math.min(1.0, durationMs / 520.0);
    const pitchBoost = pitchTrend === "rising" ? 0.18 : 0.0;
    const enthusiasm = Math.max(0.0, Math.min(1.0, 0.58 * normEnergy + 0.24 * normDur + pitchBoost));

    return {
      rmsPeak: Number(this.utteranceRmsPeak.toFixed(4)),
      durationMs,
      pitchTrend,
      pitchSlopeHz: Math.round(slope),
      enthusiasm: Number(enthusiasm.toFixed(2)),
      repetitionCount: Math.max(1, this.recentOnsetTimesMs.length),
    };
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0] || input[0].length === 0) return true;
    const chan = input[0];
    const n = chan.length;

    let sumSq = 0.0;
    let vocalSq = 0.0;
    let peak = 0.0;
    let zeroCrossings = 0;
    let prevSign = this.lpPrevY >= 0;

    for (let i = 0; i < n; i++) {
      const s = chan[i];
      const absS = s < 0 ? -s : s;
      if (absS > peak) peak = absS;
      sumSq += s * s;

      // Vocal-band 300-3500 Hz energy + zero crossings
      const hpY = this.hpAlpha * (this.hpPrevY + s - this.hpPrevX);
      this.hpPrevX = s;
      this.hpPrevY = hpY;
      const bpY = this.lpPrevY + this.lpAlpha * (hpY - this.lpPrevY);
      this.lpPrevY = bpY;
      vocalSq += bpY * bpY;

      const curSign = bpY >= 0;
      if (curSign !== prevSign) {
        zeroCrossings++;
        prevSign = curSign;
      }

      // Anti-aliased decimation / linear interpolation to 16 kHz
      const filt = this.filterSample(s);
      this.resamplePhase += 1.0;
      while (this.resamplePhase >= this.stepRatio) {
        this.resamplePhase -= this.stepRatio;
        const frac = 1.0 - this.resamplePhase;
        const clampedFrac = frac < 0 ? 0 : frac > 1 ? 1 : frac;
        const s16 = this.prevFilteredSample + (filt - this.prevFilteredSample) * clampedFrac;
        this.ring[this.ringWrite] = s16;
        this.ringWrite = (this.ringWrite + 1) % this.ringLen;
        this.total16kSamples++;
        this.samplesSinceEmit++;
        if (this.hangoverRemaining > 0) {
          this.hangoverRemaining--;
        }
      }
      this.prevFilteredSample = filt;
    }

    const rms = Math.sqrt(sumSq / n);
    const vocalRatio = sumSq > 1e-10 ? Math.min(1.0, vocalSq / sumSq) : 0.0;
    const estZcrHz = (zeroCrossings * this.hwRate) / (2.0 * n);
    const nowMs = (currentTime || 0) * 1000.0;

    const triggerThresh = Math.max(this.absFloor, this.noiseFloor * 2.7);
    const sustainThresh = Math.max(this.absFloor * 0.68, this.noiseFloor * 1.9);

    if (!this.inSpeech) {
      // Update noise floor smoothly when quiet
      if (rms < triggerThresh) {
        this.noiseFloor = this.noiseFloor * 0.985 + rms * 0.015;
      } else {
        this.noiseFloor = this.noiseFloor * 0.998 + rms * 0.002;
      }

      if (rms >= triggerThresh && vocalRatio >= 0.20) {
        this.aboveCount++;
        if (this.aboveCount >= 2) {
          this.inSpeech = true;
          this.belowCount = 0;
          this.hangoverRemaining = this.hangoverSamples;
          this.utteranceStartSample = this.total16kSamples;
          this.utteranceRmsPeak = rms;
          this.earlyZcrHz = estZcrHz;
          this.earlyZcrFrames = 1;
          this.lateZcrHz = estZcrHz;

          // Prune onsets older than 1800 ms to count rapid command repetitions
          this.recentOnsetTimesMs = this.recentOnsetTimesMs.filter((t) => nowMs - t < 1800);
          this.recentOnsetTimesMs.push(nowMs);

          this.port.postMessage({
            type: "VOICE_ONSET",
            rms,
            noiseFloor: this.noiseFloor,
            vocalRatio,
            repetitionCount: this.recentOnsetTimesMs.length,
            workletTimeMs: nowMs,
          });
        }
      } else {
        this.aboveCount = 0;
      }
    } else {
      this.hangoverRemaining = this.hangoverSamples;
      if (rms > this.utteranceRmsPeak) this.utteranceRmsPeak = rms;
      if (this.earlyZcrFrames < 10) {
        this.earlyZcrHz = (this.earlyZcrHz * this.earlyZcrFrames + estZcrHz) / (this.earlyZcrFrames + 1);
        this.earlyZcrFrames++;
      } else {
        this.lateZcrHz = this.lateZcrHz * 0.8 + estZcrHz * 0.2;
      }

      if (rms < sustainThresh) {
        this.belowCount++;
        // ~48 ms below sustain threshold marks speech offset while hangover keeps streaming
        if (this.belowCount >= 18) {
          this.inSpeech = false;
          this.aboveCount = 0;
        }
      } else {
        this.belowCount = 0;
      }
    }

    // Throttle UI meter updates to ~30 Hz (every 12 quanta @ 48 kHz)
    this.quantaCounter++;
    if (this.quantaCounter >= 12) {
      this.quantaCounter = 0;
      this.port.postMessage({
        type: "AUDIO_METER",
        rms,
        peak,
        noiseFloor: this.noiseFloor,
        vocalRatio,
        isSpeech: this.inSpeech,
      });
    }

    const isActiveWindow = this.inSpeech || this.hangoverRemaining > 0;

    // Stream every 35 ms continuously so hands-free speech at 50cm-1.5m is never gated out!
    if (this.total16kSamples >= 2400 && this.samplesSinceEmit >= this.strideSamples) {
      this.samplesSinceEmit = 0;
      const snap = this.snapshotRingBuffer();
      this.port.postMessage(
        {
          type: "WINDOW_16K",
          samples: snap,
          isActiveSpeech: isActiveWindow,
          rms,
          noiseFloor: this.noiseFloor,
          vocalRatio,
          prosody: this.buildProsody(),
          workletTimeMs: nowMs,
        },
        [snap.buffer]
      );
    }

    return true;
  }
}

registerProcessor("alf-kws-audio-processor", AlfKwsAudioProcessor);
`;

export function createAlfWorkletBlobUrl(): string {
  const blob = new Blob([WORKLET_PROCESSOR_SOURCE], {
    type: "application/javascript",
  });
  return URL.createObjectURL(blob);
}
